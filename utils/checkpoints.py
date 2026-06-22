"""Carregamento tolerante de checkpoints do modelo contrastivo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from modelos import obterModelo


def _estado_compativel(
    estado_modelo: dict[str, torch.Tensor],
    estado_checkpoint: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[str]]:
    ignoradas: list[str] = []
    compativel: dict[str, torch.Tensor] = {}

    for chave, tensor in estado_checkpoint.items():
        if chave not in estado_modelo:
            ignoradas.append(chave)
            continue
        if estado_modelo[chave].shape != tensor.shape:
            ignoradas.append(chave)
            continue
        compativel[chave] = tensor

    return compativel, ignoradas


def carregar_modelo_contrastivo(
    caminho_checkpoint: str | Path,
    dispositivo: torch.device,
    arquitetura_fallback: str = "resnet18_pretrained",
    tamanho_imagem: int | None = None,
    usar_pesos_pre_treinados: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Carrega o modelo SimCLR a partir de um checkpoint.

    O carregamento filtra tensores incompativeis para manter compatibilidade
    com checkpoints de versoes anteriores. Tensores ignorados sao reportados.
    """

    caminho = Path(caminho_checkpoint)
    checkpoint = torch.load(caminho, map_location=dispositivo)
    arquitetura = checkpoint.get("arquitetura", arquitetura_fallback)
    dimensao_projecao = checkpoint.get("dimensaoProjecao", 128)
    tamanho_imagem = int(tamanho_imagem or checkpoint.get("tamanhoImagem", 32))

    modelo = obterModelo(
        nomeArquitetura=arquitetura,
        dimProjecao=dimensao_projecao,
        tamanhoImagem=tamanho_imagem,
        usarPesosPreTreinados=usar_pesos_pre_treinados,
    )

    estado_checkpoint = checkpoint.get("estadoModeloDict")
    if estado_checkpoint is None:
        raise KeyError(f"Checkpoint sem chave 'estadoModeloDict': {caminho}")

    estado_modelo = modelo.state_dict()
    compativel, ignoradas = _estado_compativel(estado_modelo, estado_checkpoint)
    resultado = modelo.load_state_dict(compativel, strict=False)

    if ignoradas or resultado.missing_keys or resultado.unexpected_keys:
        print(
            "Aviso: checkpoint carregado parcialmente "
            f"({len(compativel)}/{len(estado_modelo)} tensores compativeis)."
        )
        if ignoradas:
            print(f"Tensores ignorados por nome/forma: {len(ignoradas)}")
        if resultado.missing_keys:
            print(f"Tensores ausentes inicializados pelo modelo: {len(resultado.missing_keys)}")

    modelo = modelo.to(dispositivo)
    modelo.eval()
    return modelo, checkpoint
