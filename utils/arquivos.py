"""Helpers para diretorios e caminhos de saida."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

RAIZ_PROJETO = Path(__file__).resolve().parents[1]


def resolver_caminho_projeto(caminho_configurado: str | Path) -> Path:
    """Resolve caminhos relativos a partir da pasta contrastivo/."""

    caminho = Path(caminho_configurado)
    if caminho.is_absolute():
        return caminho

    return RAIZ_PROJETO / caminho


def criar_diretorios_saida(configuracao: Mapping) -> tuple[Path, Path, Path]:
    pasta_base = resolver_caminho_projeto(configuracao.get("pastaBaseSaidas", "./saidas"))
    pasta_modelos = pasta_base / "modelos"
    pasta_graficos = pasta_base / "graficos"
    pasta_modelos.mkdir(parents=True, exist_ok=True)
    pasta_graficos.mkdir(parents=True, exist_ok=True)
    return pasta_base, pasta_modelos, pasta_graficos


def resolver_diretorio_dataset(caminho_configurado: str, subpasta_padrao: str) -> Path:
    caminho = Path(caminho_configurado)
    if caminho.is_absolute() and caminho.exists():
        return caminho

    candidatos = [
        resolver_caminho_projeto(caminho),
        Path.cwd() / caminho,
        RAIZ_PROJETO / "cifar10" / subpasta_padrao,
    ]
    for candidato in candidatos:
        if candidato.exists():
            return candidato

    raise FileNotFoundError(f"Diretorio de dados nao encontrado: {caminho}")


def resolver_checkpoint_saida(configuracao: Mapping, chave: str = "caminhoSalvar") -> Path:
    _, pasta_modelos, _ = criar_diretorios_saida(configuracao)
    caminho = Path(configuracao.get(chave, "pontoControle.pth"))
    if caminho.is_absolute():
        caminho.parent.mkdir(parents=True, exist_ok=True)
        return caminho
    if caminho.parent != Path("."):
        caminho_projeto = resolver_caminho_projeto(caminho)
        caminho_projeto.parent.mkdir(parents=True, exist_ok=True)
        return caminho_projeto
    return pasta_modelos / caminho


def resolver_checkpoint_entrada(configuracao: Mapping, chave: str = "pontoControle") -> Path:
    _, pasta_modelos, _ = criar_diretorios_saida(configuracao)
    caminho = Path(configuracao.get(chave, "pontoControle.pth"))
    if caminho.exists():
        return caminho

    caminho_projeto = resolver_caminho_projeto(caminho)
    if caminho_projeto.exists():
        return caminho_projeto

    candidato = pasta_modelos / caminho.name
    if candidato.exists():
        return candidato

    raise FileNotFoundError(
        "Ponto de controle nao encontrado. Caminhos testados: "
        f"{caminho}, {caminho_projeto} e {candidato}"
    )
