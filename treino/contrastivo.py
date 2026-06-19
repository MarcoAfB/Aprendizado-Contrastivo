"""Treinamento contrastivo SimCLR."""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dados import obterConjuntoContrastivo, obter_estatisticas_normalizacao
from modelos import ARQUITETURA_SUPORTADA, obterModelo
from perdas import PerdaNTXent
from utils.arquivos import (
    criar_diretorios_saida,
    resolver_checkpoint_saida,
    resolver_diretorio_dataset,
)
from utils.dispositivo import registrar_dispositivo, selecionar_dispositivo
from utils.progresso import obter_tqdm


def _criar_dataloader(
    conjunto,
    tamanho_lote: int,
    shuffle: bool,
    trabalhadores: int,
    usar_pin_memory: bool,
    drop_last: bool,
):
    return DataLoader(
        conjunto,
        batch_size=tamanho_lote,
        shuffle=shuffle,
        num_workers=trabalhadores,
        pin_memory=usar_pin_memory,
        drop_last=drop_last,
        persistent_workers=trabalhadores > 0,
    )


def _separar_treino_validacao(conjunto, fracao_validacao: float, semente: int):

    tamanho_validacao = max(1, int(round(len(conjunto) * fracao_validacao)))
    tamanho_treino = len(conjunto) - tamanho_validacao

    return random_split(
        conjunto,
        [tamanho_treino, tamanho_validacao],
        generator=torch.Generator().manual_seed(semente),
    )


def treinarContrastivo(arquitetura: str, configuracao: dict):
    """Executa o treinamento SimCLR com perda NT-Xent."""

    if arquitetura != ARQUITETURA_SUPORTADA:
        raise ValueError(
            f"Arquitetura invalida: {arquitetura}. Use apenas '{ARQUITETURA_SUPORTADA}'."
        )

    diretorio_dados = resolver_diretorio_dataset(
        configuracao.get("diretorioDados", "./cifar10/train"),
        "train",
    )

    epocas = int(configuracao.get("epocas", 20))
    tamanho_lote = int(configuracao.get("tamanhoLote", 128))
    taxa_aprendizado = float(configuracao.get("taxaAprendizado", 3e-4))
    temperatura = float(configuracao.get("temperatura", 0.5))
    dimensao_projecao = int(configuracao.get("dimensaoProjecao", 128))
    tamanho_subconjunto = configuracao.get("tamanhoSubconjunto", None)
    trabalhadores = int(configuracao.get("trabalhadores", 2))
    usar_cifar_nativo = bool(configuracao.get("usarCifarNativo", False))
    paciencia = int(configuracao.get("pacienciaEarlyStop", 3))
    tamanho_imagem = int(configuracao.get("tamanhoImagem", 32))
    fracao_validacao = float(configuracao.get("fracaoValidacao", 0.15))
    semente = int(configuracao.get("semente", 42))
    usar_pesos_pre_treinados = bool(configuracao.get("usarPesosPreTreinados", True))
    media, desvio = obter_estatisticas_normalizacao(configuracao)

    _, _, pasta_graficos = criar_diretorios_saida(configuracao)
    caminho_modelo = resolver_checkpoint_saida(configuracao, "caminhoSalvar")

    dispositivo = selecionar_dispositivo()
    registrar_dispositivo(dispositivo)
    tqdm = obter_tqdm()

    print("Carregando conjunto de treino completo...")
    print(f"Fonte de treino: {diretorio_dados}")
    conjunto_completo = obterConjuntoContrastivo(
        diretorioRaiz=diretorio_dados,
        tamanho=tamanho_imagem,
        tamanhoSubconjunto=tamanho_subconjunto,
        usarCifarNativo=usar_cifar_nativo,
        ehTreino=True,
        media=media,
        desvio=desvio,
    )
    conjunto_treino, conjunto_val = _separar_treino_validacao(
        conjunto_completo,
        fracao_validacao=fracao_validacao,
        semente=semente,
    )
    print(f"Amostras totais de treino: {len(conjunto_completo)}")
    print(f"Amostras usadas para treino: {len(conjunto_treino)}")
    print(f"Amostras reservadas para validacao ({fracao_validacao:.0%}): {len(conjunto_val)}")

    usar_pin_memory = dispositivo.type == "cuda"
    carregador_treino = _criar_dataloader(
        conjunto_treino,
        tamanho_lote=tamanho_lote,
        shuffle=True,
        trabalhadores=trabalhadores,
        usar_pin_memory=usar_pin_memory,
        drop_last=True,
    )
    carregador_val = _criar_dataloader(
        conjunto_val,
        tamanho_lote=tamanho_lote,
        shuffle=False,
        trabalhadores=trabalhadores,
        usar_pin_memory=usar_pin_memory,
        drop_last=False,
    )

    modelo = obterModelo(
        nomeArquitetura=arquitetura,
        dimProjecao=dimensao_projecao,
        tamanhoImagem=tamanho_imagem,
        usarPesosPreTreinados=usar_pesos_pre_treinados,
    ).to(dispositivo)

    criterio = PerdaNTXent(temperatura=temperatura, dispositivo=dispositivo)
    otimizador = optim.AdamW(modelo.parameters(), lr=taxa_aprendizado, weight_decay=1e-6)

    melhor_perda_val = float("inf")
    epocas_sem_melhoria = 0
    historico_treino: list[float] = []
    historico_val: list[float] = []

    for epoca in range(1, epocas + 1):
        tempo_inicio = time.time()

        modelo.train()
        perda_treino_total = 0.0

        progresso_treino = tqdm(
            carregador_treino,
            desc=f"Treino Epoca {epoca}/{epocas}",
            leave=False,
        )
        for imagem1, imagem2, _ in progresso_treino:
            imagem1 = imagem1.to(dispositivo, non_blocking=usar_pin_memory)
            imagem2 = imagem2.to(dispositivo, non_blocking=usar_pin_memory)

            otimizador.zero_grad(set_to_none=True)
            _, proj1 = modelo(imagem1)
            _, proj2 = modelo(imagem2)
            perda = criterio(proj1, proj2)
            perda.backward()
            otimizador.step()

            perda_treino_total += perda.item()
            progresso_treino.set_postfix(ntxent=f"{perda.item():.4f}")

        perda_treino_media = perda_treino_total / len(carregador_treino)

        modelo.eval()
        perda_val_total = 0.0

        progresso_val = tqdm(
            carregador_val,
            desc=f"Validacao Epoca {epoca}/{epocas}",
            leave=False,
        )
        with torch.no_grad():
            for imagem1, imagem2, _ in progresso_val:
                imagem1 = imagem1.to(dispositivo, non_blocking=usar_pin_memory)
                imagem2 = imagem2.to(dispositivo, non_blocking=usar_pin_memory)

                _, proj1 = modelo(imagem1)
                _, proj2 = modelo(imagem2)
                perda = criterio(proj1, proj2)

                perda_val_total += perda.item()
                progresso_val.set_postfix(ntxent=f"{perda.item():.4f}")

        perda_val_media = perda_val_total / len(carregador_val)
        tempo_epoca = time.time() - tempo_inicio

        historico_treino.append(perda_treino_media)
        historico_val.append(perda_val_media)

        if perda_val_media < melhor_perda_val:
            melhor_perda_val = perda_val_media
            epocas_sem_melhoria = 0
            ponto_controle = {
                "epoca": epoca,
                "estadoModeloDict": modelo.state_dict(),
                "arquitetura": arquitetura,
                "dimensaoProjecao": dimensao_projecao,
                "tamanhoImagem": tamanho_imagem,
                "mediaNormalizacao": tuple(media),
                "desvioNormalizacao": tuple(desvio),
                "perda": perda_val_media,
            }
            torch.save(ponto_controle, caminho_modelo)
            marca = "Nova melhor marca"
        else:
            epocas_sem_melhoria += 1
            marca = f"Sem melhoria: {epocas_sem_melhoria}/{paciencia}"

        print(
            f"Epoca [{epoca}/{epocas}] -> "
            f"Treino NT-Xent: {perda_treino_media:.4f} | "
            f"Val NT-Xent: {perda_val_media:.4f} | "
            f"Tempo: {tempo_epoca:.2f}s ({marca})"
        )

        if epocas_sem_melhoria >= paciencia:
            print(f"Early stopping acionado na epoca {epoca}.")
            break

    print("Gerando curvas de aprendizado...")
    plt.figure(figsize=(10, 5))
    eixo_x = range(1, len(historico_treino) + 1)
    plt.plot(eixo_x, historico_treino, label="Treino", marker="o")
    plt.plot(eixo_x, historico_val, label="Validacao", marker="x")
    plt.xlabel("Epocas")
    plt.ylabel("Perda NT-Xent")
    plt.title(f"Curva de aprendizado - {arquitetura}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    caminho_grafico = pasta_graficos / f"curva_aprendizado_{arquitetura}.png"
    plt.savefig(caminho_grafico, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"Treinamento finalizado. Melhor modelo salvo em: {caminho_modelo}")
    print(f"Grafico de aprendizado salvo em: {caminho_grafico}")
