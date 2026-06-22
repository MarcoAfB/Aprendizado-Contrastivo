"""Visualizacao de embeddings por t-SNE e metricas de distancia."""

from __future__ import annotations

import inspect

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import DataLoader

from dados import obterConjuntoAvaliacao, obter_estatisticas_normalizacao, obter_nomes_classes
from modelos import ARQUITETURA_SUPORTADA
from utils.arquivos import (
    criar_diretorios_saida,
    resolver_checkpoint_entrada,
    resolver_diretorio_dataset,
)
from utils.checkpoints import carregar_modelo_contrastivo
from utils.dispositivo import registrar_dispositivo, selecionar_dispositivo


def _kwargs_tsne(perplexidade: int, iteracoes_maximas: int):
    kwargs = {
        "n_components": 2,
        "perplexity": perplexidade,
        "random_state": 42,
        "init": "pca",
        "learning_rate": "auto",
    }
    assinatura = inspect.signature(TSNE.__init__)
    if "max_iter" in assinatura.parameters:
        kwargs["max_iter"] = iteracoes_maximas
    else:
        kwargs["n_iter"] = iteracoes_maximas
    return kwargs


def _calcular_matriz_distancias(representacoes: np.ndarray, alvos: np.ndarray, nomes_classes: list[str]):
    qtd_amostras = min(2000, len(alvos))
    indices = np.random.default_rng(42).choice(len(alvos), qtd_amostras, replace=False)
    reps_amostra = representacoes[indices]
    alvos_amostra = alvos[indices]

    matriz_distancia = euclidean_distances(reps_amostra)
    mascara_intra = alvos_amostra[:, None] == alvos_amostra[None, :]
    np.fill_diagonal(mascara_intra, False)
    mascara_inter = alvos_amostra[:, None] != alvos_amostra[None, :]

    dist_intra = float(np.mean(matriz_distancia[mascara_intra]))
    dist_inter = float(np.mean(matriz_distancia[mascara_inter]))

    classes_presentes = np.unique(alvos_amostra)
    matriz_classes = np.zeros((len(classes_presentes), len(classes_presentes)))
    for i, classe_i in enumerate(classes_presentes):
        for j, classe_j in enumerate(classes_presentes):
            mascara_i = alvos_amostra == classe_i
            mascara_j = alvos_amostra == classe_j
            submatriz = matriz_distancia[mascara_i][:, mascara_j]
            if classe_i == classe_j and submatriz.shape[0] > 1:
                soma = np.sum(submatriz) - np.trace(submatriz)
                qtd = submatriz.size - submatriz.shape[0]
                matriz_classes[i, j] = soma / qtd if qtd else 0.0
            else:
                matriz_classes[i, j] = float(np.mean(submatriz)) if submatriz.size else 0.0

    nomes_presentes = [
        nomes_classes[int(classe)] if int(classe) < len(nomes_classes) else f"Classe {classe}"
        for classe in classes_presentes
    ]
    return dist_intra, dist_inter, matriz_classes, nomes_presentes


def visualizarEmbeddings(arquitetura: str, configuracao: dict):
    """Gera t-SNE estatico/interativo e heatmap de distancias entre classes."""

    if arquitetura != ARQUITETURA_SUPORTADA:
        raise ValueError(
            f"Arquitetura invalida: {arquitetura}. Use apenas '{ARQUITETURA_SUPORTADA}'."
        )

    diretorio_teste = resolver_diretorio_dataset(
        configuracao.get("diretorioTeste", "./cifar10/test"),
        "test",
    )
    caminho_checkpoint = resolver_checkpoint_entrada(configuracao, "pontoControle")
    tamanho_lote = int(configuracao.get("tamanhoLote", 128))
    tamanho_subconjunto = configuracao.get("tamanhoSubconjunto", 1000)
    perplexidade = int(configuracao.get("perplexidade", 30))
    iteracoes_maximas = int(configuracao.get("iteracoesMaximas", 1000))
    trabalhadores = int(configuracao.get("trabalhadores", 2))
    usar_cifar_nativo = bool(configuracao.get("usarCifarNativo", False))
    exibir_grafico = bool(configuracao.get("exibirGrafico", False))
    tamanho_imagem_config = configuracao.get("tamanhoImagem")

    _, _, pasta_graficos = criar_diretorios_saida(configuracao)
    dispositivo = selecionar_dispositivo()
    registrar_dispositivo(dispositivo)

    print(f"Carregando checkpoint: {caminho_checkpoint}")
    modelo, checkpoint = carregar_modelo_contrastivo(
        caminho_checkpoint,
        dispositivo=dispositivo,
        arquitetura_fallback=arquitetura,
        tamanho_imagem=int(tamanho_imagem_config) if tamanho_imagem_config else None,
        usar_pesos_pre_treinados=bool(configuracao.get("usarPesosPreTreinados", True)),
    )
    arquitetura_checkpoint = checkpoint.get("arquitetura", arquitetura)
    tamanho_imagem = int(checkpoint.get("tamanhoImagem", tamanho_imagem_config or 32))
    media_config, desvio_config = obter_estatisticas_normalizacao(configuracao)
    media = tuple(checkpoint.get("mediaNormalizacao", media_config))
    desvio = tuple(checkpoint.get("desvioNormalizacao", desvio_config))

    print(f"Carregando dataset de teste: {diretorio_teste}")
    conjunto_teste = obterConjuntoAvaliacao(
        diretorio_teste,
        tamanho=tamanho_imagem,
        tamanhoSubconjunto=tamanho_subconjunto,
        usarCifarNativo=usar_cifar_nativo,
        ehTreino=False,
        media=media,
        desvio=desvio,
    )
    if len(conjunto_teste) < 3:
        raise ValueError("Sao necessarias pelo menos 3 amostras para t-SNE.")

    nomes_classes = obter_nomes_classes(conjunto_teste)
    carregador = DataLoader(
        conjunto_teste,
        batch_size=tamanho_lote,
        shuffle=False,
        num_workers=trabalhadores,
        pin_memory=dispositivo.type == "cuda",
        persistent_workers=trabalhadores > 0,
    )

    representacoes_lista = []
    alvos_lista = []
    codificador = modelo.codificador
    codificador.eval()
    print(f"Extraindo representacoes de {len(conjunto_teste)} amostras...")
    with torch.no_grad():
        for imagens, alvos in carregador:
            imagens = imagens.to(dispositivo, non_blocking=dispositivo.type == "cuda")
            representacoes = codificador(imagens)
            representacoes_lista.append(representacoes.cpu().numpy())
            alvos_lista.append(alvos.numpy())

    representacoes = np.concatenate(representacoes_lista, axis=0)
    alvos = np.concatenate(alvos_lista, axis=0)
    print(f"Matriz de representacoes: {representacoes.shape}")

    perplexidade_segura = min(perplexidade, max(2, (len(conjunto_teste) - 1) // 3))
    if perplexidade_segura != perplexidade:
        print(f"Perplexidade ajustada de {perplexidade} para {perplexidade_segura}.")

    tsne = TSNE(**_kwargs_tsne(perplexidade_segura, iteracoes_maximas))
    projecoes_2d = tsne.fit_transform(representacoes)

    dist_intra, dist_inter, matriz_classes, nomes_presentes = _calcular_matriz_distancias(
        representacoes,
        alvos,
        nomes_classes,
    )
    print("=" * 60)
    print("ANALISE DE AGRUPAMENTO DOS EMBEDDINGS")
    print(f"Intra-classe: {dist_intra:.4f}")
    print(f"Inter-classe: {dist_inter:.4f}")
    print("Status:", "bom agrupamento" if dist_intra < dist_inter else "classes ainda sobrepostas")
    print("=" * 60)

    caminho_tsne = pasta_graficos / f"tsne_estatico_{arquitetura_checkpoint}.png"
    plt.figure(figsize=(12, 9), dpi=150)
    plt.grid(True, linestyle="--", alpha=0.35, color="#D3D3D3")
    plt.gca().set_facecolor("#FAFAFA")
    mapa_cores = plt.get_cmap("tab10")

    for indice_classe in np.unique(alvos):
        mascara = alvos == indice_classe
        nome = (
            nomes_classes[int(indice_classe)]
            if int(indice_classe) < len(nomes_classes)
            else f"Classe {indice_classe}"
        )
        plt.scatter(
            projecoes_2d[mascara, 0],
            projecoes_2d[mascara, 1],
            label=nome,
            color=mapa_cores(int(indice_classe) % 10),
            alpha=0.8,
            edgecolors="white",
            linewidths=0.4,
            s=38,
        )

    plt.title(
        f"t-SNE das representacoes - {arquitetura_checkpoint}\n"
        f"Intra: {dist_intra:.2f} | Inter: {dist_inter:.2f}",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )
    plt.xlabel("Dimensao t-SNE 1")
    plt.ylabel("Dimensao t-SNE 2")
    plt.legend(title="Classes", bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(caminho_tsne, bbox_inches="tight")
    if not exibir_grafico:
        plt.close()
    print(f"t-SNE estatico salvo em: {caminho_tsne}")

    caminho_heatmap = pasta_graficos / f"heatmap_distancias_{arquitetura_checkpoint}.png"
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    imagem = ax.imshow(matriz_classes, cmap="YlOrRd", aspect="auto")
    fig.colorbar(imagem, ax=ax, label="Distancia media")
    ax.set_xticks(np.arange(len(nomes_presentes)))
    ax.set_xticklabels(nomes_presentes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(nomes_presentes)))
    ax.set_yticklabels(nomes_presentes)
    ax.set_title("Distancias medias entre classes", pad=18)
    limite_texto = np.max(matriz_classes) * 0.6 if matriz_classes.size else 0.0
    for i in range(matriz_classes.shape[0]):
        for j in range(matriz_classes.shape[1]):
            valor = matriz_classes[i, j]
            cor = "white" if valor > limite_texto else "black"
            ax.text(j, i, f"{valor:.1f}", ha="center", va="center", color=cor, fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho_heatmap, bbox_inches="tight")
    if not exibir_grafico:
        plt.close(fig)
    print(f"Heatmap estatico salvo em: {caminho_heatmap}")

    try:
        import pandas as pd
        import plotly.express as px

        nomes_alvos = [
            nomes_classes[int(alvo)] if int(alvo) < len(nomes_classes) else f"Classe {alvo}"
            for alvo in alvos
        ]
        df = pd.DataFrame(
            {
                "t-SNE 1": projecoes_2d[:, 0],
                "t-SNE 2": projecoes_2d[:, 1],
                "Classe": nomes_alvos,
            }
        )
        fig_tsne = px.scatter(
            df,
            x="t-SNE 1",
            y="t-SNE 2",
            color="Classe",
            hover_data=["Classe"],
            title=f"Explorador t-SNE - Intra {dist_intra:.2f} | Inter {dist_inter:.2f}",
        )
        caminho_html = pasta_graficos / f"tsne_interativo_{arquitetura_checkpoint}.html"
        fig_tsne.write_html(caminho_html)
        print(f"t-SNE interativo salvo em: {caminho_html}")

        fig_heatmap = px.imshow(
            matriz_classes,
            labels={"x": "Classe", "y": "Classe", "color": "Distancia"},
            x=nomes_presentes,
            y=nomes_presentes,
            color_continuous_scale="YlOrRd",
            title="Distancias medias entre classes",
            text_auto=".1f",
        )
        caminho_heatmap_html = pasta_graficos / f"heatmap_interativo_{arquitetura_checkpoint}.html"
        fig_heatmap.write_html(caminho_heatmap_html)
        print(f"Heatmap interativo salvo em: {caminho_heatmap_html}")
    except ImportError:
        print("plotly/pandas nao instalados; visualizacao HTML ignorada.")

    if exibir_grafico:
        plt.show()
