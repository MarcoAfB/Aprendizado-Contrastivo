"""Visualizacao simples de amostras do dataset."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, ImageFolder

from utils.arquivos import RAIZ_PROJETO


def plotarMatrizAmostras(exibir: bool = True):
    transformacao_visualizacao = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ]
    )
    diretorio_treino = RAIZ_PROJETO / "cifar10" / "train"

    print(f"Carregando imagens de {diretorio_treino}...")
    if os.path.exists(diretorio_treino):
        conjunto_dados = ImageFolder(str(diretorio_treino), transform=transformacao_visualizacao)
        nomes_classes = conjunto_dados.classes
    else:
        print("Pasta cifar10/train nao encontrada. Usando CIFAR10 nativo.")
        conjunto_dados = CIFAR10(
            root=str(RAIZ_PROJETO / "dados"),
            train=True,
            download=True,
            transform=transformacao_visualizacao,
        )
        nomes_classes = conjunto_dados.classes

    amostras_por_classe = 5
    qtd_classes = len(nomes_classes)
    imagens_agrupadas = {i: [] for i in range(qtd_classes)}

    for imagem, rotulo in conjunto_dados:
        if len(imagens_agrupadas[rotulo]) < amostras_por_classe:
            imagens_agrupadas[rotulo].append(imagem)
        if all(len(imgs) == amostras_por_classe for imgs in imagens_agrupadas.values()):
            break

    fig, eixos = plt.subplots(qtd_classes, amostras_por_classe, figsize=(10, 20), dpi=150)
    fig.subplots_adjust(wspace=0.1, hspace=0.3)

    for indice_classe in range(qtd_classes):
        for indice_amostra, imagem_tensor in enumerate(imagens_agrupadas[indice_classe]):
            eixo = eixos[indice_classe, indice_amostra]
            imagem_plot = np.transpose(imagem_tensor.numpy(), (1, 2, 0))
            eixo.imshow(imagem_plot)
            eixo.axis("off")
            if indice_amostra == 0:
                eixo.set_title(nomes_classes[indice_classe], fontsize=12, fontweight="bold", loc="left")

    plt.suptitle("Amostras do dataset", fontsize=16, fontweight="bold", y=0.92)
    pasta_graficos = RAIZ_PROJETO / "saidas" / "graficos"
    os.makedirs(pasta_graficos, exist_ok=True)
    caminho_grade = pasta_graficos / "amostras_dataset.png"
    plt.savefig(caminho_grade, bbox_inches="tight")
    print(f"Grade de exemplos salva em: {caminho_grade}")
    if exibir:
        plt.show()
    else:
        plt.close(fig)
