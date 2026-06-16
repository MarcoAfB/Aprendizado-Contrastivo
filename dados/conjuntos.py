import random
from collections.abc import Sequence
from pathlib import Path

from torch.utils.data import Dataset, Subset
from torchvision.datasets import CIFAR10, ImageFolder

from dados.transformacoes import (
    IMAGENET_DESVIO,
    IMAGENET_MEDIA,
    TransformacaoAvaliacaoTorchvision,
    TransformacaoSimCLRTorchvision,
)
from utils.arquivos import RAIZ_PROJETO


class WrapperConjuntoContrastivo(Dataset):

    def __init__(self, conjuntoBase):
        self.conjuntoBase = conjuntoBase

    def __len__(self):
        return len(self.conjuntoBase)

    def __getitem__(self, idx):
        dados, alvo = self.conjuntoBase[idx]
        imagem1, imagem2 = dados
        return imagem1, imagem2, alvo


def _aplicar_subconjunto(conjunto, tamanho_subconjunto: int | None):
    if tamanho_subconjunto is None or tamanho_subconjunto >= len(conjunto):
        return conjunto

    indices = list(range(len(conjunto)))
    random.shuffle(indices)
    return Subset(conjunto, indices[:tamanho_subconjunto])


def obterConjuntoContrastivo(
    diretorioRaiz,
    tamanho = 32,
    tamanhoSubconjunto = None,
    usarCifarNativo = False,
    ehTreino = True,
    media = IMAGENET_MEDIA,
    desvio = IMAGENET_DESVIO,
):
    transformacao = TransformacaoSimCLRTorchvision(tamanho, media=media, desvio=desvio)
    if usarCifarNativo:
        print("Usando CIFAR-10 nativo do torchvision.")
        conjunto_base = CIFAR10(
            root=str(RAIZ_PROJETO / "dados"),
            train=ehTreino,
            download=True,
            transform=transformacao,
        )
    else:
        conjunto_base = ImageFolder(str(Path(diretorioRaiz)), transform=transformacao)

    conjunto_contrastivo = WrapperConjuntoContrastivo(conjunto_base)
    return _aplicar_subconjunto(conjunto_contrastivo, tamanhoSubconjunto)


def obterConjuntoAvaliacao(
    diretorioRaiz,
    tamanho = 32,
    tamanhoSubconjunto = None,
    usarCifarNativo = False,
    ehTreino = True,
    media = IMAGENET_MEDIA,
    desvio = IMAGENET_DESVIO,
):
    transformacao = TransformacaoAvaliacaoTorchvision(tamanho, media=media, desvio=desvio)
    if usarCifarNativo:
        print("Usando CIFAR-10 nativo do torchvision.")
        conjunto = CIFAR10(
            root=str(RAIZ_PROJETO / "dados"),
            train=ehTreino,
            download=True,
            transform=transformacao,
        )
    else:
        conjunto = ImageFolder(str(Path(diretorioRaiz)), transform=transformacao)

    return _aplicar_subconjunto(conjunto, tamanhoSubconjunto)


def obter_nomes_classes(conjunto) -> list[str]:
    if hasattr(conjunto, "classes"):
        return list(conjunto.classes)
    if hasattr(conjunto, "dataset"):
        return obter_nomes_classes(conjunto.dataset)
    if hasattr(conjunto, "conjuntoBase"):
        return obter_nomes_classes(conjunto.conjuntoBase)
    return [f"Classe {i}" for i in range(10)]
