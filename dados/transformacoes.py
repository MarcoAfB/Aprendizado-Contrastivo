from collections.abc import Mapping, Sequence

import torch
import torchvision.transforms as transforms

IMAGENET_MEDIA = (0.485, 0.456, 0.406)
IMAGENET_DESVIO = (0.229, 0.224, 0.225)


def _tupla_float(valor, padrao):
    if valor is None:
        return padrao
    if len(valor) != 3:
        raise ValueError("A media/desvio de normalizacao deve ter exatamente 3 valores.")
    return tuple(float(v) for v in valor)


def obter_estatisticas_normalizacao(configuracao,):
    configuracao = configuracao or {}
    media = _tupla_float(configuracao.get("mediaNormalizacao"), IMAGENET_MEDIA)
    desvio = _tupla_float(configuracao.get("desvioNormalizacao"), IMAGENET_DESVIO)
    return media, desvio


def desnormalizar_tensor(imagens, media = IMAGENET_MEDIA, desvio = IMAGENET_DESVIO):

    if imagens.ndim == 3:
        imagens = imagens.unsqueeze(0)

    media_tensor = torch.tensor(media, device=imagens.device, dtype=imagens.dtype).view(1, 3, 1, 1)
    desvio_tensor = torch.tensor(desvio, device=imagens.device, dtype=imagens.dtype).view(1, 3, 1, 1)
    imagens = imagens * desvio_tensor + media_tensor
    return imagens.clamp(0.0, 1.0)


class TransformacaoSimCLRTorchvision:

    def __init__(self, tamanho = 32, media = IMAGENET_MEDIA, desvio = IMAGENET_DESVIO):
        distorcao_cores = transforms.ColorJitter(0.8, 0.8, 0.8, 0.2)
        self.transformacao = transforms.Compose(
            [
                transforms.RandomResizedCrop(size=tamanho, scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([distorcao_cores], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(media, desvio),
            ]
        )

    def __call__(self, imagem):
        return self.transformacao(imagem), self.transformacao(imagem)


class TransformacaoAvaliacaoTorchvision:

    def __init__(self, tamanho = 32, media = IMAGENET_MEDIA, desvio = IMAGENET_DESVIO):
        self.transformacao = transforms.Compose(
            [
                transforms.Resize((tamanho, tamanho)),
                transforms.ToTensor(),
                transforms.Normalize(media, desvio),
            ]
        )

    def __call__(self, imagem):
        return self.transformacao(imagem)
