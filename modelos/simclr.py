from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as modelos_torchvision


ARQUITETURA_SUPORTADA = "resnet18"


def obterResNet18PreTreinada():
    modelo = modelos_torchvision.resnet18(weights=None)
    modelo.fc = nn.Identity()
    return modelo


class WrapperSimCLR(nn.Module):

    def __init__(
        self,
        codificador,
        dimSaidaCodificador = 512,
        dimProjecao = 128,
    ):
        super().__init__()
        self.codificador = codificador
        self.projetor = nn.Sequential(
            nn.Linear(dimSaidaCodificador, dimSaidaCodificador),
            nn.BatchNorm1d(dimSaidaCodificador),
            nn.ReLU(inplace=True),
            nn.Linear(dimSaidaCodificador, dimProjecao),
        )

    def forward(self, x):
        h = self.codificador(x)
        z = self.projetor(h)
        return h, z


def obterModelo(
    nomeArquitetura = ARQUITETURA_SUPORTADA,
    dimProjecao = 128,
    tamanhoImagem = 32,
):

    codificador = obterResNet18PreTreinada()
    return WrapperSimCLR(
        codificador=codificador,
        dimSaidaCodificador=512,
        dimProjecao=dimProjecao,
    )
