"""Modelos do pipeline."""

from modelos.simclr import (
    ARQUITETURA_SUPORTADA,
    WrapperSimCLR,
    obterModelo,
    obterResNet18PreTreinada,
)

__all__ = [
    "ARQUITETURA_SUPORTADA",
    "WrapperSimCLR",
    "obterModelo",
    "obterResNet18PreTreinada",
]
