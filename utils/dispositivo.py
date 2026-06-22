"""Selecao e configuracao do dispositivo de execucao."""

from __future__ import annotations

import torch


def selecionar_dispositivo() -> torch.device:
    """Seleciona CUDA quando disponivel e aplica ajustes seguros de performance."""

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dispositivo.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    return dispositivo


def registrar_dispositivo(dispositivo: torch.device) -> None:
    print(f"Dispositivo em uso: {dispositivo}")
    if dispositivo.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
