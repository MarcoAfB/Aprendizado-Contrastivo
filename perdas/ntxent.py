from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerdaNTXent(nn.Module):

    def __init__(self, temperatura = 0.5, dispositivo = "cpu"):
        super().__init__()

        self.temperatura = float(temperatura)
        self.dispositivo = torch.device(dispositivo)

    def forward(self, projecoesI: torch.Tensor, projecoesJ: torch.Tensor) -> torch.Tensor:

        tamanho_lote = projecoesI.size(0)
        projecoes_i = F.normalize(projecoesI, dim=1)
        projecoes_j = F.normalize(projecoesJ, dim=1)
        representacoes = torch.cat([projecoes_i, projecoes_j], dim=0)

        logits = torch.matmul(representacoes, representacoes.T) / self.temperatura
        mascara_diagonal = torch.eye(
            2 * tamanho_lote,
            dtype=torch.bool,
            device=logits.device,
        )
        logits = logits.masked_fill(mascara_diagonal, torch.finfo(logits.dtype).min)

        alvos = torch.arange(2 * tamanho_lote, device=logits.device)
        alvos = (alvos + tamanho_lote) % (2 * tamanho_lote)
        return F.cross_entropy(logits, alvos)
