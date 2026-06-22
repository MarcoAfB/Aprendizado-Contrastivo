"""Carregamento robusto do tqdm para terminal e notebook."""

from __future__ import annotations


def obter_tqdm():
    try:
        from tqdm.notebook import tqdm

        tqdm(range(0)).close()
        return tqdm
    except (ImportError, NameError, AttributeError):
        from tqdm import tqdm

        return tqdm
