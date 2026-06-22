"""Leitura de configuracoes do projeto."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RAIZ_PROJETO = Path(__file__).resolve().parent


def _converter_valor_yaml_simples(valor: str) -> Any:
    valor = valor.strip()
    if "#" in valor:
        valor = valor.split("#", 1)[0].strip()

    valor_minusculo = valor.lower()
    if valor_minusculo == "true":
        return True
    if valor_minusculo == "false":
        return False
    if valor_minusculo in {"none", "null"}:
        return None

    try:
        if "." in valor or "e" in valor_minusculo:
            return float(valor)
        return int(valor)
    except ValueError:
        pass

    if (valor.startswith('"') and valor.endswith('"')) or (
        valor.startswith("'") and valor.endswith("'")
    ):
        return valor[1:-1]
    return valor


def carregarConfiguracao(caminhoArquivo: str | Path) -> dict[str, Any]:
    """Carrega um arquivo YAML de configuracao.

    Usa PyYAML quando disponivel. O fallback cobre o formato chave: valor usado
    neste projeto, mantendo a execucao local simples.
    """

    caminho = Path(caminhoArquivo)
    if not caminho.is_absolute() and not caminho.exists():
        candidatos = [
            RAIZ_PROJETO / caminho,
            RAIZ_PROJETO / "configuracoes" / caminho,
        ]
        caminho = next((candidato for candidato in candidatos if candidato.exists()), candidatos[-1])

    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de configuracao nao encontrado: {caminho}")

    try:
        import yaml
    except ImportError:
        configuracao: dict[str, Any] = {}
        with caminho.open("r", encoding="utf-8") as arquivo:
            for linha in arquivo:
                linha = linha.strip()
                if not linha or linha.startswith("#") or ":" not in linha:
                    continue
                chave, valor = linha.split(":", 1)
                configuracao[chave.strip()] = _converter_valor_yaml_simples(valor)
        return configuracao

    with caminho.open("r", encoding="utf-8") as arquivo:
        dados = yaml.safe_load(arquivo)
    return dados or {}
