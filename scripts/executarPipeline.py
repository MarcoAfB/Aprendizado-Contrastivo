import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao import avaliarLinear
from config import carregarConfiguracao
from modelos import ARQUITETURA_SUPORTADA
from treino import treinarContrastivo
from utils.arquivos import RAIZ_PROJETO
from visualizacao import plotarMatrizAmostras, visualizarEmbeddings


def executarPipeline(configuracao: dict) -> None:
    arquitetura = configuracao.get("arquitetura", ARQUITETURA_SUPORTADA)

    etapas = [
        ("amostras do dataset", lambda: plotarMatrizAmostras(exibir=False)),
        ("treinamento contrastivo", lambda: treinarContrastivo(arquitetura, configuracao)),
        ("avaliacao linear", lambda: avaliarLinear(arquitetura, configuracao)),
        ("visualizacao t-SNE", lambda: visualizarEmbeddings(arquitetura, configuracao)),
    ]

    for indice, (nome, funcao) in enumerate(etapas, start=1):
        print("\n" + "=" * 72)
        print(f"ETAPA {indice}/{len(etapas)}: {nome.upper()}")
        print("=" * 72)
        funcao()

    print("\nPipeline completo finalizado.")


if __name__ == "__main__":
    caminhoArquivoConfig = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else RAIZ_PROJETO / "configuracoes" / "configuracao.yaml"
    )
    print(f"Lendo configuracoes do arquivo: {caminhoArquivoConfig}")

    config = carregarConfiguracao(caminhoArquivoConfig)
    executarPipeline(config)
