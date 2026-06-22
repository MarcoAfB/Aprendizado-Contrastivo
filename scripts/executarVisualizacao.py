import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import carregarConfiguracao
from modelos import ARQUITETURA_SUPORTADA
from utils.arquivos import RAIZ_PROJETO
from visualizacao import visualizarEmbeddings


if __name__ == "__main__":
    caminhoArquivoConfig = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else RAIZ_PROJETO / "configuracoes" / "configuracao.yaml"
    )
    print(f"Lendo configuracoes do arquivo: {caminhoArquivoConfig}")

    config = carregarConfiguracao(caminhoArquivoConfig)
    arqModelo = config.get("arquitetura", ARQUITETURA_SUPORTADA)
    visualizarEmbeddings(arquitetura=arqModelo, configuracao=config)
