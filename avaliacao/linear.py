from __future__ import annotations

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dados import obterConjuntoAvaliacao, obter_estatisticas_normalizacao
from modelos import ARQUITETURA_SUPORTADA
from utils.arquivos import (
    criar_diretorios_saida,
    resolver_checkpoint_entrada,
    resolver_diretorio_dataset,
)
from utils.checkpoints import carregar_modelo_contrastivo
from utils.dispositivo import registrar_dispositivo, selecionar_dispositivo
from utils.progresso import obter_tqdm


def avaliarLinear(arquitetura: str, configuracao: dict):
    """Treina e testa um classificador linear sobre o encoder congelado."""

    if arquitetura != ARQUITETURA_SUPORTADA:
        raise ValueError(
            f"Arquitetura invalida: {arquitetura}. Use apenas '{ARQUITETURA_SUPORTADA}'."
        )

    diretorio_treino = resolver_diretorio_dataset(
        configuracao.get("diretorioTreino", "./cifar10/train"),
        "train",
    )
    diretorio_teste = resolver_diretorio_dataset(
        configuracao.get("diretorioTeste", "./cifar10/test"),
        "test",
    )
    caminho_checkpoint = resolver_checkpoint_entrada(configuracao, "pontoControle")
    epocas_avaliacao = int(configuracao.get("epocasAvaliacao", 10))
    tamanho_lote = int(configuracao.get("tamanhoLote", 128))
    taxa_aprendizado = float(configuracao.get("taxaAprendizadoAvaliacao", 1e-3))
    tamanho_subconjunto = configuracao.get("tamanhoSubconjunto", None)
    trabalhadores = int(configuracao.get("trabalhadores", 2))
    usar_cifar_nativo = bool(configuracao.get("usarCifarNativo", False))
    paciencia = int(configuracao.get("pacienciaEarlyStop", 3))
    tamanho_imagem = int(configuracao.get("tamanhoImagem", 32))
    media, desvio = obter_estatisticas_normalizacao(configuracao)

    _, pasta_modelos, pasta_graficos = criar_diretorios_saida(configuracao)
    dispositivo = selecionar_dispositivo()
    registrar_dispositivo(dispositivo)
    tqdm = obter_tqdm()

    print(f"Carregando checkpoint: {caminho_checkpoint}")
    modelo_contrastivo, checkpoint = carregar_modelo_contrastivo(
        caminho_checkpoint,
        dispositivo=dispositivo,
        arquitetura_fallback=arquitetura,
        tamanho_imagem=tamanho_imagem,
        usar_pesos_pre_treinados=bool(configuracao.get("usarPesosPreTreinados", True)),
    )
    arquitetura_checkpoint = checkpoint.get("arquitetura", arquitetura)
    print(
        f"Checkpoint carregado: {arquitetura_checkpoint}, "
        f"epoca {checkpoint.get('epoca', 'desconhecida')}"
    )

    codificador = modelo_contrastivo.codificador
    codificador.eval()
    for parametro in codificador.parameters():
        parametro.requires_grad = False

    print("Carregando datasets para linear probing...")
    print(f"Treino: {diretorio_treino}")
    print(f"Teste: {diretorio_teste}")
    conjunto_treino_completo = obterConjuntoAvaliacao(
        diretorio_treino,
        tamanho=tamanho_imagem,
        tamanhoSubconjunto=tamanho_subconjunto,
        usarCifarNativo=usar_cifar_nativo,
        ehTreino=True,
        media=media,
        desvio=desvio,
    )
    conjunto_teste = obterConjuntoAvaliacao(
        diretorio_teste,
        tamanho=tamanho_imagem,
        tamanhoSubconjunto=tamanho_subconjunto,
        usarCifarNativo=usar_cifar_nativo,
        ehTreino=False,
        media=media,
        desvio=desvio,
    )

    tamanho_treino = int(0.8 * len(conjunto_treino_completo))
    tamanho_val = len(conjunto_treino_completo) - tamanho_treino
    conjunto_treino, conjunto_val = random_split(
        conjunto_treino_completo,
        [tamanho_treino, tamanho_val],
        generator=torch.Generator().manual_seed(42),
    )

    print(f"Amostras treino linear: {len(conjunto_treino)}")
    print(f"Amostras validacao linear: {len(conjunto_val)}")
    print(f"Amostras teste linear: {len(conjunto_teste)}")

    usar_pin_memory = dispositivo.type == "cuda"
    kwargs_loader = {
        "batch_size": tamanho_lote,
        "num_workers": trabalhadores,
        "pin_memory": usar_pin_memory,
        "persistent_workers": trabalhadores > 0,
    }
    carregador_treino = DataLoader(conjunto_treino, shuffle=True, **kwargs_loader)
    carregador_val = DataLoader(conjunto_val, shuffle=False, **kwargs_loader)
    carregador_teste = DataLoader(conjunto_teste, shuffle=False, **kwargs_loader)

    numero_classes = len(getattr(conjunto_treino_completo, "classes", [])) or 10
    classificador = nn.Linear(512, numero_classes).to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    otimizador = optim.AdamW(classificador.parameters(), lr=taxa_aprendizado, weight_decay=1e-6)

    melhor_perda_val = float("inf")
    epocas_sem_melhoria = 0
    historico_perda_treino: list[float] = []
    historico_perda_val: list[float] = []
    historico_acc_treino: list[float] = []
    historico_acc_val: list[float] = []
    caminho_modelo_linear = pasta_modelos / f"classificador_linear_{arquitetura_checkpoint}.pth"

    print("Treinando classificador linear...")
    for epoca in range(1, epocas_avaliacao + 1):
        classificador.train()
        perda_total_treino = 0.0
        corretos_treino = 0
        total_treino = 0

        progresso_treino = tqdm(
            carregador_treino,
            desc=f"Treino Linear Epoca {epoca}/{epocas_avaliacao}",
            leave=False,
        )
        for imagens, alvos in progresso_treino:
            imagens = imagens.to(dispositivo, non_blocking=usar_pin_memory)
            alvos = alvos.to(dispositivo, non_blocking=usar_pin_memory)

            with torch.no_grad():
                representacoes = codificador(imagens)
            saidas = classificador(representacoes)
            perda = criterio(saidas, alvos)

            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            otimizador.step()

            perda_total_treino += perda.item()
            predito = saidas.argmax(dim=1)
            total_treino += alvos.size(0)
            corretos_treino += predito.eq(alvos).sum().item()
            progresso_treino.set_postfix(
                perda=f"{perda.item():.4f}",
                acc=f"{100.0 * corretos_treino / max(total_treino, 1):.2f}%",
            )

        perda_media_treino = perda_total_treino / max(len(carregador_treino), 1)
        acuracia_treino = 100.0 * corretos_treino / max(total_treino, 1)

        classificador.eval()
        perda_total_val = 0.0
        corretos_val = 0
        total_val = 0

        progresso_val = tqdm(
            carregador_val,
            desc=f"Validacao Linear Epoca {epoca}/{epocas_avaliacao}",
            leave=False,
        )
        with torch.no_grad():
            for imagens, alvos in progresso_val:
                imagens = imagens.to(dispositivo, non_blocking=usar_pin_memory)
                alvos = alvos.to(dispositivo, non_blocking=usar_pin_memory)

                representacoes = codificador(imagens)
                saidas = classificador(representacoes)
                perda = criterio(saidas, alvos)

                perda_total_val += perda.item()
                predito = saidas.argmax(dim=1)
                total_val += alvos.size(0)
                corretos_val += predito.eq(alvos).sum().item()
                progresso_val.set_postfix(
                    perda=f"{perda.item():.4f}",
                    acc=f"{100.0 * corretos_val / max(total_val, 1):.2f}%",
                )

        perda_media_val = perda_total_val / max(len(carregador_val), 1)
        acuracia_val = 100.0 * corretos_val / max(total_val, 1)

        historico_perda_treino.append(perda_media_treino)
        historico_perda_val.append(perda_media_val)
        historico_acc_treino.append(acuracia_treino)
        historico_acc_val.append(acuracia_val)

        if perda_media_val < melhor_perda_val:
            melhor_perda_val = perda_media_val
            epocas_sem_melhoria = 0
            torch.save(
                {
                    "epoca": epoca,
                    "estadoModeloDict": classificador.state_dict(),
                    "acuraciaVal": acuracia_val,
                    "numeroClasses": numero_classes,
                },
                caminho_modelo_linear,
            )
            marca = "Nova melhor marca"
        else:
            epocas_sem_melhoria += 1
            marca = f"Sem melhoria: {epocas_sem_melhoria}/{paciencia}"

        print(
            f"Epoca [{epoca}/{epocas_avaliacao}] -> "
            f"Treino: {perda_media_treino:.4f} (Acc {acuracia_treino:.2f}%) | "
            f"Val: {perda_media_val:.4f} (Acc {acuracia_val:.2f}%) ({marca})"
        )

        if epocas_sem_melhoria >= paciencia:
            print(f"Early stopping acionado na epoca {epoca}.")
            break

    print(f"Carregando melhor classificador: {caminho_modelo_linear}")
    if caminho_modelo_linear.exists():
        estado_linear = torch.load(caminho_modelo_linear, map_location=dispositivo)
        classificador.load_state_dict(estado_linear["estadoModeloDict"])

    classificador.eval()
    corretos_teste = 0
    total_teste = 0
    progresso_teste = tqdm(carregador_teste, desc="Avaliando teste", leave=True)

    with torch.no_grad():
        for imagens, alvos in progresso_teste:
            imagens = imagens.to(dispositivo, non_blocking=usar_pin_memory)
            alvos = alvos.to(dispositivo, non_blocking=usar_pin_memory)
            representacoes = codificador(imagens)
            saidas = classificador(representacoes)
            predito = saidas.argmax(dim=1)
            total_teste += alvos.size(0)
            corretos_teste += predito.eq(alvos).sum().item()
            progresso_teste.set_postfix(acc=f"{100.0 * corretos_teste / max(total_teste, 1):.2f}%")

    acuracia_teste = 100.0 * corretos_teste / max(total_teste, 1)
    print("=" * 60)
    print(f"RESULTADO GLOBAL DO LINEAR PROBING: {acuracia_teste:.2f}%")
    print("=" * 60)

    print("Gerando graficos do linear probing...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    eixo_x = range(1, len(historico_perda_treino) + 1)
    ax1.plot(eixo_x, historico_perda_treino, label="Treino", marker="o")
    ax1.plot(eixo_x, historico_perda_val, label="Validacao", marker="x")
    ax1.set_xlabel("Epocas")
    ax1.set_ylabel("CrossEntropy")
    ax1.set_title("Perda - classificador linear")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(eixo_x, historico_acc_treino, label="Treino", marker="o")
    ax2.plot(eixo_x, historico_acc_val, label="Validacao", marker="x")
    ax2.set_xlabel("Epocas")
    ax2.set_ylabel("Acuracia (%)")
    ax2.set_title("Acuracia - classificador linear")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    caminho_grafico = pasta_graficos / f"curva_linear_{arquitetura_checkpoint}.png"
    fig.savefig(caminho_grafico, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Avaliacao linear concluida. Classificador salvo em: {caminho_modelo_linear}")
    print(f"Grafico salvo em: {caminho_grafico}")
