from __future__ import annotations

import json
import logging
import sys
import time
import traceback

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ============================================================
# 00 — CONFIGURACOES
# ============================================================

VERSAO = "31_v3"

GOLD_DIR = None
REPORTS_DIR = None

ANO_RETROSPECTIVO = 2024

ANOS_VALIDACAO = [2020, 2021, 2022, 2023]

MODELO_PRINCIPAL = "catboost"

DPI = 300

MIN_GRUPO = 30

TOL_TAXAS = 0.021

KEYS = [
    "CO_IES",
    "CO_CURSO",
    "NU_ANO_INGRESSO",
    "ANO_ORIGEM",
]

TARGET_TADA = "TADA_FUTURA"
TARGET_D = "QT_DESISTENCIA_FUTURO"

MODELOS = [
    "baseline",
    "ridge",
    "binomial",
    "h4",
    "h5",
    "arvore",
    "catboost",
]

NOMES_MODELOS = {
    "baseline": "Baseline histórico",
    "ridge": "Ridge",
    "binomial": "Binomial",
    "h4": "Híbrido H4",
    "h5": "Híbrido H5",
    "arvore": "Árvore de decisão",
    "catboost": "CatBoost",
}

CRITERIOS = [
    "tada",
    "risco",
    "contagem",
]

NOMES_CRITERIOS = {
    "tada": "Taxa anual",
    "risco": "Risco condicional",
    "contagem": "Quantidade esperada",
}

CAPACIDADES = [
    0.01,
    0.05,
    0.10,
    0.20,
]

ORDEM_PORTES = [
    "1-10",
    "11-30",
    "31-100",
    "101-300",
    "301+",
]


# ============================================================
# 01 — IDENTIDADE VISUAL
# ============================================================

NAVY = "#19364A"
TEAL = "#146D73"
AMBER = "#B56B3F"
SLATE = "#586B75"

INK = "#263640"
WASH = "#F2F6F7"
HAIRLINE = "#D4DDE1"
LIGHTTEAL = "#DCEAEC"

BLUE = "#457A9F"
PURPLE = "#80679B"
OLIVE = "#8C9657"
GRAY = "#A0ADB4"

CORES_MODELOS = {
    "baseline": AMBER,
    "ridge": GRAY,
    "binomial": OLIVE,
    "h4": BLUE,
    "h5": PURPLE,
    "arvore": SLATE,
    "catboost": TEAL,
}

CORES_CRITERIOS = {
    "tada": BLUE,
    "risco": AMBER,
    "contagem": TEAL,
}

REGIOES = {
    1: "Norte",
    2: "Nordeste",
    3: "Sudeste",
    4: "Sul",
    5: "Centro-Oeste",
}

MODALIDADES = {
    1: "Presencial",
    2: "A distância",
}

# Conferir estes rotulos com o dicionario
# especifico dos indicadores do INEP.
#
# Codigos desconhecidos permanecem explicitos.
# Nenhuma categoria e descartada.

CATEGORIAS = {
    1: "Pública federal",
    2: "Pública estadual",
    3: "Pública municipal",
    4: "Privada com fins lucrativos",
    5: "Privada sem fins lucrativos",
    7: "Especial",
}

AREAS_CINE = {
    0: "Programas básicos",
    1: "Educação",
    2: "Artes e humanidades",
    3: "Ciências sociais e informação",
    4: "Negócios, administração e direito",
    5: "Ciências naturais e matemática",
    6: "Computação e TIC",
    7: "Engenharia e construção",
    8: "Agricultura e veterinária",
    9: "Saúde e bem-estar",
    10: "Serviços",
}


# ============================================================
# 02 — VARIAVEIS DE EXECUCAO
# ============================================================

logger = logging.getLogger("figuras_finais")

OUT_DIR = None
FIG_DIR = None
TAB_DIR = None

FIGURAS = []
AVISOS = []


# ============================================================
# 03 — UTILITARIOS
# ============================================================

def exigir(condicao, mensagem):

    if not bool(condicao):
        raise ValueError(mensagem)


def avisar(mensagem):

    AVISOS.append(str(mensagem))
    logger.warning(mensagem)


def fmt_num(x, casas=0):

    if pd.isna(x):
        return "—"

    return (
        f"{x:,.{casas}f}"
        .replace(",", "@")
        .replace(".", ",")
        .replace("@", ".")
    )


def fmt_pct(x, casas=1):

    return f"{fmt_num(x, casas)}%"


def rotular_codigo(valor, mapa):

    if pd.isna(valor):
        return "Não informado"

    texto = str(valor).strip()

    if texto.lower() in {
        "ausente",
        "nan",
        "null",
        "none",
        "",
    }:
        return "Não informado"

    try:

        numero = float(texto)

        if numero.is_integer():

            codigo = int(numero)

            return mapa.get(
                codigo,
                f"Código {codigo}",
            )

    except (TypeError, ValueError):
        pass

    return texto


def rotular_serie(serie, mapa):

    return serie.map(
        lambda v: rotular_codigo(v, mapa)
    )


def eixo_pct(ax, eixo="y", casas=0):

    formatter = mticker.FuncFormatter(
        lambda v, _: fmt_pct(v, casas)
    )

    if eixo == "y":
        ax.yaxis.set_major_formatter(formatter)

    else:
        ax.xaxis.set_major_formatter(formatter)


def eixo_decimal(ax, eixo="y", casas=1):

    formatter = mticker.FuncFormatter(
        lambda v, _: fmt_num(v, casas)
    )

    if eixo == "y":
        ax.yaxis.set_major_formatter(formatter)

    else:
        ax.xaxis.set_major_formatter(formatter)


def eixo_contagem(ax, eixo="y"):

    def formatador(x, _):

        if abs(x) >= 1_000_000:

            return (
                fmt_num(x / 1_000_000, 1)
                + " mi"
            )

        if abs(x) >= 1000:

            return (
                fmt_num(x / 1000)
                + " mil"
            )

        return fmt_num(x)

    formatter = mticker.FuncFormatter(
        formatador
    )

    if eixo == "y":
        ax.yaxis.set_major_formatter(formatter)

    else:
        ax.xaxis.set_major_formatter(formatter)


def preparar_eixo(ax, grade="y"):

    ax.grid(False)
    ax.grid(axis=grade)

    ax.tick_params(
        axis="both",
        length=0,
        pad=5,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.spines["bottom"].set_color(
        HAIRLINE
    )


def salvar_tabela(df, nome):

    caminho = TAB_DIR / nome

    if isinstance(df, pl.DataFrame):

        df.write_csv(caminho)

    else:

        df.to_csv(
            caminho,
            index=False,
            encoding="utf-8-sig",
        )

    logger.info(
        "Tabela: %s",
        caminho.name,
    )


def salvar_json(obj, caminho):

    caminho.write_text(

        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),

        encoding="utf-8",

    )


def ler_csv(pasta, nome):

    caminho = pasta / nome

    exigir(
        caminho.is_file(),
        f"Arquivo ausente: {caminho}",
    )

    return pd.read_csv(caminho)


def imprimir(df):

    if isinstance(df, pl.DataFrame):

        logger.info(
            "\n%s",
            df.write_csv(separator="\t"),
        )

    else:

        logger.info(
            "\n%s",
            df.to_string(index=False),
        )


# ============================================================
# 04 — CAMINHOS UNIVERSAIS
# ============================================================

def raizes_disponiveis():

    candidatos = [
        Path.cwd(),

        *[
            Path(p)
            for p in sys.path
            if p
        ],
    ]

    return list(

        dict.fromkeys([

            p.resolve()

            for p in candidatos

            if p.exists()

        ])

    )


def localizar_gold():

    candidatos = []

    if GOLD_DIR is not None:

        candidatos.append(
            Path(GOLD_DIR)
        )

    for raiz in raizes_disponiveis():

        candidatos.extend([

            raiz
            / "data"
            / "gold"
            / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz
            / "gold"
            / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz
            / "modelagem_longitudinal",

            raiz,

        ])

    obrigatorios = [
        "features_longitudinais.parquet",
        "alvos_longitudinais.parquet",
        "09_auditoria_vazamento.json",
    ]

    for pasta in candidatos:

        if all(
            (pasta / a).is_file()
            for a in obrigatorios
        ):

            return pasta.resolve()

    raise FileNotFoundError(
        "Gold longitudinal nao encontrada."
    )


def localizar_reports():

    candidatos = []

    if REPORTS_DIR is not None:

        candidatos.append(
            Path(REPORTS_DIR)
        )

    for raiz in raizes_disponiveis():

        candidatos.extend([
            raiz / "reports",
            raiz,
        ])

    for pasta in candidatos:

        if (

            pasta
            / "consolidacao_final"
            / "30_resumo_final.json"

        ).is_file():

            return pasta.resolve()

    raise FileNotFoundError(
        "Resultados do script 30 nao encontrados."
    )


# ============================================================
# 05 — LOGGING E ESTILO
# ============================================================

def configurar_logging():

    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):

        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)

    arquivo = logging.FileHandler(
        OUT_DIR / "31_execucao.log",
        encoding="utf-8",
        mode="w",
    )

    arquivo.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(arquivo)


def configurar_estilo():

    plt.rcParams.update({

        "figure.facecolor": "white",
        "axes.facecolor": "white",

        "font.family": "DejaVu Sans",
        "font.size": 10,

        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,

        "axes.labelsize": 10,
        "axes.labelcolor": INK,

        "axes.edgecolor": HAIRLINE,

        "axes.spines.top": False,
        "axes.spines.right": False,

        "axes.grid": True,
        "axes.axisbelow": True,

        "grid.color": HAIRLINE,
        "grid.alpha": 0.65,
        "grid.linewidth": 0.65,

        "xtick.color": SLATE,
        "ytick.color": SLATE,

        "xtick.labelsize": 9,
        "ytick.labelsize": 9,

        "legend.fontsize": 9,
        "legend.frameon": False,

        "lines.linewidth": 2,

        "savefig.dpi": DPI,
        "savefig.facecolor": "white",

        "pdf.fonttype": 42,
        "ps.fonttype": 42,

    })


# ============================================================
# 06 — EXPORTACAO DAS FIGURAS
# ============================================================

def salvar_figura(
    fig,
    nome,
    titulo,
    nota,
):

    # Sem titulo geral e sem fonte dentro
    # da imagem. Ambos serao inseridos
    # editorialmente no LaTeX.
    #
    # Titulos dos paineis sao preservados.

    caminhos = []

    for extensao in ["pdf", "png"]:

        caminho = (
            FIG_DIR
            / extensao
            / f"{nome}.{extensao}"
        )

        fig.savefig(

            caminho,

            dpi=DPI,

            bbox_inches="tight",

            pad_inches=0.12,

        )

        caminhos.append(
            str(caminho.relative_to(OUT_DIR))
        )

    FIGURAS.append({

        "id": nome,

        "titulo": titulo,

        "nota": nota,

        "arquivos": caminhos,

    })

    plt.close(fig)

    logger.info(
        "FIGURA %02d/10 | %s",
        len(FIGURAS),
        nome,
    )


# ============================================================
# 07 — AUDITORIA DO SCRIPT 30
# ============================================================

def auditar_consolidado(consolidado):

    resumo = json.loads(

        (
            consolidado
            / "30_resumo_final.json"
        ).read_text(encoding="utf-8-sig")

    )

    exigir(
        resumo["status"] == "CONCLUIDO",
        "Script 30 nao concluido.",
    )

    exigir(
        resumo["testes_sinteticos_aprovados"],
        "Testes sinteticos reprovados.",
    )

    exigir(
        resumo["contrato_09_aprovado"],
        "Contrato longitudinal reprovado.",
    )

    exigir(
        resumo["auditoria_26b_aprovada"],
        "Correcao do hibrido reprovada.",
    )

    exigir(
        resumo["n_modelos"] == 7,
        "Comparacao de modelos incompleta.",
    )

    exigir(
        resumo["n_cenarios_operacionais"] == 84,
        "Cenarios operacionais incompletos.",
    )

    exigir(

        resumo["modelo_selecionado"]["modelo"]
        == MODELO_PRINCIPAL,

        "Modelo principal divergente.",

    )

    return resumo


# ============================================================
# 08 — LEITURA DAS BASES LONGITUDINAIS
# ============================================================

def carregar_gold(gold):

    colunas_features = [

        *KEYS,

        "idade_coorte",

        "QT_INGRESSANTE",
        "QT_PERMANENCIA",
        "QT_DESISTENCIA",
        "QT_CONCLUINTE",

        "TADA",
        "TAP",
        "TDA",
        "TCA",

        "CO_REGIAO",
        "TP_MODALIDADE_ENSINO",
        "TP_CATEGORIA_ADMINISTRATIVA",
        "CO_CINE_AREA_GERAL",

    ]

    colunas_alvos = [

        *KEYS,

        "ANO_ALVO",

        TARGET_TADA,

        TARGET_D,

    ]

    estados = (

        pl.scan_parquet(

            gold
            / "features_longitudinais.parquet"

        )

        .select(colunas_features)

        .with_columns([

            pl.col(c).cast(pl.Int64)

            for c in [

                "QT_INGRESSANTE",
                "QT_PERMANENCIA",
                "QT_DESISTENCIA",
                "QT_CONCLUINTE",

            ]

        ])

    )

    alvos = (

        pl.scan_parquet(

            gold
            / "alvos_longitudinais.parquet"

        )

        .select(colunas_alvos)

        .with_columns(

            pl.col(TARGET_D).cast(pl.Int64)

        )

    )

    pares = estados.join(

        alvos,

        on=KEYS,

        how="inner",

        validate="1:1",

    )

    auditoria = pares.select([

        pl.len().alias("n"),

        (

            pl.col("ANO_ALVO")
            != pl.col("ANO_ORIGEM") + 1

        ).sum().alias("horizontes_invalidos"),

        (

            pl.col(TARGET_D)
            > pl.col("QT_PERMANENCIA")

        ).sum().alias("desistentes_acima_exposicao"),

        (

            pl.col("QT_INGRESSANTE") <= 0

        ).sum().alias("denominadores_invalidos"),

    ]).collect()

    imprimir(auditoria)

    a = auditoria.row(
        0,
        named=True,
    )

    exigir(
        a["n"] == 2_407_858,
        "Quantidade de pares divergente do contrato.",
    )

    for c in [

        "horizontes_invalidos",

        "desistentes_acima_exposicao",

        "denominadores_invalidos",

    ]:

        exigir(
            a[c] == 0,
            f"Auditoria reprovada: {c}",
        )

    n_estados = estados.select(
        pl.len()
    ).collect().item()

    exigir(
        n_estados == 2_731_155,
        "Quantidade de estados divergente.",
    )

    logger.info(
        "Estados: %s",
        fmt_num(n_estados),
    )

    logger.info(
        "Pares: %s",
        fmt_num(a["n"]),
    )

    return estados, pares


def carregar_retrospectivo(
    consolidado,
    resumo,
):

    base = (

        pl.read_parquet(

            consolidado

            / "18_base_retrospectiva_2024.parquet"

        )

        .sort(KEYS)

    )

    exigir(

        base.height == resumo["n_avaliacao"],

        "Base retrospectiva incompleta.",

    )

    exigir(

        base.select(
            pl.struct(KEYS).n_unique()
        ).item() == base.height,

        "Chaves duplicadas no retrospectivo.",

    )

    exigir(

        base["ANO_ALVO"].unique().to_list()
        == [ANO_RETROSPECTIVO],

        "Ano retrospectivo divergente.",

    )

    return base


# ============================================================
# 09 — AGREGACAO EDUCACIONAL
# ============================================================

def agregar_desistencia(
    pares,
    dimensoes,
):

    if isinstance(dimensoes, str):

        dimensoes = [dimensoes]

    tabela = (

        pares

        .group_by(dimensoes)

        .agg([

            pl.len()
            .alias("n_trajetorias"),

            pl.col("QT_INGRESSANTE")
            .sum()
            .alias("ingressantes"),

            pl.col("QT_PERMANENCIA")
            .sum()
            .alias("permanentes"),

            pl.col(TARGET_D)
            .sum()
            .alias("desistentes"),

            pl.col(TARGET_TADA)
            .mean()
            .alias("tada_media"),

            (

                pl.col("QT_PERMANENCIA") > 0

            ).sum()
            .alias("n_expostos"),

        ])

        .with_columns([

            (

                100
                * pl.col("desistentes")
                / pl.col("ingressantes")

            ).alias("tada_agregada"),

            pl.when(
                pl.col("permanentes") > 0
            )
            .then(

                100
                * pl.col("desistentes")
                / pl.col("permanentes")

            )
            .otherwise(None)
            .alias("risco_agregado"),

            (

                100
                * pl.col("permanentes")
                / pl.col("ingressantes")

            ).alias("exposicao_agregada"),

            (

                100

                * (
                    1
                    - pl.col("n_expostos")
                    / pl.col("n_trajetorias")
                )

            ).alias("pct_zero_estrutural"),

        ])

        .sort(dimensoes)

        .collect()

        .to_pandas()

    )

    return tabela


# ============================================================
# BLOCO A — FENOMENO EDUCACIONAL
# ============================================================

# ============================================================
# FIGURA 01 — EVOLUCAO TEMPORAL
# ============================================================

def figura_01(pares):

    df = agregar_desistencia(
        pares,
        "ANO_ALVO",
    )

    salvar_tabela(
        df,
        "01_evolucao_anual.csv",
    )

    x = df["ANO_ALVO"].to_numpy()

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(11.4, 4.1),

        layout="constrained",

    )

    ax = axes[0]

    ax.bar(

        x,

        df["desistentes"],

        color=TEAL,

        width=0.72,

    )

    ax.set_title(
        "A. Desistentes observados",
        loc="left",
    )

    ax.set_ylabel("Estudantes")

    eixo_contagem(ax)

    ax = axes[1]

    ax.plot(

        x,
        df["tada_media"],

        color=NAVY,
        marker="o",
        markersize=4,

        label="TADA média",

    )

    ax.plot(

        x,
        df["tada_agregada"],

        color=TEAL,
        marker="s",
        markersize=4,

        label="TADA agregada",

    )

    ax.plot(

        x,
        df["risco_agregado"],

        color=AMBER,
        marker="D",
        markersize=4,

        label="Risco condicional",

    )

    ax.set_title(
        "B. Intensidade da desistência",
        loc="left",
    )

    eixo_pct(ax)

    ax.legend()

    for ax in axes:

        preparar_eixo(ax)

        ticks = sorted(
            set(x[::2]) | {x[-1]}
        )

        ax.set_xticks(ticks)

        ax.set_xlabel("Ano-alvo")

        ax.set_ylim(bottom=0)

    salvar_figura(

        fig,

        "fig_01_evolucao_desistencia",

        "Evolução anual da desistência no universo estudado",

        (

            "A composição das coortes varia entre os anos. "
            "Não corresponde necessariamente à totalidade "
            "dos estudantes do ensino superior brasileiro."

        ),

    )


# ============================================================
# FIGURA 02 — DESISTENCIA E EXPOSICAO POR IDADE
# ============================================================

def figura_02(pares):

    df = agregar_desistencia(

        pares,

        "idade_coorte",

    )

    df["idade_alvo"] = (
        df["idade_coorte"] + 1
    )

    salvar_tabela(

        df,

        "02_dinamica_idade.csv",

    )

    x = df["idade_alvo"].to_numpy()

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(11.4, 4.3),

        layout="constrained",

    )

    ax = axes[0]

    for coluna, cor, nome in [

        ("tada_media", NAVY, "TADA média"),

        ("tada_agregada", TEAL, "TADA agregada"),

        ("risco_agregado", AMBER, "Risco condicional"),

    ]:

        ax.plot(

            x,

            df[coluna],

            marker="o",

            color=cor,

            label=nome,

        )

    ax.set_title(
        "A. Intensidade da desistência",
        loc="left",
    )

    eixo_pct(ax)

    ax.set_ylim(bottom=0)

    ax.legend()

    ax = axes[1]

    ax.plot(

        x,

        df["exposicao_agregada"],

        color=TEAL,

        marker="o",

        label="Exposição agregada",

    )

    ax.plot(

        x,

        df["pct_zero_estrutural"],

        color=AMBER,

        marker="s",

        linestyle="--",

        label="Trajetórias sem permanentes",

    )

    ax.set_title(
        "B. População exposta",
        loc="left",
    )

    ax.set_ylim(0, 105)

    eixo_pct(ax)

    ax.legend()

    for ax in axes:

        preparar_eixo(ax)

        ax.set_xticks(x)

        ax.set_xlabel(
            "Idade da coorte no ano-alvo"
        )

    salvar_figura(

        fig,

        "fig_02_dinamica_idade_coorte",

        "Desistência e exposição ao longo da trajetória universitária",

        (

            "Idade zero corresponde ao ano de ingresso. "
            "Os pares preditivos avaliam o desfecho "
            "no ano seguinte ao de origem."

        ),

    )


# ============================================================
# FIGURA 03 — PERMANENCIA, DESISTENCIA E CONCLUSAO
# ============================================================

def figura_03(estados):

    # Todas as contagens sao convertidas para
    # Int64 antes das somas, evitando overflow
    # de agregacoes em tipos inteiros menores.

    diagnostico = estados.with_columns([

        (

            pl.col("QT_PERMANENCIA")

            + pl.col("QT_DESISTENCIA")

            + pl.col("QT_CONCLUINTE")

            - pl.col("QT_INGRESSANTE")

        ).alias("residuo_contagens"),

        (

            pl.col("TAP").cast(pl.Float64)

            + pl.col("TDA").cast(pl.Float64)

            + pl.col("TCA").cast(pl.Float64)

            - 100

        ).alias("residuo_taxas"),

    ])

    taxas_invalidas = pl.any_horizontal([

        pl.col(c).is_null()

        | ~pl.col(c).is_finite()

        | (pl.col(c) < 0)

        | (pl.col(c) > 100)

        for c in ["TAP", "TDA", "TCA"]

    ])

    diagnostico = diagnostico.with_columns(

        (

            ~taxas_invalidas

            & (
                pl.col("residuo_taxas").abs()
                <= TOL_TAXAS
            )

            & pl.col("QT_INGRESSANTE").is_not_null()

            & (pl.col("QT_INGRESSANTE") > 0)

        )

        .fill_null(False)

        .alias("taxas_validas")

    )

    auditoria = diagnostico.select([

        pl.len().alias("n_registros"),

        (

            pl.col("residuo_contagens") != 0

        ).sum().alias("n_contagens_divergentes"),

        pl.col("residuo_contagens")
        .abs()
        .max()
        .alias("maior_residuo_contagens"),

        pl.col("residuo_contagens")
        .sum()
        .alias("saldo_residuos_contagens"),

        pl.col("residuo_taxas")
        .abs()
        .max()
        .alias("maior_residuo_taxas"),

        (

            ~pl.col("taxas_validas")

        ).sum().alias("n_taxas_invalidas"),

    ]).collect()

    logger.info("=" * 70)

    logger.info(
        "AUDITORIA DOS ESTADOS ACUMULADOS"
    )

    imprimir(auditoria)

    a = auditoria.row(
        0,
        named=True,
    )

    if a["n_contagens_divergentes"] > 0:

        avisar(

            "As contagens acumuladas nao reproduzem "
            "integralmente o numero original de ingressantes. "
            "A figura utiliza as taxas publicadas, "
            "sem normalizar as contagens."

        )

        divergencias = (

            diagnostico

            .filter(
                pl.col("residuo_contagens") != 0
            )

            .with_columns(

                pl.col("residuo_contagens")
                .abs()
                .alias("residuo_absoluto")

            )

            .sort(
                "residuo_absoluto",
                descending=True,
            )

            .select([

                *KEYS,

                "idade_coorte",

                "QT_INGRESSANTE",

                "QT_PERMANENCIA",

                "QT_DESISTENCIA",

                "QT_CONCLUINTE",

                "TAP",

                "TDA",

                "TCA",

                "residuo_contagens",

                "residuo_taxas",

            ])

            .head(10)

            .collect()

        )

        imprimir(divergencias)

    if a["n_taxas_invalidas"] > 0:

        avisar(

            f"{a['n_taxas_invalidas']} registros "
            "com taxas acumuladas invalidas. "
            "Exclusao restrita a figura 03."

        )

    # Agregacao ponderada das taxas publicadas.
    # Nao se divide cada contagem pela soma
    # dos tres estados para forcar 100%.

    df = (

        diagnostico

        .filter(
            pl.col("taxas_validas")
        )

        .group_by("idade_coorte")

        .agg([

            pl.len()
            .alias("n_trajetorias"),

            pl.col("QT_INGRESSANTE")
            .sum()
            .alias("ingressantes"),

            pl.col("QT_PERMANENCIA")
            .sum()
            .alias("permanentes"),

            pl.col("QT_DESISTENCIA")
            .sum()
            .alias("desistentes"),

            pl.col("QT_CONCLUINTE")
            .sum()
            .alias("concluintes"),

            (

                pl.col("TAP").cast(pl.Float64)

                * pl.col("QT_INGRESSANTE")

            ).sum().alias("tap_ponderada"),

            (

                pl.col("TDA").cast(pl.Float64)

                * pl.col("QT_INGRESSANTE")

            ).sum().alias("tda_ponderada"),

            (

                pl.col("TCA").cast(pl.Float64)

                * pl.col("QT_INGRESSANTE")

            ).sum().alias("tca_ponderada"),

        ])

        .sort("idade_coorte")

        .collect()

        .to_pandas()

    )

    exigir(
        len(df) > 0,
        "Nao existem estados validos para figura 03.",
    )

    for nome, taxa in [

        ("permanentes", "tap"),

        ("desistentes", "tda"),

        ("concluintes", "tca"),

    ]:

        df[f"{nome}_pct"] = (

            df[f"{taxa}_ponderada"]
            / df["ingressantes"]

        )

        df[f"{nome}_pct_contagens"] = (

            100

            * df[nome]

            / df["ingressantes"]

        )

    df["soma_taxas_publicadas"] = (

        df["permanentes_pct"]

        + df["desistentes_pct"]

        + df["concluintes_pct"]

    )

    df["soma_taxas_contagens"] = (

        df["permanentes_pct_contagens"]

        + df["desistentes_pct_contagens"]

        + df["concluintes_pct_contagens"]

    )

    # Quantidade de registros validos e invalidos
    # por idade, permitindo avaliar eventual exclusao.

    cobertura = (

        diagnostico

        .group_by("idade_coorte")

        .agg([

            pl.len()
            .alias("n_original"),

            pl.col("taxas_validas")
            .sum()
            .alias("n_validos"),

        ])

        .collect()

        .to_pandas()

    )

    df = df.merge(

        cobertura,

        on="idade_coorte",

        how="outer",

        validate="one_to_one",

    ).sort_values("idade_coorte")

    df["n_excluidos"] = (

        df["n_original"]

        - df["n_validos"]

    )

    exigir(

        df["soma_taxas_publicadas"].notna().all(),

        "Alguma idade ficou sem taxas acumuladas validas.",

    )

    exigir(

        np.allclose(

            df["soma_taxas_publicadas"],

            100,

            atol=TOL_TAXAS,

            rtol=0,

        ),

        "Taxas publicadas ponderadas inconsistentes.",

    )

    imprimir(

        df[[

            "idade_coorte",

            "n_excluidos",

            "soma_taxas_publicadas",

            "soma_taxas_contagens",

        ]]

    )

    salvar_tabela(

        df,

        "03_estados_acumulados.csv",

    )

    fig, ax = plt.subplots(

        figsize=(9.3, 4.5),

        layout="constrained",

    )

    x = df["idade_coorte"].to_numpy()

    ax.stackplot(

        x,

        df["permanentes_pct"].to_numpy(),

        df["concluintes_pct"].to_numpy(),

        df["desistentes_pct"].to_numpy(),

        colors=[TEAL, BLUE, AMBER],

        labels=[

            "Permanência",

            "Conclusão",

            "Desistência",

        ],

        alpha=0.95,

    )

    ax.set_xticks(x)

    ax.set_xlim(x.min(), x.max())

    ax.set_ylim(0, 100.05)

    ax.set_xlabel("Idade da coorte")

    ax.set_ylabel(
        "Participação nos ingressantes"
    )

    eixo_pct(ax)

    preparar_eixo(ax)

    ax.legend(

        loc="upper center",

        bbox_to_anchor=(0.5, 1.13),

        ncol=3,

    )

    salvar_figura(

        fig,

        "fig_03_destinos_acumulados",

        "Permanência, desistência e conclusão das coortes",

        (

            "Taxas acumuladas publicadas pelo INEP, "
            "ponderadas pelos ingressantes originais. "
            f"Registros excluídos por invalidade: "
            f"{a['n_taxas_invalidas']}. "
            "A composição das coortes varia com a idade."

        ),

    )


# ============================================================
# FIGURA 04 — PERFIL DA DESISTENCIA
# ============================================================

def figura_04(pares):

    recorte = pares.filter(

        pl.col("ANO_ALVO")
        == ANO_RETROSPECTIVO

    )

    dimensoes = [

        (
            "CO_REGIAO",
            REGIOES,
            "A. Grande região",
        ),

        (
            "TP_MODALIDADE_ENSINO",
            MODALIDADES,
            "B. Modalidade",
        ),

        (
            "TP_CATEGORIA_ADMINISTRATIVA",
            CATEGORIAS,
            "C. Categoria administrativa",
        ),

        (
            "CO_CINE_AREA_GERAL",
            AREAS_CINE,
            "D. Área de formação",
        ),

    ]

    fig, axes = plt.subplots(

        2,
        2,

        figsize=(14, 9),

        layout="constrained",

    )

    tabelas = []

    for ax, (coluna, mapa, titulo) in zip(

        axes.flat,

        dimensoes,

    ):

        df = agregar_desistencia(

            recorte,

            coluna,

        )

        df["dimensao"] = coluna

        df["codigo"] = df[coluna].astype(str)

        df["grupo"] = rotular_serie(

            df[coluna],

            mapa,

        )

        df["grupo_pequeno"] = (

            df["n_expostos"] < MIN_GRUPO

        )

        tabelas.append(

            df.drop(columns=[coluna])

        )

        df = df.sort_values(

            "tada_agregada",

            ascending=True,

        )

        y = np.arange(len(df))

        barras = ax.barh(

            y,

            df["tada_agregada"],

            height=0.62,

            color=[

                GRAY if pequeno else TEAL

                for pequeno in df["grupo_pequeno"]

            ],

        )

        ax.set_yticks(

            y,

            df["grupo"],

        )

        ax.set_title(
            titulo,
            loc="left",
        )

        ax.bar_label(

            barras,

            labels=[

                fmt_pct(v)

                for v in df["tada_agregada"]

            ],

            fontsize=8,

            padding=4,

        )

        ax.margins(x=0.23)

        eixo_pct(
            ax,
            "x",
            1,
        )

        preparar_eixo(
            ax,
            "x",
        )

        ax.set_xlabel(
            "TADA agregada"
        )

    salvar_tabela(

        pd.concat(
            tabelas,
            ignore_index=True,
        ),

        "04_perfil_desistencia.csv",

    )

    salvar_figura(

        fig,

        "fig_04_perfil_desistencia",

        "Perfil da desistência segundo características educacionais",

        (

            "Desfechos observados em 2024. "
            "Taxas reconstruídas pelas contagens. "
            "Cinza indica menos de 30 trajetórias expostas. "
            "Comparações sem ajuste pela composição dos grupos."

        ),

    )


# ============================================================
# BLOCO B — DESEMPENHO PREDITIVO
# ============================================================

# ============================================================
# FIGURA 05 — COMPARACAO DOS SETE MODELOS
# ============================================================

def figura_05(ranking, retro):

    df = ranking.merge(

        retro[[
            "modelo",
            "mae",
            "rmse",
            "r2",
        ]],

        on="modelo",

        validate="one_to_one",

    )

    df = df.sort_values(

        "mae_medio",

        ascending=False,

    )

    salvar_tabela(

        df[[

            "modelo",

            "mae_medio",
            "rmse_medio",
            "r2_medio",

            "mae",
            "rmse",
            "r2",

        ]],

        "05_comparacao_modelos.csv",

    )

    fig, axes = plt.subplots(

        2,
        3,

        figsize=(13, 7.3),

        sharey=True,

        layout="constrained",

    )

    y = np.arange(len(df))

    for i, periodo in enumerate([

        "Validação média 2020–2023",

        "Retrospectivo 2024",

    ]):

        for j, metrica in enumerate([

            "mae",
            "rmse",
            "r2",

        ]):

            ax = axes[i, j]

            coluna = (

                metrica + "_medio"

                if i == 0

                else metrica

            )

            barras = ax.barh(

                y,

                df[coluna],

                color=[

                    CORES_MODELOS[m]

                    for m in df["modelo"]

                ],

                height=0.64,

            )

            ax.set_yticks(

                y,

                df["modelo"].map(NOMES_MODELOS),

            )

            nome = (

                "R²"

                if metrica == "r2"

                else metrica.upper()

            )

            ax.set_title(

                f"{nome} — {periodo}",

                loc="left",

                fontsize=9,

            )

            ax.bar_label(

                barras,

                labels=[

                    fmt_num(v, 3)

                    for v in df[coluna]

                ],

                fontsize=8,

                padding=3,

            )

            ax.margins(x=0.24)

            eixo_decimal(

                ax,

                "x",

                2 if metrica == "r2" else 1,

            )

            preparar_eixo(
                ax,
                "x",
            )

    salvar_figura(

        fig,

        "fig_05_comparacao_modelos",

        "Desempenho dos sete modelos finalistas",

        (

            "MAE e RMSE em pontos percentuais. "
            "O CatBoost foi selecionado pelo menor "
            "MAE médio das validações temporais, "
            "e não pelo desempenho retrospectivo."

        ),

    )


# ============================================================
# FIGURA 06 — ESTABILIDADE TEMPORAL
# ============================================================

def figura_06(temporal):

    fig, axes = plt.subplots(

        1,
        3,

        figsize=(13, 4.5),

        layout="constrained",

    )

    for ax, metrica, titulo in zip(

        axes,

        ["mae", "rmse", "r2"],

        ["A. MAE", "B. RMSE", "C. R²"],

    ):

        for modelo in MODELOS:

            df = temporal[

                temporal["modelo"] == modelo

            ].sort_values("ano_alvo")

            destaque = modelo in {

                "catboost",

                "baseline",

            }

            ax.plot(

                df["ano_alvo"],

                df[metrica],

                color=CORES_MODELOS[modelo],

                marker="o",

                markersize=4,

                linewidth=2.5 if destaque else 1.2,

                alpha=1 if destaque else 0.7,

                linestyle=(

                    "--"

                    if modelo == "baseline"

                    else "-"

                ),

                label=NOMES_MODELOS[modelo],

            )

        ax.axvspan(

            2023.5,

            2024.25,

            color=GRAY,

            alpha=0.12,

        )

        ax.axvline(

            2023.5,

            color=SLATE,

            linestyle=":",

            linewidth=1,

        )

        ax.set_title(
            titulo,
            loc="left",
        )

        ax.set_xticks([

            2020,
            2021,
            2022,
            2023,
            2024,

        ])

        ax.set_xlabel("Ano-alvo")

        eixo_decimal(

            ax,

            casas=2 if metrica == "r2" else 1,

        )

        preparar_eixo(ax)

    # Legenda comum, sem duplicacao por painel.

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(

        handles,

        labels,

        loc="outside lower center",

        ncol=4,

        fontsize=8,

    )

    salvar_figura(

        fig,

        "fig_06_estabilidade_temporal",

        "Estabilidade temporal do desempenho preditivo",

        (

            "Área sombreada: retrospectivo de 2024. "
            "A evolução dos erros também reflete mudanças "
            "na composição etária e na exposição das coortes."

        ),

    )


# ============================================================
# FIGURA 07 — QUANTIDADE OBSERVADA E PREVISTA
# ============================================================

def figura_07(retro):

    df = retro.sort_values(

        "desistentes_previstos",

        ascending=True,

    )

    observado = df[

        "desistentes_observados"

    ].iloc[0]

    exigir(

        np.allclose(

            df["desistentes_observados"],

            observado,

        ),

        "Contagens observadas divergentes entre modelos.",

    )

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(12, 4.8),

        sharey=True,

        gridspec_kw={

            "width_ratios": [1.3, 1],

        },

        layout="constrained",

    )

    y = np.arange(len(df))

    cores = [

        CORES_MODELOS[m]

        for m in df["modelo"]

    ]

    ax = axes[0]

    barras = ax.barh(

        y,

        df["desistentes_previstos"],

        color=cores,

        height=0.64,

    )

    ax.axvline(

        observado,

        color=NAVY,

        linestyle="--",

        linewidth=1.7,

        label=f"Observado: {fmt_num(observado)}",

    )

    ax.bar_label(

        barras,

        labels=[

            fmt_num(v)

            for v in df["desistentes_previstos"]

        ],

        fontsize=8,

        padding=4,

    )

    ax.set_yticks(

        y,

        df["modelo"].map(NOMES_MODELOS),

    )

    ax.set_title(

        "A. Quantidade prevista",

        loc="left",

    )

    ax.set_xlim(

        0,

        max(

            observado,

            df["desistentes_previstos"].max(),

        ) * 1.27,

    )

    eixo_contagem(
        ax,
        "x",
    )

    preparar_eixo(
        ax,
        "x",
    )

    ax.legend(
        loc="lower right",
        fontsize=8,
    )

    ax = axes[1]

    barras = ax.barh(

        y,

        df["vies_pct_desistentes"],

        color=[

            AMBER if v < 0 else BLUE

            for v in df["vies_pct_desistentes"]

        ],

        height=0.64,

    )

    ax.axvline(
        0,
        color=NAVY,
        linewidth=1,
    )

    ax.bar_label(

        barras,

        labels=[

            fmt_pct(v)

            for v in df["vies_pct_desistentes"]

        ],

        padding=4,

        fontsize=8,

    )

    ax.margins(x=0.28)

    ax.set_title(

        "B. Viés agregado",

        loc="left",

    )

    eixo_pct(
        ax,
        "x",
    )

    preparar_eixo(
        ax,
        "x",
    )

    salvar_figura(

        fig,

        "fig_07_desistentes_previstos",

        "Quantidade observada e prevista de desistentes",

        (

            "Retrospectivo de 2024. "
            "Valores negativos indicam subestimação "
            "da quantidade agregada."

        ),

    )


# ============================================================
# BLOCO C — APLICABILIDADE E LIMITACOES
# ============================================================

# ============================================================
# FIGURA 08 — HETEROGENEIDADE DOS ERROS
# ============================================================

def figura_08(equidade):

    dimensoes = [

        (
            "CO_REGIAO",
            REGIOES,
            "A. Grande região",
        ),

        (
            "TP_MODALIDADE_ENSINO",
            MODALIDADES,
            "B. Modalidade de ensino",
        ),

        (
            "idade_coorte",
            None,
            "C. Idade da coorte no ano-alvo",
        ),

        (
            "porte_coorte",
            None,
            "D. Número original de ingressantes",
        ),

    ]

    fig, axes = plt.subplots(

        2,
        2,

        figsize=(12.5, 7.3),

        layout="constrained",

    )

    for ax, (dimensao, mapa, titulo) in zip(

        axes.flat,

        dimensoes,

    ):

        df = equidade[

            (

                equidade["dimensao"] == dimensao

            )

            & equidade["modelo"].isin([

                "baseline",

                "catboost",

            ])

            & (

                equidade["n_expostos"] >= MIN_GRUPO

            )

        ].copy()

        if mapa is not None:

            df["rotulo"] = rotular_serie(

                df["grupo"],

                mapa,

            )

        elif dimensao == "idade_coorte":

            df["rotulo"] = (

                pd.to_numeric(

                    df["grupo"],

                    errors="coerce",

                ) + 1

            )

        else:

            df["rotulo"] = df["grupo"].astype(str)

        exigir(

            not df.duplicated([

                "rotulo",

                "modelo",

            ]).any(),

            f"Rotulos duplicados em {dimensao}.",

        )

        piv = df.pivot(

            index="rotulo",

            columns="modelo",

            values="mae_expostos",

        )

        exigir(

            {"baseline", "catboost"}.issubset(

                piv.columns

            ),

            f"Comparacao incompleta em {dimensao}.",

        )

        if dimensao == "idade_coorte":

            piv = piv.sort_index()

        elif dimensao == "porte_coorte":

            ordem = [

                g for g in ORDEM_PORTES

                if g in piv.index

            ]

            piv = piv.reindex(ordem)

        else:

            piv = piv.sort_values("catboost")

        y = np.arange(len(piv))

        ax.barh(

            y + 0.17,

            piv["baseline"],

            height=0.30,

            color=AMBER,

            label="Baseline",

        )

        ax.barh(

            y - 0.17,

            piv["catboost"],

            height=0.30,

            color=TEAL,

            label="CatBoost",

        )

        rotulos = [

            fmt_num(v)

            if dimensao == "idade_coorte"

            else str(v)

            for v in piv.index

        ]

        ax.set_yticks(y, rotulos)

        ax.set_title(
            titulo,
            loc="left",
        )

        ax.set_xlabel(
            "MAE entre expostos (p.p.)"
        )

        eixo_decimal(
            ax,
            "x",
        )

        preparar_eixo(
            ax,
            "x",
        )

    handles, labels = (

        axes[0, 0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="outside lower center",

        ncol=2,

    )

    salvar_figura(

        fig,

        "fig_08_heterogeneidade_erros",

        "Heterogeneidade dos erros de previsão",

        (

            "Trajetórias expostas em 2024. "
            "Grupos com menos de 30 trajetórias expostas "
            "não são representados. "
            "Diferenças descritivas, sem interpretação causal."

        ),

    )


# ============================================================
# FIGURA 09 — CURVAS DE ABRANGENCIA
# ============================================================

def figura_09(base, operacao):

    modelos = [

        "baseline",

        "catboost",

        "arvore",

    ]

    df = (

        base

        .filter(

            pl.col("QT_PERMANENCIA") > 0

        )

        .sort(KEYS)

        .select([

            TARGET_D,

            *[

                f"desistentes_{m}"

                for m in modelos

            ],

        ])

        .to_pandas()

    )

    observado = df[TARGET_D].to_numpy(
        dtype=np.float64
    )

    n = len(df)

    total = observado.sum()

    exigir(
        total > 0,
        "Nenhum desistente no retrospectivo.",
    )

    # Curva completa com capacidades de 1 a 100%.

    pct_capacidades = np.arange(
        1,
        101,
    )

    capacidades = pct_capacidades / 100

    k = np.ceil(

        capacidades * n

    ).astype(int)

    k = np.minimum(
        k,
        n,
    )

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(11.8, 4.6),

        layout="constrained",

    )

    registros = []

    for modelo in modelos:

        score = df[

            f"desistentes_{modelo}"

        ].to_numpy()

        exigir(

            np.isfinite(score).all(),

            f"Score invalido: {modelo}",

        )

        ordem = np.argsort(

            -score,

            kind="stable",

        )

        acumulado = np.cumsum(

            observado[ordem]

        )

        abrangencia = (

            100

            * acumulado[k - 1]

            / total

        )

        # Auditoria das capacidades ja calculadas
        # pelo script 30.

        for capacidade in CAPACIDADES:

            ref = operacao[

                (

                    operacao["modelo"] == modelo

                )

                & (

                    operacao["criterio"] == "contagem"

                )

                & np.isclose(

                    operacao["fracao_capacidade"],

                    capacidade,

                )

            ]

            exigir(

                len(ref) == 1,

                "Referencia operacional nao encontrada.",

            )

            idx = int(
                round(capacidade * 100)
            ) - 1

            exigir(

                int(ref.iloc[0]["k_trajetorias"])
                == k[idx],

                "Capacidade divergente do script 30.",

            )

            exigir(

                np.isclose(

                    abrangencia[idx],

                    ref.iloc[0][
                        "pct_desistentes_observados"
                    ],

                    atol=1e-6,

                    rtol=0,

                ),

                f"Abrangencia divergente: {modelo}",

            )

        for ax in axes:

            ax.plot(

                np.r_[0, pct_capacidades],

                np.r_[0, abrangencia],

                color=CORES_MODELOS[modelo],

                linewidth=(

                    2.6

                    if modelo == "catboost"

                    else 1.8

                ),

                label=NOMES_MODELOS[modelo],

            )

        registros.extend([

            {

                "modelo": modelo,

                "capacidade_pct": int(c),

                "k": int(kk),

                "abrangencia_pct": float(a),

            }

            for c, kk, a in zip(

                pct_capacidades,

                k,

                abrangencia,

            )

        ])

    # Limite teorico retrospectivo.
    # Nao constitui regra operacional.

    ordem_ideal = np.argsort(

        -observado,

        kind="stable",

    )

    ideal = (

        100

        * np.cumsum(

            observado[ordem_ideal]

        )[k - 1]

        / total

    )

    for ax in axes:

        ax.plot(

            np.r_[0, pct_capacidades],

            np.r_[0, ideal],

            color=NAVY,

            linestyle=":",

            linewidth=1.5,

            label="Limite retrospectivo ideal",

        )

        ax.plot(

            [0, 100],

            [0, 100],

            color=GRAY,

            linestyle="--",

            linewidth=1.2,

            label="Referência aleatória esperada",

        )

        ax.set_xlabel(

            "Trajetórias expostas priorizadas"

        )

        ax.set_ylabel(

            "Desistentes observados abrangidos"

        )

        eixo_pct(ax)

        eixo_pct(
            ax,
            "x",
        )

        preparar_eixo(ax)

        ax.set_ylim(0, 102)

    axes[0].set_xlim(0, 100)

    axes[0].set_title(

        "A. Curva completa",

        loc="left",

    )

    axes[1].set_xlim(0, 20)

    axes[1].set_xticks([

        0,
        5,
        10,
        15,
        20,

    ])

    axes[1].set_title(

        "B. Capacidades de até 20%",

        loc="left",

    )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="outside lower center",

        ncol=3,

        fontsize=8,

    )

    salvar_tabela(

        pd.DataFrame(registros),

        "09_curvas_abrangencia.csv",

    )

    salvar_figura(

        fig,

        "fig_09_curvas_abrangencia",

        "Abrangência potencial do acompanhamento acadêmico",

        (

            "Priorização pela quantidade esperada de desistentes. "
            "Retrospectivo de 2024. "
            "Abrangência não equivale a desistências evitadas."

        ),

    )


# ============================================================
# FIGURA 10 — CRITERIOS E GANHO OPERACIONAL
# ============================================================

def figura_10(operacao):

    df = operacao[

        operacao["modelo"] == MODELO_PRINCIPAL

    ].copy()

    exigir(

        len(df) == 12,

        "Cenarios do CatBoost incompletos.",

    )

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(12.5, 4.8),

        layout="constrained",

    )

    x = np.arange(len(CAPACIDADES))

    largura = 0.24

    for i, criterio in enumerate(CRITERIOS):

        g = (

            df[

                df["criterio"] == criterio

            ]

            .set_index("fracao_capacidade")

            .reindex(CAPACIDADES)

        )

        exigir(

            g["pct_desistentes_observados"].notna().all(),

            f"Criterio incompleto: {criterio}",

        )

        posicao = (

            x

            + (i - 1) * largura

        )

        cor = CORES_CRITERIOS[criterio]

        nome = NOMES_CRITERIOS[criterio]

        # Painel A: abrangencia absoluta.

        barras = axes[0].bar(

            posicao,

            g["pct_desistentes_observados"],

            width=largura * 0.93,

            color=cor,

            label=nome,

        )

        axes[0].bar_label(

            barras,

            labels=[

                fmt_pct(v, 0)

                for v in g["pct_desistentes_observados"]

            ],

            fontsize=7,

            padding=3,

        )

        # Painel B: ganho em comparacao justa,
        # mesmo criterio e mesma capacidade.

        barras = axes[1].bar(

            posicao,

            g["ganho_desistentes_abrangidos"],

            width=largura * 0.93,

            color=cor,

            label=nome,

        )

        axes[1].bar_label(

            barras,

            labels=[

                fmt_num(v)

                for v in g["ganho_desistentes_abrangidos"]

            ],

            fontsize=7,

            padding=3,

        )

    axes[0].set_title(

        "A. Abrangência do CatBoost",

        loc="left",

    )

    axes[0].set_ylabel(

        "Desistentes observados abrangidos"

    )

    eixo_pct(axes[0])

    axes[0].set_ylim(0, 110)

    axes[1].set_title(

        "B. Ganho frente ao baseline",

        loc="left",

    )

    axes[1].set_ylabel(

        "Diferença de desistentes abrangidos"

    )

    axes[1].axhline(

        0,

        color=NAVY,

        linewidth=1,

    )

    eixo_contagem(axes[1])

    axes[1].margins(y=0.22)

    for ax in axes:

        ax.set_xticks(

            x,

            [

                fmt_pct(c * 100, 0)

                for c in CAPACIDADES

            ],

        )

        ax.set_xlabel(

            "Capacidade de monitoramento"

        )

        preparar_eixo(ax)

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="outside lower center",

        ncol=3,

        fontsize=8,

    )

    salvar_tabela(

        df,

        "10_criterios_ganho_operacional.csv",

    )

    salvar_figura(

        fig,

        "fig_10_criterios_priorizacao",

        "Efeito do critério de priorização sobre a utilidade operacional",

        (

            "Retrospectivo de 2024. "
            "O ganho frente ao baseline compara regras "
            "com o mesmo critério e a mesma capacidade. "
            "A capacidade representa trajetórias, "
            "não o custo efetivo de acompanhamento."

        ),

    )


# ============================================================
# 10 — CATALOGO EDITORIAL
# ============================================================

def gerar_catalogo():

    linhas = [

        "# Catálogo de figuras — Entrega final",

        "",

        "Todas as figuras estão disponíveis em PDF e PNG.",

        "",

    ]

    for i, figura in enumerate(

        FIGURAS,

        start=1,

    ):

        if i == 1:

            linhas.append(

                "## A. Fenômeno educacional"

            )

        elif i == 5:

            linhas.append(

                "## B. Desempenho preditivo"

            )

        elif i == 8:

            linhas.append(

                "## C. Aplicabilidade e limitações"

            )

        linhas.extend([

            "",

            f"### {i:02d}. {figura['titulo']}",

            "",

            f"Arquivo: `{figura['id']}`",

            "",

            figura["nota"],

            "",

        ])

    linhas.extend([

        "## Seleção sugerida para os slides",

        "",

        "- Figura 02: dinâmica da desistência.",

        "- Figura 04: heterogeneidade educacional.",

        "- Figura 05: comparação dos modelos.",

        "- Figura 08: limitações e equidade.",

        "- Figura 10: utilidade operacional.",

        "",

        "As demais figuras são destinadas principalmente "

        "ao relatório e à discussão técnica.",

        "",

        "Fonte: elaboração própria com base nos Indicadores "

        "de Trajetória da Educação Superior/INEP.",

    ])

    (

        OUT_DIR

        / "31_catalogo_figuras.md"

    ).write_text(

        "\n".join(linhas),

        encoding="utf-8",

    )


# ============================================================
# 11 — MAIN
# ============================================================

def main():

    global OUT_DIR
    global FIG_DIR
    global TAB_DIR

    inicio = time.perf_counter()

    FIGURAS.clear()
    AVISOS.clear()

    gold = localizar_gold()

    reports = localizar_reports()

    consolidado = (

        reports

        / "consolidacao_final"

    )

    OUT_DIR = (

        reports

        / "entrega_final"

    ).resolve()

    FIG_DIR = OUT_DIR / "figuras"

    TAB_DIR = OUT_DIR / "tabelas_figuras"

    for pasta in [

        OUT_DIR,

        FIG_DIR / "pdf",

        FIG_DIR / "png",

        TAB_DIR,

    ]:

        pasta.mkdir(

            parents=True,

            exist_ok=True,

        )

    configurar_logging()

    configurar_estilo()

    try:

        logger.info("=" * 80)

        logger.info(
            "31 — FIGURAS DOS RESULTADOS FINAIS"
        )

        logger.info(
            "Versao: %s",
            VERSAO,
        )

        logger.info(
            "Gold: %s",
            gold,
        )

        logger.info(
            "Consolidado: %s",
            consolidado,
        )

        logger.info(
            "Saida: %s",
            OUT_DIR,
        )

        logger.info("=" * 80)

        salvar_json(

            {

                "status": "EM_PROCESSAMENTO",

                "versao": VERSAO,

            },

            OUT_DIR / "31_resumo_figuras.json",

        )

        # ----------------------------------------------------
        # Contratos
        # ----------------------------------------------------

        resumo = auditar_consolidado(

            consolidado

        )

        # ----------------------------------------------------
        # Bases
        # ----------------------------------------------------

        estados, pares = carregar_gold(

            gold

        )

        base = carregar_retrospectivo(

            consolidado,

            resumo,

        )

        ranking = ler_csv(

            consolidado,

            "03_ranking_validacoes.csv",

        )

        retro = ler_csv(

            consolidado,

            "02_comparacao_final_2024.csv",

        )

        temporal = ler_csv(

            consolidado,

            "04_estabilidade_temporal.csv",

        )

        equidade = ler_csv(

            consolidado,

            "06_equidade_grupos.csv",

        )

        operacao = ler_csv(

            consolidado,

            "13_cenarios_operacionais.csv",

        )

        # ----------------------------------------------------
        # Verificacoes
        # ----------------------------------------------------

        exigir(
            len(ranking) == 7,
            "Ranking temporal incompleto.",
        )

        exigir(
            len(retro) == 7,
            "Retrospectivo incompleto.",
        )

        exigir(
            len(temporal) == 35,
            "Serie temporal incompleta.",
        )

        exigir(
            len(operacao) == 84,
            "Cenarios operacionais incompletos.",
        )

        exigir(

            set(ranking["modelo"]) == set(MODELOS),

            "Modelos divergentes no ranking.",

        )

        exigir(

            set(retro["modelo"]) == set(MODELOS),

            "Modelos divergentes no retrospectivo.",

        )

        exigir(

            not temporal.duplicated([

                "modelo",

                "ano_alvo",

            ]).any(),

            "Duplicatas nas metricas temporais.",

        )

        exigir(

            not operacao.duplicated([

                "modelo",

                "criterio",

                "fracao_capacidade",

            ]).any(),

            "Duplicatas nos cenarios operacionais.",

        )

        # ----------------------------------------------------
        # Bloco A
        # ----------------------------------------------------

        logger.info("=" * 70)

        logger.info(
            "BLOCO A — FENOMENO EDUCACIONAL"
        )

        figura_01(pares)

        figura_02(pares)

        figura_03(estados)

        figura_04(pares)

        # ----------------------------------------------------
        # Bloco B
        # ----------------------------------------------------

        logger.info("=" * 70)

        logger.info(
            "BLOCO B — DESEMPENHO PREDITIVO"
        )

        figura_05(
            ranking,
            retro,
        )

        figura_06(
            temporal,
        )

        figura_07(
            retro,
        )

        # ----------------------------------------------------
        # Bloco C
        # ----------------------------------------------------

        logger.info("=" * 70)

        logger.info(
            "BLOCO C — APLICABILIDADE E LIMITACOES"
        )

        figura_08(
            equidade,
        )

        figura_09(
            base,
            operacao,
        )

        figura_10(
            operacao,
        )

        # ----------------------------------------------------
        # Manifesto
        # ----------------------------------------------------

        exigir(

            len(FIGURAS) == 10,

            "Quantidade de figuras incorreta.",

        )

        arquivos = [

            OUT_DIR / caminho

            for figura in FIGURAS

            for caminho in figura["arquivos"]

        ]

        exigir(

            len(arquivos) == 20,

            "Quantidade de arquivos graficos incorreta.",

        )

        exigir(

            all(

                p.is_file()

                and p.stat().st_size > 0

                for p in arquivos

            ),

            "Arquivo grafico ausente ou vazio.",

        )

        gerar_catalogo()

        resultado = {

            "status": "CONCLUIDO",

            "versao": VERSAO,

            "n_figuras": 10,

            "n_arquivos_graficos": 20,

            "formatos": [
                "pdf",
                "png",
            ],

            "dpi_png": DPI,

            "n_novos_treinamentos": 0,

            "modelo_principal":
                MODELO_PRINCIPAL,

            "ano_retrospectivo":
                ANO_RETROSPECTIVO,

            "figuras": FIGURAS,

            "avisos": AVISOS,

            "tempo_total_segundos": (

                time.perf_counter()
                - inicio

            ),

        }

        salvar_json(

            resultado,

            OUT_DIR / "31_resumo_figuras.json",

        )

        logger.info("=" * 80)

        logger.info(
            "31 — FIGURAS CONCLUIDAS"
        )

        logger.info("=" * 80)

        logger.info("Figuras distintas: 10")

        logger.info("Arquivos PDF: 10")

        logger.info("Arquivos PNG: 10")

        logger.info("Novos treinamentos: 0")

        logger.info(
            "Avisos: %d",
            len(AVISOS),
        )

        logger.info(

            "Tempo total: %.2fs",

            time.perf_counter()
            - inicio,

        )

        logger.info(
            "Resultados: %s",
            OUT_DIR,
        )

    except Exception as erro:

        logger.exception("ERRO FATAL")

        salvar_json(

            {

                "status": "ERRO",

                "versao": VERSAO,

                "erro": str(erro),

                "traceback":
                    traceback.format_exc(),

                "figuras_geradas":
                    FIGURAS,

                "avisos":
                    AVISOS,

            },

            OUT_DIR / "31_ultimo_erro.json",

        )

        salvar_json(

            {

                "status": "ERRO",

                "versao": VERSAO,

                "erro": str(erro),

            },

            OUT_DIR / "31_resumo_figuras.json",

        )

        raise

    finally:

        plt.close("all")


if __name__ == "__main__":

    main()