from __future__ import annotations

import gc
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

from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ============================================================
# 00 — CONFIGURACOES
# ============================================================

VERSAO = "31_v1"

GOLD_DIR = None
REPORTS_DIR = None

ANO_RETROSPECTIVO = 2024
ANOS_VALIDACAO = [2020, 2021, 2022, 2023]

DPI = 300

SALVAR_PDF = True
SALVAR_PNG = True

GERAR_COM_TITULO = True
GERAR_SEM_TITULO = True

MIN_GRUPO = 30

MODELO_PRINCIPAL = "catboost"

KEYS = [
    "CO_IES",
    "CO_CURSO",
    "NU_ANO_INGRESSO",
    "ANO_ORIGEM",
]

TARGET_TADA = "TADA_FUTURA"
TARGET_D = "QT_DESISTENCIA_FUTURO"

TARGET_Q = "RISCO_DESISTENCIA_FUTURO"

NOMES_MODELOS = {
    "baseline": "Baseline histórico",
    "ridge": "Ridge",
    "binomial": "Binomial",
    "h4": "Híbrido H4",
    "h5": "Híbrido H5",
    "arvore": "Árvore de decisão",
    "catboost": "CatBoost",
}

ORDEM_MODELOS = [
    "baseline",
    "ridge",
    "binomial",
    "h4",
    "h5",
    "arvore",
    "catboost",
]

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

NOMES_CRITERIOS = {
    "tada": "Taxa anual",
    "risco": "Risco condicional",
    "contagem": "Quantidade esperada",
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

CATEGORIAS_ADMINISTRATIVAS = {
    1: "Pública federal",
    2: "Pública estadual",
    3: "Pública municipal",
    4: "Privada com fins lucrativos",
    5: "Privada sem fins lucrativos",
    6: "Privada — particular",
    7: "Especial",
    8: "Privada — comunitária",
    9: "Privada — confessional",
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

FONTE_INEP = (
    "Fonte: elaboração própria com base nos "
    "Indicadores de Trajetória da Educação Superior/INEP."
)

FONTE_MODELOS = (
    "Fonte: elaboração própria. "
    "Resultados consolidados pelo script 30."
)


# ============================================================
# 01 — VARIAVEIS DE EXECUCAO
# ============================================================

logger = logging.getLogger("figuras_finais")

OUT_DIR = None
TAB_DIR = None

FIGURAS_GERADAS = []
AVISOS = []


# ============================================================
# 02 — CONFIGURACAO VISUAL
# ============================================================

def configurar_estilo():

    plt.rcParams.update({

        "figure.facecolor": "white",
        "axes.facecolor": "white",

        "font.family": "DejaVu Sans",
        "font.size": 10,

        "axes.titlesize": 12,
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

        "lines.linewidth": 2.0,

        "savefig.dpi": DPI,
        "savefig.facecolor": "white",

        "pdf.fonttype": 42,
        "ps.fonttype": 42,

    })


# ============================================================
# 03 — UTILITARIOS
# ============================================================

def exigir(condicao, mensagem):

    if not bool(condicao):
        raise ValueError(mensagem)


def avisar(mensagem):

    AVISOS.append(str(mensagem))
    logger.warning(mensagem)


def unicos(lista):

    return list(dict.fromkeys(lista))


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


def fmt_pp(x, casas=1):

    return f"{fmt_num(x, casas)} p.p."


def eixo_percentual(ax, eixo="y", casas=0):

    formatter = mticker.FuncFormatter(
        lambda x, _: fmt_pct(x, casas)
    )

    if eixo == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def eixo_quantidade(ax, eixo="y"):

    def formatador(x, _):

        if abs(x) >= 1_000_000:
            return f"{fmt_num(x / 1_000_000, 1)} mi"

        if abs(x) >= 1000:
            return f"{fmt_num(x / 1000, 0)} mil"

        return fmt_num(x)

    formatter = mticker.FuncFormatter(
        formatador
    )

    if eixo == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def eixo_decimal(ax, eixo="y", casas=1):

    formatter = mticker.FuncFormatter(
        lambda x, _: fmt_num(x, casas)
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
        pad=6,
    )

    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)


def rotulo_codigo(valor, mapa):

    if pd.isna(valor):
        return "Não informado"

    try:

        codigo = int(float(valor))

        return mapa.get(
            codigo,
            f"Código {codigo}",
        )

    except (TypeError, ValueError):

        return str(valor)


def rotular_serie(serie, mapa):

    return serie.map(
        lambda x: rotulo_codigo(x, mapa)
    )


def nome_modelo(modelo):

    return NOMES_MODELOS.get(
        modelo,
        modelo,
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
        "Tabela salva: %s",
        caminho.name,
    )


def ler_csv(consolidado, nome):

    caminho = consolidado / nome

    exigir(
        caminho.is_file(),
        f"Arquivo ausente: {caminho}",
    )

    return pd.read_csv(caminho)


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


# ============================================================
# 04 — LOCALIZACAO UNIVERSAL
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

    return unicos([

        p.resolve()

        for p in candidatos

        if p.exists()

    ])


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
            / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz / "modelagem_longitudinal",

            raiz,

        ])

    for pasta in candidatos:

        if all(

            (pasta / nome).is_file()

            for nome in [

                "features_longitudinais.parquet",

                "alvos_longitudinais.parquet",

                "09_auditoria_vazamento.json",

            ]

        ):

            return pasta.resolve()

    raise FileNotFoundError(
        "Gold longitudinal nao localizada."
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
        "Resultados do script 30 nao localizados."
    )


# ============================================================
# 05 — LOGGING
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

    console = logging.StreamHandler(
        sys.stdout
    )

    console.setFormatter(formatter)

    arquivo = logging.FileHandler(

        OUT_DIR / "31_execucao.log",

        encoding="utf-8",

        mode="a",

    )

    arquivo.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(arquivo)


# ============================================================
# 06 — EXPORTACAO PADRONIZADA DE FIGURAS
# ============================================================

def salvar_figura(

    fig,

    nome,

    titulo,

    subtitulo=None,

    fonte=FONTE_MODELOS,

    nota=None,

):

    fig.subplots_adjust(
        top=0.82,
        bottom=0.20 if nota else 0.15,
    )

    artista_fonte = fig.text(

        0.025,

        0.018,

        fonte,

        fontsize=7.5,

        color=SLATE,

        ha="left",

        va="bottom",

    )

    if nota:

        fig.text(

            0.025,

            0.045,

            nota,

            fontsize=7.5,

            color=SLATE,

            ha="left",

            va="bottom",

            wrap=True,

        )

    artista_titulo = fig.text(

        0.025,

        0.965,

        titulo,

        fontsize=16,

        color=NAVY,

        weight="bold",

        ha="left",

        va="top",

    )

    artista_subtitulo = None

    if subtitulo:

        artista_subtitulo = fig.text(

            0.025,

            0.905,

            subtitulo,

            fontsize=9.5,

            color=SLATE,

            ha="left",

            va="top",

        )

    caminhos = []

    for variante, habilitada in [

        ("com_titulo", GERAR_COM_TITULO),

        ("sem_titulo", GERAR_SEM_TITULO),

    ]:

        if not habilitada:
            continue

        visivel = (
            variante == "com_titulo"
        )

        artista_titulo.set_visible(
            visivel
        )

        if artista_subtitulo is not None:

            artista_subtitulo.set_visible(
                visivel
            )

        fig.subplots_adjust(
            top=0.82 if visivel else 0.95
        )

        for extensao, salvar in [

            ("pdf", SALVAR_PDF),

            ("png", SALVAR_PNG),

        ]:

            if not salvar:
                continue

            pasta = (

                OUT_DIR
                / "figuras"
                / extensao

            )

            pasta.mkdir(
                parents=True,
                exist_ok=True,
            )

            caminho = (
                pasta / f"{nome}.{extensao}"
            )

            fig.savefig(

                caminho,

                dpi=DPI,

                bbox_inches="tight",

                pad_inches=0.16,

            )

            caminhos.append(
                str(
                    caminho.relative_to(
                        OUT_DIR
                    )
                )
            )

    FIGURAS_GERADAS.append({

        "id": nome,

        "titulo": titulo,

        "arquivos": caminhos,

    })

    plt.close(fig)

    logger.info(

        "FIGURA %02d | %s",

        len(FIGURAS_GERADAS),

        nome,

    )


# ============================================================
# 07 — AUDITORIA DOS RESULTADOS CONSOLIDADOS
# ============================================================

def auditar_consolidado(consolidado):

    resumo = json.loads(

        (

            consolidado

            / "30_resumo_final.json"

        ).read_text(
            encoding="utf-8-sig"
        )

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

        "Auditoria do hibrido reprovada.",

    )

    exigir(

        resumo["n_modelos"] == 7,

        "Comparacao de modelos incompleta.",

    )

    exigir(

        resumo["modelo_selecionado"]["modelo"]

        == MODELO_PRINCIPAL,

        "Modelo principal divergente.",

    )

    exigir(

        resumo["n_cenarios_operacionais"] == 84,

        "Cenarios operacionais incompletos.",

    )

    return resumo


# ============================================================
# 08 — CARREGAMENTO DA GOLD
# ============================================================

def carregar_gold(gold):

    arquivo_f = (

        gold

        / "features_longitudinais.parquet"

    )

    arquivo_y = (

        gold

        / "alvos_longitudinais.parquet"

    )

    colunas_f = unicos([

        *KEYS,

        "idade_coorte",

        "QT_INGRESSANTE",

        "QT_PERMANENCIA",

        "QT_DESISTENCIA",

        "QT_CONCLUINTE",

        "TADA",

        "TDA",

        "TAP",

        "TCA",

        "exposicao",

        "CO_REGIAO",

        "CO_UF",

        "CO_CINE_AREA_GERAL",

        "TP_MODALIDADE_ENSINO",

        "TP_CATEGORIA_ADMINISTRATIVA",

    ])

    colunas_y = [

        *KEYS,

        "ANO_ALVO",

        TARGET_TADA,

        TARGET_D,

        TARGET_Q,

    ]

    lf_f = (

        pl.scan_parquet(arquivo_f)

        .select(colunas_f)

    )

    lf_y = (

        pl.scan_parquet(arquivo_y)

        .select(colunas_y)

    )

    estados = lf_f.collect()

    pares = (

        lf_f

        .join(

            lf_y,

            on=KEYS,

            how="inner",

            validate="1:1",

        )

        .collect()

    )

    exigir(

        (

            pares["ANO_ALVO"]

            == pares["ANO_ORIGEM"] + 1

        ).all(),

        "Horizonte temporal inconsistente.",

    )

    exigir(

        pares.select(

            pl.struct(KEYS).n_unique()

        ).item() == pares.height,

        "Duplicatas na Gold longitudinal.",

    )

    exigir(

        estados.height == 2_731_155,

        "Quantidade de estados diferente do contrato 09.",

    )

    exigir(

        pares.height == 2_407_858,

        "Quantidade de pares diferente do contrato 09.",

    )

    logger.info(

        "Estados longitudinais: %s",

        f"{estados.height:,}",

    )

    logger.info(

        "Pares consecutivos: %s",

        f"{pares.height:,}",

    )

    return estados, pares


# ============================================================
# 09 — BASE RETROSPECTIVA
# ============================================================

def carregar_retrospectivo(consolidado, resumo):

    base = (

        pl.read_parquet(

            consolidado

            / "18_base_retrospectiva_2024.parquet"

        )

        .sort(KEYS)

    )

    exigir(

        base.height == resumo["n_avaliacao"],

        "Base retrospectiva com tamanho incorreto.",

    )

    exigir(

        base["ANO_ALVO"].unique().to_list()

        == [ANO_RETROSPECTIVO],

        "Ano retrospectivo inconsistente.",

    )

    exigir(

        base.select(

            pl.struct(KEYS).n_unique()

        ).item() == base.height,

        "Duplicatas na base retrospectiva.",

    )

    return base


# ============================================================
# 10 — AGREGACAO EDUCACIONAL
# ============================================================

def agregar_desistencia(pares, dimensoes):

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
            .alias("ingressantes_referencia"),

            pl.col("QT_PERMANENCIA")
            .sum()
            .alias("permanentes_expostos"),

            pl.col(TARGET_D)
            .sum()
            .alias("desistentes"),

            pl.col(TARGET_TADA)
            .mean()
            .alias("tada_media"),

            pl.col(TARGET_TADA)
            .median()
            .alias("tada_mediana"),

            (

                pl.col("QT_PERMANENCIA") > 0

            ).sum()
            .alias("n_trajetorias_expostas"),

            (

                pl.col(TARGET_TADA) == 0

            ).mean()
            .alias("fracao_tada_zero"),

        ])

        .with_columns([

            (

                100

                * pl.col("desistentes")

                / pl.col("ingressantes_referencia")

            ).alias("tada_agregada"),

            pl.when(

                pl.col("permanentes_expostos") > 0

            )

            .then(

                100

                * pl.col("desistentes")

                / pl.col("permanentes_expostos")

            )

            .otherwise(None)

            .alias("risco_agregado"),

            (

                100

                * pl.col("permanentes_expostos")

                / pl.col("ingressantes_referencia")

            ).alias("exposicao_agregada"),

            (

                100

                * (

                    1

                    - pl.col("n_trajetorias_expostas")

                    / pl.col("n_trajetorias")

                )

            ).alias("pct_zero_estrutural"),

        ])

        .sort(dimensoes)

    )

    return tabela.to_pandas()


# ============================================================
# BLOCO A
# DESISTENCIA COMO FENOMENO EDUCACIONAL
# ============================================================

# ============================================================
# FIGURA 01 — EVOLUCAO ANUAL
# ============================================================

def figura_01_evolucao_anual(pares):

    df = agregar_desistencia(

        pares,

        "ANO_ALVO",

    )

    salvar_tabela(

        df,

        "01_evolucao_anual_desistencia.csv",

    )

    x = df["ANO_ALVO"].to_numpy()

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(13, 4.6),

        gridspec_kw={"wspace": 0.32},

    )

    ax = axes[0]

    ax.bar(

        x,

        df["desistentes"],

        color=TEAL,

        width=0.72,

    )

    ax.set_title(
        "Desistentes observados",
        loc="left",
    )

    eixo_quantidade(ax)

    ax = axes[1]

    ax.plot(

        x,

        df["tada_media"],

        color=NAVY,

        marker="o",

        label="Média das trajetórias",

    )

    ax.plot(

        x,

        df["tada_agregada"],

        color=TEAL,

        marker="s",

        label="Taxa agregada",

    )

    ax.set_title(
        "Taxa anual de desistência",
        loc="left",
    )

    eixo_percentual(ax)

    ax.legend(
        loc="upper right",
        fontsize=8,
    )

    ax = axes[2]

    ax.plot(

        x,

        df["risco_agregado"],

        color=AMBER,

        marker="o",

    )

    ax.set_title(
        "Risco entre permanentes",
        loc="left",
    )

    eixo_percentual(ax)

    for ax in axes:

        preparar_eixo(ax)

        ax.set_xticks(
            x[::2]
        )

        ax.tick_params(
            axis="x",
            rotation=45,
        )

        ax.set_xlabel("Ano-alvo")

        ax.set_ylim(bottom=0)

    salvar_figura(

        fig,

        "fig_01_evolucao_anual_desistencia",

        "Evolução da desistência no universo estudado",

        "Contagens, taxa anual e risco condicional",

        fonte=FONTE_INEP,

        nota=(

            "A composição das coortes varia entre os anos. "

            "Os resultados não representam necessariamente "

            "todo o ensino superior brasileiro."

        ),

    )


# ============================================================
# FIGURA 02 — IDADE DA COORTE
# ============================================================

def figura_02_idade_coorte(pares):

    df = agregar_desistencia(

        pares,

        "idade_coorte",

    )

    # A idade refere-se ao ano de origem.
    # O desfecho pertence ao ano seguinte.

    df["idade_alvo"] = (
        df["idade_coorte"] + 1
    )

    salvar_tabela(

        df,

        "02_dinamica_idade_coorte.csv",

    )

    x = df["idade_alvo"]

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(11, 4.8),

        gridspec_kw={"wspace": 0.28},

    )

    ax = axes[0]

    ax.plot(

        x,

        df["tada_media"],

        marker="o",

        color=NAVY,

        label="TADA média",

    )

    ax.plot(

        x,

        df["tada_agregada"],

        marker="s",

        color=TEAL,

        label="TADA agregada",

    )

    ax.plot(

        x,

        df["risco_agregado"],

        marker="D",

        color=AMBER,

        label="Risco condicional",

    )

    ax.set_title(

        "Intensidade da desistência",

        loc="left",

    )

    ax.legend()

    eixo_percentual(ax)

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

        linestyle="--",

        marker="s",

        label="Trajetórias sem permanentes",

    )

    ax.set_title(

        "Redução da exposição",

        loc="left",

    )

    ax.set_ylim(0, 105)

    eixo_percentual(ax)

    ax.legend()

    for ax in axes:

        preparar_eixo(ax)

        ax.set_xticks(x)

        ax.set_xlabel(
            "Idade da coorte no ano-alvo"
        )

        ax.set_ylim(bottom=0)

    salvar_figura(

        fig,

        "fig_02_dinamica_idade_coorte",

        "A desistência ao longo da trajetória universitária",

        "Taxas anuais, risco condicional e população exposta",

        fonte=FONTE_INEP,

        nota=(

            "Idade zero corresponde ao ano de ingresso; "

            "os pares longitudinais começam a prever "

            "desfechos na idade seguinte."

        ),

    )


# ============================================================
# FIGURA 03 — PERMANENCIA, DESISTENCIA E CONCLUSAO
# ============================================================

def figura_03_estados_acumulados(estados):

    # --------------------------------------------------------
    # Auditoria das identidades
    # --------------------------------------------------------

    diagnostico = estados.with_columns([

        (
            pl.col("QT_PERMANENCIA")
            + pl.col("QT_DESISTENCIA")
            + pl.col("QT_CONCLUINTE")
            - pl.col("QT_INGRESSANTE")
        ).alias("residuo_contagem"),

        (
            pl.col("TAP")
            + pl.col("TDA")
            + pl.col("TCA")
            - 100
        ).alias("residuo_taxas"),

    ])

    auditoria = diagnostico.select([

        pl.len().alias("n_registros"),

        (
            pl.col("residuo_contagem") != 0
        ).sum().alias("n_contagens_divergentes"),

        pl.col("residuo_contagem")
        .abs()
        .max()
        .alias("maior_residuo_contagem"),

        pl.col("residuo_contagem")
        .sum()
        .alias("saldo_residuo_contagem"),

        (
            pl.col("residuo_taxas").abs() > 0.021
        ).sum().alias("n_taxas_divergentes"),

        pl.col("residuo_taxas")
        .abs()
        .max()
        .alias("maior_residuo_taxas"),

        pl.col("residuo_taxas")
        .abs()
        .mean()
        .alias("residuo_medio_taxas"),

    ])

    logger.info("=" * 80)

    logger.info(
        "AUDITORIA DOS ESTADOS ACUMULADOS"
    )

    logger.info(
        "\n%s",
        auditoria.write_csv(separator="\t"),
    )

    divergencias = (

        diagnostico

        .filter(
            pl.col("residuo_contagem") != 0
        )

        .with_columns(

            pl.col("residuo_contagem")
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

            "residuo_contagem",

            "residuo_taxas",

        ])

        .head(20)

    )

    if divergencias.height > 0:

        logger.warning(
            "Divergencias entre as contagens "
            "e o numero de ingressantes."
        )

        logger.info(
            "\n%s",
            divergencias.write_csv(
                separator="\t",
                float_precision=4,
            ),
        )

    # --------------------------------------------------------
    # Validade das taxas publicadas
    # --------------------------------------------------------

    taxas_invalidas = diagnostico.filter(

        pl.any_horizontal([

            pl.col(c).is_null()
            | ~pl.col(c).is_finite()
            | (pl.col(c) < 0)
            | (pl.col(c) > 100)

            for c in ["TAP", "TDA", "TCA"]

        ])

        | (
            pl.col("residuo_taxas").abs()
            > 0.021
        )

        | pl.col("QT_INGRESSANTE").is_null()

        | (
            pl.col("QT_INGRESSANTE") <= 0
        )

    )

    exigir(

        taxas_invalidas.height == 0,

        (
            "Taxas acumuladas invalidas: "
            f"{taxas_invalidas.height} registros."
        ),

    )

    # --------------------------------------------------------
    # Agregacao ponderada pelos ingressantes
    # --------------------------------------------------------

    df = (

        diagnostico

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
                pl.col("TAP")
                * pl.col("QT_INGRESSANTE")
            )
            .sum()
            .alias("tap_ponderada"),

            (
                pl.col("TDA")
                * pl.col("QT_INGRESSANTE")
            )
            .sum()
            .alias("tda_ponderada"),

            (
                pl.col("TCA")
                * pl.col("QT_INGRESSANTE")
            )
            .sum()
            .alias("tca_ponderada"),

            pl.col("residuo_contagem")
            .sum()
            .alias("residuo_contagem"),

        ])

        .sort("idade_coorte")

        .to_pandas()

    )

    # Taxas publicadas ponderadas

    df["permanentes_pct"] = (

        df["tap_ponderada"]
        / df["ingressantes"]

    )

    df["desistentes_pct"] = (

        df["tda_ponderada"]
        / df["ingressantes"]

    )

    df["concluintes_pct"] = (

        df["tca_ponderada"]
        / df["ingressantes"]

    )

    # Taxas reconstruidas pelas contagens,
    # mantidas para comparacao.

    for nome in [

        "permanentes",

        "desistentes",

        "concluintes",

    ]:

        df[nome + "_pct_reconstruida"] = (

            100
            * df[nome]
            / df["ingressantes"]

        )

    df["soma_taxas_publicadas"] = (

        df["permanentes_pct"]

        + df["desistentes_pct"]

        + df["concluintes_pct"]

    )

    df["soma_taxas_reconstruidas"] = (

        df["permanentes_pct_reconstruida"]

        + df["desistentes_pct_reconstruida"]

        + df["concluintes_pct_reconstruida"]

    )

    logger.info(

        "\n%s",

        df[[

            "idade_coorte",

            "soma_taxas_publicadas",

            "soma_taxas_reconstruidas",

            "residuo_contagem",

        ]].to_string(index=False),

    )

    exigir(

        np.allclose(

            df["soma_taxas_publicadas"],

            100,

            atol=0.021,

            rtol=0,

        ),

        "Taxas publicadas ponderadas inconsistentes.",

    )

    salvar_tabela(

        df,

        "03_estados_acumulados.csv",

    )

    # --------------------------------------------------------
    # Visualizacao
    # --------------------------------------------------------

    fig, ax = plt.subplots(

        figsize=(9.5, 4.8)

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

        alpha=0.94,

    )

    ax.set_xlim(
        x.min(),
        x.max(),
    )

    ax.set_ylim(0, 100.05)

    ax.set_xticks(x)

    ax.set_xlabel(
        "Idade da coorte"
    )

    ax.set_ylabel(
        "Participação nos ingressantes"
    )

    eixo_percentual(ax)

    preparar_eixo(ax)

    ax.legend(

        loc="upper center",

        bbox_to_anchor=(0.5, 1.10),

        ncol=3,

    )

    salvar_figura(

        fig,

        "fig_03_permanencia_desistencia_conclusao",

        "Destinos acumulados das coortes de ingresso",

        "Taxas publicadas ponderadas pelos ingressantes",

        fonte=FONTE_INEP,

        nota=(

            "Indicadores acumulados publicados pelo INEP. "

            "A composição das coortes disponíveis "

            "pode variar com a idade."

        ),

    )


# ============================================================
# FIGURAS 04–07 — HETEROGENEIDADE EDUCACIONAL
# ============================================================

def figura_desistencia_grupos(

    pares,

    coluna,

    mapa,

    nome,

    titulo,

):

    # Mesmo ano-alvo para comparabilidade
    # transversal entre os grupos.

    recorte = pares.filter(

        pl.col("ANO_ALVO")

        == ANO_RETROSPECTIVO

    )

    df = agregar_desistencia(

        recorte,

        coluna,

    )

    df["grupo"] = rotular_serie(

        df[coluna],

        mapa,

    )

    df["grupo_pequeno"] = (

        df["n_trajetorias_expostas"]

        < MIN_GRUPO

    )

    salvar_tabela(

        df,

        nome.replace("fig_", "") + ".csv",

    )

    df = df.sort_values(

        "tada_agregada",

        ascending=True,

    )

    y = np.arange(len(df))

    altura = max(

        4.5,

        1.8 + 0.45 * len(df),

    )

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, altura),

        sharey=True,

        gridspec_kw={"wspace": 0.20},

    )

    ax = axes[0]

    barras = ax.barh(

        y,

        df["tada_agregada"],

        color=[

            GRAY if pequeno else TEAL

            for pequeno in df["grupo_pequeno"]

        ],

        height=0.62,

    )

    ax.set_yticks(
        y,
        df["grupo"],
    )

    ax.set_title(

        "Taxa anual agregada",

        loc="left",

    )

    eixo_percentual(ax, "x", 1)

    ax.bar_label(

        barras,

        labels=[

            fmt_pct(v)

            for v in df["tada_agregada"]

        ],

        padding=4,

        fontsize=8,

    )

    ax.margins(x=0.22)

    preparar_eixo(
        ax,
        grade="x",
    )

    ax = axes[1]

    barras = ax.barh(

        y,

        df["risco_agregado"].fillna(0),

        color=[

            GRAY if pequeno else AMBER

            for pequeno in df["grupo_pequeno"]

        ],

        height=0.62,

    )

    ax.set_title(

        "Risco entre permanentes",

        loc="left",

    )

    eixo_percentual(ax, "x", 0)

    ax.bar_label(

        barras,

        labels=[

            fmt_pct(v)
            if pd.notna(v)
            else "—"

            for v in df["risco_agregado"]

        ],

        padding=4,

        fontsize=8,

    )

    preparar_eixo(
        ax,
        grade="x",
    )

    ax.margins(x=0.22)

    fig.subplots_adjust(
        left=0.30,
        right=0.97,
    )

    salvar_figura(

        fig,

        nome,

        titulo,

        f"Desfechos observados em {ANO_RETROSPECTIVO}",

        fonte=FONTE_INEP,

        nota=(

            "Comparação descritiva, sem ajuste pela composição "

            "dos grupos. Cinza: menos de 30 trajetórias expostas."

        ),

    )


# ============================================================
# FIGURA 08 — DISTRIBUICAO DA TADA
# ============================================================

def figura_08_heterogeneidade(pares):

    df = (

        pares

        .filter(

            pl.col("ANO_ALVO")

            == ANO_RETROSPECTIVO

        )

        .select([

            TARGET_TADA,

            "QT_PERMANENCIA",

        ])

        .to_pandas()

    )

    expostos = df[

        df["QT_PERMANENCIA"] > 0

    ].copy()

    positivos = expostos.loc[

        expostos[TARGET_TADA] > 0,

        TARGET_TADA,

    ]

    categorias = [

        "Zero estrutural",

        "Zero entre expostos",

        "TADA positiva",

    ]

    contagens = [

        int(
            (
                df["QT_PERMANENCIA"] == 0
            ).sum()
        ),

        int(
            (
                expostos[TARGET_TADA] == 0
            ).sum()
        ),

        len(positivos),

    ]

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(11, 4.8),

        gridspec_kw={"wspace": 0.36},

    )

    ax = axes[0]

    barras = ax.barh(

        categorias[::-1],

        contagens[::-1],

        color=[TEAL, BLUE, GRAY],

        height=0.58,

    )

    ax.bar_label(

        barras,

        labels=[

            f"{fmt_num(n)}\n"

            f"({fmt_pct(100*n/len(df))})"

            for n in contagens[::-1]

        ],

        padding=5,

        fontsize=8,

    )

    ax.margins(x=0.35)

    eixo_quantidade(ax, "x")

    preparar_eixo(ax, "x")

    ax.set_title(

        "Composição das trajetórias",

        loc="left",

    )

    ax = axes[1]

    ax.hist(

        positivos,

        bins=np.linspace(0, 100, 41),

        color=TEAL,

        edgecolor="white",

    )

    ax.axvline(

        positivos.median(),

        color=AMBER,

        linestyle="--",

        label=(

            "Mediana: "

            + fmt_pct(
                positivos.median()
            )

        ),

    )

    ax.set_title(

        "Taxas positivas",

        loc="left",

    )

    ax.set_xlabel(
        "Taxa anual de desistência"
    )

    ax.set_ylabel(
        "Trajetórias"
    )

    eixo_percentual(ax, "x")

    eixo_quantidade(ax)

    preparar_eixo(ax)

    ax.legend()

    salvar_tabela(

        pd.DataFrame({

            "grupo": categorias,

            "n": contagens,

            "participacao_pct": [

                100 * n / len(df)

                for n in contagens

            ],

        }),

        "08_composicao_tada.csv",

    )

    salvar_figura(

        fig,

        "fig_08_heterogeneidade_tada",

        "A heterogeneidade da desistência entre trajetórias",

        "Distribuição das taxas observadas em 2024",

        fonte=FONTE_INEP,

        nota=(

            "Zero estrutural: nenhuma pessoa permanecia "

            "exposta à desistência no ano de origem."

        ),

    )


# ============================================================
# BLOCO B
# DESEMPENHO E CAPACIDADE PREDITIVA
# ============================================================

# ============================================================
# FIGURA 09 — COMPARACAO DOS MODELOS
# ============================================================

def figura_09_comparacao(ranking, retro):

    df = ranking.merge(

        retro[

            ["modelo", "mae", "rmse", "r2"]

        ],

        on="modelo",

        validate="one_to_one",

    )

    df = df.sort_values(

        "mae_medio",

        ascending=False,

    )

    y = np.arange(len(df))

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(13.5, 5.4),

        sharey=True,

        gridspec_kw={"wspace": 0.16},

    )

    for ax, metrica, nome in zip(

        axes,

        ["mae", "rmse", "r2"],

        ["MAE", "RMSE", "R²"],

    ):

        barras = ax.barh(

            y + 0.17,

            df[metrica + "_medio"],

            height=0.29,

            color=[

                CORES_MODELOS[m]

                for m in df["modelo"]

            ],

        )

        ax.barh(

            y - 0.17,

            df[metrica],

            height=0.29,

            color="white",

            edgecolor=[

                CORES_MODELOS[m]

                for m in df["modelo"]

            ],

            linewidth=1.15,

        )

        ax.set_yticks(

            y,

            df["modelo"].map(nome_modelo),

        )

        ax.set_title(
            nome,
            loc="left",
        )

        preparar_eixo(
            ax,
            grade="x",
        )

        eixo_decimal(
            ax,
            eixo="x",
            casas=1,
        )

        ax.margins(x=0.10)

    fig.legend(

        handles=[

            Patch(

                facecolor=SLATE,

                label="Validação média 2020–2023",

            ),

            Patch(

                facecolor="white",

                edgecolor=SLATE,

                label="Retrospectivo 2024",

            ),

        ],

        loc="lower center",

        bbox_to_anchor=(0.55, 0.10),

        ncol=2,

    )

    fig.subplots_adjust(
        left=0.18
    )

    salvar_figura(

        fig,

        "fig_09_comparacao_modelos",

        "Desempenho preditivo dos sete finalistas",

        "Avaliação temporal e retrospectiva na mesma unidade de análise",

        nota=(

            "MAE e RMSE em pontos percentuais. "

            "CatBoost selecionado pelo menor MAE médio de validação."

        ),

    )


# ============================================================
# FIGURA 10 — ESTABILIDADE TEMPORAL
# ============================================================

def figura_10_estabilidade(temporal):

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(13.5, 5),

        gridspec_kw={"wspace": 0.30},

    )

    for ax, metrica, titulo in zip(

        axes,

        ["mae", "rmse", "r2"],

        ["MAE", "RMSE", "R²"],

    ):

        for modelo in ORDEM_MODELOS:

            df = (

                temporal[

                    temporal["modelo"] == modelo

                ]

                .sort_values("ano_alvo")

            )

            ax.plot(

                df["ano_alvo"],

                df[metrica],

                color=CORES_MODELOS[modelo],

                marker="o",

                markersize=4,

                linewidth=(

                    2.6

                    if modelo in [

                        "catboost",

                        "baseline",

                    ]

                    else 1.1

                ),

                alpha=(

                    1

                    if modelo in [

                        "catboost",

                        "baseline",

                    ]

                    else 0.70

                ),

                linestyle=(

                    "--"

                    if modelo == "baseline"

                    else "-"

                ),

                label=nome_modelo(modelo),

            )

        ax.axvspan(

            2023.5,

            2024.3,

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

        ax.set_xticks(

            [

                2020,

                2021,

                2022,

                2023,

                2024,

            ]

        )

        ax.set_xlabel("Ano-alvo")

        eixo_decimal(ax)

        preparar_eixo(ax)

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="lower center",

        bbox_to_anchor=(0.5, 0.105),

        ncol=4,

        fontsize=8,

    )

    salvar_figura(

        fig,

        "fig_10_estabilidade_temporal",

        "Estabilidade do desempenho ao longo do tempo",

        "Quatro validações temporais e retrospectivo de 2024",

        nota=(

            "A redução do erro acompanha mudanças na composição "

            "etária e na exposição das coortes. "

            "A área sombreada indica o retrospectivo."

        ),

    )


# ============================================================
# FIGURA 11 — ABLACAO DE FEATURES
# ============================================================

def figura_11_ablacao(ablacao):

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(11, 4.8),

        gridspec_kw={"wspace": 0.27},

    )

    for ax, familia, titulo, cor in zip(

        axes,

        ["lineares", "binomial"],

        ["Ridge", "Binomial regularizado"],

        [BLUE, TEAL],

    ):

        df = ablacao[

            ablacao["familia_ablacao"]

            == familia

        ].copy()

        df["ordem"] = (

            df["especificacao"]

            .str.extract(r"(\d+)")[0]

            .astype(int)

        )

        df = df.sort_values("ordem")

        exigir(

            len(df) > 0,

            f"Ablacao ausente: {familia}",

        )

        ax.plot(

            df["especificacao"],

            df["mae_medio"],

            color=cor,

            marker="o",

        )

        ax.axhline(

            3.564263690214786,

            color=AMBER,

            linestyle="--",

            linewidth=1.4,

            label="Baseline histórico",

        )

        ax.set_title(

            titulo,

            loc="left",

        )

        ax.set_ylabel(

            "MAE médio (p.p.)"

        )

        ax.set_xlabel(

            "Especificação de variáveis"

        )

        eixo_decimal(ax, casas=2)

        preparar_eixo(ax)

        ax.legend()

    salvar_figura(

        fig,

        "fig_11_ablacao_features",

        "Contribuição dos conjuntos de variáveis",

        "Comparações com hiperparâmetros fixos",

        nota=(

            "Ablações descritivas dos modelos Ridge e binomial. "

            "H4 e H5 corrigidos não são uma ablação isolada."

        ),

    )


# ============================================================
# FIGURA 12 — OBSERVADO VERSUS PREVISTO
# ============================================================

def figura_12_observado_previsto(base):

    df = (

        base

        .filter(

            pl.col("QT_PERMANENCIA") > 0

        )

        .select([

            TARGET_TADA,

            "tada_baseline",

            "tada_catboost",

        ])

        .to_pandas()

    )

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(10.8, 5.2),

        sharex=True,

        sharey=True,

        gridspec_kw={"wspace": 0.25},

    )

    for ax, modelo, titulo in zip(

        axes,

        ["baseline", "catboost"],

        ["Baseline histórico", "CatBoost"],

    ):

        hb = ax.hexbin(

            df[TARGET_TADA],

            df[f"tada_{modelo}"],

            gridsize=48,

            extent=(0, 100, 0, 100),

            mincnt=1,

            bins="log",

            cmap="Blues",

        )

        ax.plot(

            [0, 100],

            [0, 100],

            color=AMBER,

            linestyle="--",

            linewidth=1.2,

        )

        ax.set_xlim(0, 100)

        ax.set_ylim(0, 100)

        ax.set_aspect(
            "equal",
            adjustable="box",
        )

        ax.set_title(

            titulo,

            loc="left",

        )

        ax.set_xlabel(

            "TADA observada"

        )

        ax.set_ylabel(

            "TADA prevista"

        )

        eixo_percentual(ax)

        eixo_percentual(ax, "x")

        preparar_eixo(ax)

        cb = fig.colorbar(

            hb,

            ax=ax,

            fraction=0.045,

            pad=0.03,

        )

        cb.set_label(

            "Trajetórias",

            fontsize=8,

        )

    salvar_figura(

        fig,

        "fig_12_observado_previsto",

        "Correspondência entre taxas observadas e previstas",

        "Trajetórias expostas à desistência em 2024",

        nota=(

            "A densidade utiliza escala logarítmica. "

            "A linha tracejada representa previsão perfeita."

        ),

    )


# ============================================================
# FIGURA 13 — CALIBRACAO
# ============================================================

def figura_13_calibracao(calibracao):

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(11.2, 5.1),

        gridspec_kw={"wspace": 0.30},

    )

    ax = axes[0]

    ax.plot(

        [0, 100],

        [0, 100],

        color=GRAY,

        linestyle="--",

        label="Calibração ideal",

    )

    for modelo in [

        "baseline",

        "h4",

        "h5",

        "arvore",

        "catboost",

    ]:

        df = (

            calibracao[

                calibracao["modelo"] == modelo

            ]

            .sort_values("faixa")

        )

        ax.plot(

            100 * df["risco_previsto"],

            100 * df["risco_observado"],

            color=CORES_MODELOS[modelo],

            marker="o",

            markersize=4,

            label=nome_modelo(modelo),

        )

    ax.set_title(

        "Curva de calibração",

        loc="left",

    )

    ax.set_xlabel(

        "Risco previsto"

    )

    ax.set_ylabel(

        "Risco observado"

    )

    ax.set_xlim(0, 100)

    ax.set_ylim(0, 100)

    eixo_percentual(ax)

    eixo_percentual(ax, "x")

    preparar_eixo(ax)

    ax.legend(
        fontsize=8,
        loc="upper left",
    )

    ax = axes[1]

    df = calibracao[

        calibracao["modelo"]

        == MODELO_PRINCIPAL

    ].sort_values("faixa")

    labels = [

        f"{int(a*100)}–{int(b*100)}%"

        for a, b in zip(

            df["limite_inferior"],

            df["limite_superior"],

        )

    ]

    ax.bar(

        labels,

        df["n_expostos"],

        color=TEAL,

        width=0.7,

    )

    ax.set_title(

        "Exposição por faixa de risco — CatBoost",

        loc="left",

    )

    ax.tick_params(

        axis="x",

        rotation=45,

    )

    ax.set_ylabel(

        "Estudantes permanentes"

    )

    eixo_quantidade(ax)

    preparar_eixo(ax)

    salvar_figura(

        fig,

        "fig_13_calibracao_risco",

        "Calibração das estimativas de risco",

        "Risco observado e previsto ponderado pela exposição",

        nota=(

            "Faixas de risco calculadas sobre as trajetórias "

            "expostas. Calibração não implica identificação causal."

        ),

    )


# ============================================================
# FIGURA 14 — CONTAGENS OBSERVADAS E PREVISTAS
# ============================================================

def figura_14_contagens(retro):

    df = retro.sort_values(

        "desistentes_previstos",

        ascending=True,

    )

    observado = df[

        "desistentes_observados"

    ].iloc[0]

    fig, ax = plt.subplots(

        figsize=(9.7, 5.2)

    )

    barras = ax.barh(

        df["modelo"].map(nome_modelo),

        df["desistentes_previstos"],

        color=[

            CORES_MODELOS[m]

            for m in df["modelo"]

        ],

        height=0.62,

    )

    ax.axvline(

        observado,

        color=NAVY,

        linewidth=2,

        linestyle="--",

        label=(

            "Observado: "

            + fmt_num(observado)

        ),

    )

    ax.bar_label(

        barras,

        labels=[

            fmt_num(v)

            for v in df["desistentes_previstos"]

        ],

        padding=5,

        fontsize=9,

    )

    ax.set_xlim(

        0,

        max(

            observado,

            df["desistentes_previstos"].max(),

        ) * 1.23,

    )

    ax.legend(
        loc="lower right",
    )

    eixo_quantidade(ax, "x")

    preparar_eixo(ax, "x")

    ax.set_xlabel(

        "Quantidade de desistentes"

    )

    fig.subplots_adjust(
        left=0.22,
    )

    salvar_figura(

        fig,

        "fig_14_desistentes_observados_previstos",

        "Quantidade agregada de desistentes",

        "Comparação retrospectiva de 2024",

        nota=(

            "As contagens previstas são expectativas, "

            "não identificações individuais de estudantes."

        ),

    )


# ============================================================
# BLOCO C
# APLICABILIDADE, EQUIDADE E LIMITACOES
# ============================================================

# ============================================================
# UTILITARIO — ERROS POR GRUPO
# ============================================================

def painel_erros_grupos(

    ax,

    equidade,

    dimensao,

    mapa=None,

    titulo=None,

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

    else:

        df["rotulo"] = df["grupo"].astype(str)

    piv = df.pivot(

        index="rotulo",

        columns="modelo",

        values="mae_expostos",

    )

    piv = piv.sort_values(

        "catboost",

        ascending=True,

    )

    y = np.arange(len(piv))

    ax.barh(

        y + 0.17,

        piv["baseline"],

        height=0.29,

        color=AMBER,

        alpha=0.78,

        label="Baseline",

    )

    ax.barh(

        y - 0.17,

        piv["catboost"],

        height=0.29,

        color=TEAL,

        label="CatBoost",

    )

    ax.set_yticks(

        y,

        piv.index,

    )

    if titulo:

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

        1,

    )

    preparar_eixo(

        ax,

        "x",

    )


# ============================================================
# FIGURA 15 — ERROS REGIONAIS
# ============================================================

def figura_15_erros_regiao(equidade):

    fig, ax = plt.subplots(

        figsize=(9.6, 4.8)

    )

    painel_erros_grupos(

        ax,

        equidade,

        "CO_REGIAO",

        REGIOES,

        "Grandes regiões",

    )

    ax.legend(

        loc="lower right"

    )

    fig.subplots_adjust(
        left=0.23
    )

    salvar_figura(

        fig,

        "fig_15_erros_por_regiao",

        "Heterogeneidade geográfica dos erros preditivos",

        "Comparação entre CatBoost e baseline em 2024",

        nota=(

            "Apenas grupos com pelo menos 30 trajetórias expostas. "

            "Diferenças descritivas, sem interpretação causal."

        ),

    )


# ============================================================
# FIGURA 16 — MODALIDADE E CATEGORIA ADMINISTRATIVA
# ============================================================

def figura_16_erros_institucionais(equidade):

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(13, 5.8),

        gridspec_kw={

            "width_ratios": [1, 1.5],

            "wspace": 0.65,

        },

    )

    painel_erros_grupos(

        axes[0],

        equidade,

        "TP_MODALIDADE_ENSINO",

        MODALIDADES,

        "Modalidade de ensino",

    )

    painel_erros_grupos(

        axes[1],

        equidade,

        "TP_CATEGORIA_ADMINISTRATIVA",

        CATEGORIAS_ADMINISTRATIVAS,

        "Categoria administrativa",

    )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="lower center",

        bbox_to_anchor=(0.5, 0.11),

        ncol=2,

    )

    fig.subplots_adjust(
        left=0.15
    )

    salvar_figura(

        fig,

        "fig_16_erros_modalidade_categoria",

        "Erros preditivos em diferentes contextos institucionais",

        "MAE entre as trajetórias expostas em 2024",

        nota=(

            "Grupos com pelo menos 30 trajetórias expostas. "

            "Categorias não são agregadas arbitrariamente."

        ),

    )


# ============================================================
# FIGURA 17 — IDADE E PORTE DA COORTE
# ============================================================

def figura_17_erros_idade_porte(equidade):

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(11.6, 4.8),

        gridspec_kw={"wspace": 0.28},

    )

    ax = axes[0]

    for modelo in [

        "baseline",

        "catboost",

        "h4",

        "h5",

    ]:

        df = equidade[

            (

                equidade["dimensao"]

                == "idade_coorte"

            )

            & (

                equidade["modelo"]

                == modelo

            )

            & (

                equidade["n_expostos"]

                >= MIN_GRUPO

            )

        ].copy()

        df["idade"] = (

            pd.to_numeric(

                df["grupo"],

                errors="coerce",

            ) + 1

        )

        df = df.sort_values("idade")

        ax.plot(

            df["idade"],

            df["mae_expostos"],

            color=CORES_MODELOS[modelo],

            marker="o",

            label=nome_modelo(modelo),

        )

    ax.set_title(

        "Idade da coorte no ano-alvo",

        loc="left",

    )

    ax.set_xlabel("Idade")

    ax.set_ylabel("MAE entre expostos (p.p.)")

    eixo_decimal(ax)

    preparar_eixo(ax)

    ax.legend(fontsize=8)

    ax = axes[1]

    ordem = [

        "1-10",

        "11-30",

        "31-100",

        "101-300",

        "301+",

    ]

    for modelo in [

        "baseline",

        "catboost",

    ]:

        df = equidade[

            (

                equidade["dimensao"]

                == "porte_coorte"

            )

            & (

                equidade["modelo"]

                == modelo

            )

        ].copy()

        df = (

            df.set_index("grupo")

            .reindex(ordem)

        )

        ax.plot(

            ordem,

            df["mae_expostos"],

            marker="o",

            color=CORES_MODELOS[modelo],

            label=nome_modelo(modelo),

        )

    ax.set_title(

        "Porte original da coorte",

        loc="left",

    )

    ax.set_xlabel(

        "Número de ingressantes"

    )

    eixo_decimal(ax)

    preparar_eixo(ax)

    ax.legend(fontsize=8)

    salvar_figura(

        fig,

        "fig_17_erros_idade_porte",

        "Erros segundo a idade e o porte das coortes",

        "Trajetórias expostas em 2024",

        nota=(

            "O porte é definido pelo número original de ingressantes, "

            "e não pela quantidade de estudantes permanentes."

        ),

    )


# ============================================================
# FIGURA 18 — DISTRIBUICAO DOS ERROS
# ============================================================

def figura_18_distribuicao_erros(base):

    df = (

        base

        .filter(

            pl.col("QT_PERMANENCIA") > 0

        )

        .select([

            f"erro_{m}"

            for m in ORDEM_MODELOS

        ])

        .to_pandas()

    )

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12.3, 5),

        gridspec_kw={"wspace": 0.42},

    )

    ax = axes[0]

    dados = [

        df[f"erro_{m}"].to_numpy()

        for m in ORDEM_MODELOS

    ]

    bp = ax.boxplot(

        dados,

        vert=False,

        patch_artist=True,

        showfliers=False,

        whis=[5, 95],

        medianprops={

            "color": NAVY,

            "linewidth": 1.5,

        },

    )

    for caixa, modelo in zip(

        bp["boxes"],

        ORDEM_MODELOS,

    ):

        caixa.set_facecolor(

            CORES_MODELOS[modelo]

        )

        caixa.set_alpha(0.7)

    ax.set_yticks(

        np.arange(

            1,

            len(ORDEM_MODELOS) + 1,

        ),

        [

            nome_modelo(m)

            for m in ORDEM_MODELOS

        ],

    )

    ax.axvline(

        0,

        color=NAVY,

        linestyle="--",

        linewidth=1,

    )

    ax.set_title(

        "Distribuição dos resíduos",

        loc="left",

    )

    ax.set_xlabel(

        "Previsão − observado (p.p.)"

    )

    preparar_eixo(ax, "x")

    ax = axes[1]

    for modelo in [

        "baseline",

        "catboost",

        "h4",

        "h5",

    ]:

        erros = np.sort(

            np.abs(

                df[f"erro_{modelo}"]

                .to_numpy()

            )

        )

        acumulada = (

            100

            * np.arange(

                1,

                len(erros) + 1,

            )

            / len(erros)

        )

        ax.plot(

            erros,

            acumulada,

            color=CORES_MODELOS[modelo],

            label=nome_modelo(modelo),

        )

    ax.set_xlim(0, 30)

    ax.set_ylim(0, 100)

    ax.set_title(

        "Distribuição acumulada do erro absoluto",

        loc="left",

    )

    ax.set_xlabel("Erro absoluto (p.p.)")

    ax.set_ylabel("Trajetórias")

    eixo_percentual(ax)

    preparar_eixo(ax)

    ax.legend(fontsize=8)

    fig.subplots_adjust(
        left=0.17
    )

    salvar_figura(

        fig,

        "fig_18_distribuicao_erros",

        "Distribuição dos erros de previsão",

        "Diagnóstico entre as trajetórias expostas",

        nota=(

            "Boxplots: extremos nos percentis 5 e 95. "

            "O painel acumulado exibe erros de até 30 pontos percentuais."

        ),

    )


# ============================================================
# FIGURA 19 — CURVAS DE ABRANGENCIA
# ============================================================

def figura_19_curvas_abrangencia(base):

    colunas = [

        *KEYS,

        "QT_PERMANENCIA",

        TARGET_D,

        *[

            f"desistentes_{m}"

            for m in ORDEM_MODELOS

        ],

    ]

    df = (

        base

        .filter(

            pl.col("QT_PERMANENCIA") > 0

        )

        .sort(KEYS)

        .select(colunas)

        .to_pandas()

    )

    observado = df[TARGET_D].to_numpy()

    total = observado.sum()

    n = len(df)

    capacidades = np.arange(

        1,

        101,

    ) / 100

    k = np.ceil(

        capacidades * n

    ).astype(int)

    fig, ax = plt.subplots(

        figsize=(9.7, 5.1)

    )

    registros = []

    for modelo in [

        "baseline",

        "arvore",

        "catboost",

        "h4",

        "h5",

    ]:

        score = df[

            f"desistentes_{modelo}"

        ].to_numpy()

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

        ax.plot(

            np.r_[0, capacidades * 100],

            np.r_[0, abrangencia],

            color=CORES_MODELOS[modelo],

            linewidth=(

                2.8

                if modelo == "catboost"

                else 1.4

            ),

            label=nome_modelo(modelo),

        )

        registros.extend([

            {

                "modelo": modelo,

                "capacidade_pct":
                    c * 100,

                "k":
                    int(kk),

                "abrangencia_pct":
                    a,

            }

            for c, kk, a in zip(

                capacidades,

                k,

                abrangencia,

            )

        ])

    ordem_oracle = np.argsort(

        -observado,

        kind="stable",

    )

    oracle = (

        100

        * np.cumsum(

            observado[ordem_oracle]

        )[k - 1]

        / total

    )

    ax.plot(

        np.r_[0, capacidades * 100],

        np.r_[0, oracle],

        color=NAVY,

        linestyle=":",

        label="Limite retrospectivo ideal",

    )

    ax.plot(

        [0, 100],

        [0, 100],

        color=GRAY,

        linestyle="--",

        label="Referência aleatória esperada",

    )

    ax.set_xlim(0, 100)

    ax.set_ylim(0, 102)

    ax.set_xlabel(

        "Trajetórias expostas priorizadas"

    )

    ax.set_ylabel(

        "Desistentes observados abrangidos"

    )

    eixo_percentual(ax)

    eixo_percentual(ax, "x")

    preparar_eixo(ax)

    ax.legend(

        loc="lower right",

        fontsize=8,

    )

    salvar_tabela(

        pd.DataFrame(registros),

        "19_curvas_abrangencia.csv",

    )

    salvar_figura(

        fig,

        "fig_19_curvas_abrangencia",

        "Abrangência do acompanhamento acadêmico",

        "Priorização pela quantidade esperada de desistentes",

        nota=(

            "Avaliação retrospectiva de 2024. "

            "Desistentes abrangidos não equivalem a desistências evitadas."

        ),

    )


# ============================================================
# FIGURA 20 — CRITERIOS DE PRIORIZACAO
# ============================================================

def figura_20_criterios(operacao):

    df = operacao[

        operacao["modelo"].isin([

            "baseline",

            "catboost",

            "arvore",

        ])

    ].copy()

    capacidades = [

        0.01,

        0.05,

        0.10,

        0.20,

    ]

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(13.5, 4.8),

        sharey=True,

        gridspec_kw={"wspace": 0.22},

    )

    x = np.arange(

        len(capacidades)

    )

    for ax, criterio in zip(

        axes,

        ["tada", "risco", "contagem"],

    ):

        for i, modelo in enumerate([

            "baseline",

            "catboost",

            "arvore",

        ]):

            g = (

                df[

                    (

                        df["modelo"]

                        == modelo

                    )

                    & (

                        df["criterio"]

                        == criterio

                    )

                ]

                .set_index(

                    "fracao_capacidade"

                )

                .reindex(capacidades)

            )

            ax.bar(

                x + (i - 1) * 0.23,

                g["pct_desistentes_observados"],

                width=0.22,

                color=CORES_MODELOS[modelo],

                label=nome_modelo(modelo),

            )

        ax.set_title(

            NOMES_CRITERIOS[criterio],

            loc="left",

        )

        ax.set_xticks(

            x,

            [

                fmt_pct(100*c, 0)

                for c in capacidades

            ],

        )

        ax.set_xlabel(

            "Capacidade de monitoramento"

        )

        eixo_percentual(ax)

        preparar_eixo(ax)

    axes[0].set_ylabel(

        "Desistentes observados abrangidos"

    )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="lower center",

        bbox_to_anchor=(0.5, 0.10),

        ncol=3,

    )

    salvar_figura(

        fig,

        "fig_20_criterios_priorizacao",

        "O critério de priorização modifica a abrangência",

        "Comparação de estratégias sob capacidades constantes",

        nota=(

            "Retrospectivo de 2024. A capacidade representa "

            "o número de trajetórias, não o custo efetivo das intervenções."

        ),

    )


# ============================================================
# FIGURA 21 — GANHO OPERACIONAL
# ============================================================

def figura_21_ganho_operacional(operacao):

    df = operacao[

        operacao["modelo"]

        == MODELO_PRINCIPAL

    ].copy()

    capacidades = [

        0.01,

        0.05,

        0.10,

        0.20,

    ]

    fig, ax = plt.subplots(

        figsize=(9.8, 5)

    )

    x = np.arange(

        len(capacidades)

    )

    for i, criterio in enumerate([

        "tada",

        "risco",

        "contagem",

    ]):

        g = (

            df[

                df["criterio"]

                == criterio

            ]

            .set_index(

                "fracao_capacidade"

            )

            .reindex(capacidades)

        )

        barras = ax.bar(

            x + (i-1)*0.23,

            g["ganho_desistentes_abrangidos"],

            width=0.22,

            color=CORES_CRITERIOS[criterio],

            label=NOMES_CRITERIOS[criterio],

        )

        ax.bar_label(

            barras,

            labels=[

                fmt_num(v)

                for v in g[

                    "ganho_desistentes_abrangidos"

                ]

            ],

            padding=3,

            fontsize=8,

        )

    ax.axhline(

        0,

        color=NAVY,

        linewidth=1,

    )

    ax.set_xticks(

        x,

        [

            fmt_pct(100*c, 0)

            for c in capacidades

        ],

    )

    ax.set_xlabel(

        "Capacidade de monitoramento"

    )

    ax.set_ylabel(

        "Diferença de desistentes abrangidos"

    )

    eixo_quantidade(ax)

    preparar_eixo(ax)

    ax.margins(y=0.23)

    ax.legend(

        loc="best",

        fontsize=8,

    )

    salvar_figura(

        fig,

        "fig_21_ganho_operacional_baseline",

        "Ganho operacional do CatBoost frente ao baseline",

        "Mesmo critério de priorização e mesma capacidade",

        nota=(

            "Valores positivos indicam mais desistentes observados "

            "nas trajetórias selecionadas. Valores negativos "

            "indicam desempenho inferior ao baseline."

        ),

    )


# ============================================================
# FIGURA 22 — PERFIL DAS TRAJETORIAS PRIORIZADAS
# ============================================================

def figura_22_perfil_priorizadas(base):

    df = (

        base

        .filter(

            pl.col("QT_PERMANENCIA") > 0

        )

        .sort(KEYS)

        .to_pandas()

    )

    capacidade = 0.05

    k = int(

        np.ceil(

            capacidade * len(df)

        )

    )

    criterios = {

        "tada":
            "tada_catboost",

        "risco":
            "risco_catboost",

        "contagem":
            "desistentes_catboost",

    }

    grupos = {

        "universo":

            df,

    }

    for criterio, coluna in criterios.items():

        ordem = np.argsort(

            -df[coluna].to_numpy(),

            kind="stable",

        )

        grupos[criterio] = df.iloc[

            ordem[:k]

        ].copy()

    ordem_porte = [

        "1-10",

        "11-30",

        "31-100",

        "101-300",

        "301+",

    ]

    dimensoes = [

        (

            "porte_coorte",

            ordem_porte,

            "Porte da coorte",

        ),

        (

            "TP_MODALIDADE_ENSINO",

            None,

            "Modalidade de ensino",

        ),

    ]

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, 4.8),

        gridspec_kw={"wspace": 0.30},

    )

    registros = []

    for ax, (dimensao, ordem, titulo) in zip(

        axes,

        dimensoes,

    ):

        perfis = []

        for nome, g in grupos.items():

            serie = g[dimensao]

            if dimensao == "TP_MODALIDADE_ENSINO":

                serie = rotular_serie(

                    serie,

                    MODALIDADES,

                )

            valores = (

                serie

                .fillna("Não informado")

                .value_counts(

                    normalize=True

                )

                * 100

            )

            perfis.append(

                valores.rename(nome)

            )

            for categoria, participacao in valores.items():

                registros.append({

                    "criterio":

                        nome,

                    "dimensao":

                        dimensao,

                    "grupo":

                        categoria,

                    "participacao_pct":

                        participacao,

                    "n_trajetorias":

                        len(g),

                })

        perfis = (

            pd.concat(

                perfis,

                axis=1,

            )

            .fillna(0)

        )

        if ordem is not None:

            perfis = perfis.reindex(

                ordem,

                fill_value=0,

            )

        perfis = perfis.T

        esquerda = np.zeros(

            len(perfis)

        )

        paleta = [

            LIGHTTEAL,

            TEAL,

            BLUE,

            AMBER,

            SLATE,

            GRAY,

        ]

        rotulos = [

            "Universo",

            "TADA",

            "Risco",

            "Quantidade",

        ]

        for i, categoria in enumerate(

            perfis.columns

        ):

            v = perfis[categoria].to_numpy()

            ax.barh(

                rotulos,

                v,

                left=esquerda,

                color=paleta[

                    i % len(paleta)

                ],

                height=0.60,

                label=str(categoria),

            )

            esquerda += v

        ax.set_xlim(0, 100)

        ax.set_title(

            titulo,

            loc="left",

        )

        eixo_percentual(ax, "x")

        preparar_eixo(ax, "x")

        ax.legend(

            loc="upper center",

            bbox_to_anchor=(0.5, -0.14),

            ncol=3,

            fontsize=8,

        )

        ax.invert_yaxis()

    salvar_tabela(

        pd.DataFrame(registros),

        "22_perfil_priorizadas.csv",

    )

    salvar_figura(

        fig,

        "fig_22_perfil_trajetorias_priorizadas",

        "Quem é priorizado pelo sistema?",

        f"CatBoost — capacidade de 5% ({fmt_num(k)} trajetórias)",

        nota=(

            "Comparação da composição das listas priorizadas "

            "com o universo de trajetórias expostas em 2024."

        ),

    )


# ============================================================
# 11 — MANIFESTO EDITORIAL
# ============================================================

def gerar_catalogo():

    linhas = [

        "# Catálogo de figuras — Entrega final",

        "",

        "## Bloco A — Fenômeno educacional",

        "",

    ]

    for i, item in enumerate(

        FIGURAS_GERADAS,

        start=1,

    ):

        if i == 9:

            linhas.extend([

                "",

                "## Bloco B — Desempenho preditivo",

                "",

            ])

        if i == 15:

            linhas.extend([

                "",

                "## Bloco C — Aplicabilidade e limitações",

                "",

            ])

        linhas.append(

            f"{i:02d}. **{item['titulo']}**"

            f" — `{item['id']}`"

        )

    linhas.extend([

        "",

        "## Recomendação editorial",

        "",

        "Slides: figuras 02, 09, 14, 20 ou 21, 15 ou 17.",

        "",

        "Relatório: figuras 01, 02, 03, 09, 10, "

        "13, 15, 19, 20 e 22, conforme espaço.",

        "",

        "As demais figuras podem ser utilizadas em apêndices.",

        "",

        "Os resultados educacionais são descritivos e limitados "

        "ao universo de coortes disponíveis.",

    ])

    (

        OUT_DIR

        / "31_catalogo_figuras.md"

    ).write_text(

        "\n".join(linhas),

        encoding="utf-8",

    )


# ============================================================
# 12 — MAIN
# ============================================================

def main():

    global OUT_DIR, TAB_DIR

    inicio = time.perf_counter()

    FIGURAS_GERADAS.clear()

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

    TAB_DIR = (

        OUT_DIR

        / "tabelas_figuras"

    )

    OUT_DIR.mkdir(

        parents=True,

        exist_ok=True,

    )

    TAB_DIR.mkdir(

        parents=True,

        exist_ok=True,

    )

    configurar_logging()

    configurar_estilo()

    try:

        logger.info("=" * 90)

        logger.info(

            "31 — FIGURAS DOS RESULTADOS FINAIS"

        )

        logger.info("=" * 90)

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

        # ----------------------------------------------------
        # ETAPA 1 — CONTRATO
        # ----------------------------------------------------

        resumo = auditar_consolidado(

            consolidado

        )

        # ----------------------------------------------------
        # ETAPA 2 — CARREGAMENTO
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

        calibracao = ler_csv(

            consolidado,

            "11_calibracao_risco.csv",

        )

        operacao = ler_csv(

            consolidado,

            "13_cenarios_operacionais.csv",

        )

        ablacao = ler_csv(

            consolidado,

            "16_ablacao_configuracoes_fixas.csv",

        )

        exigir(

            len(ranking) == 7,

            "Ranking incompleto.",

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

        # ----------------------------------------------------
        # BLOCO A
        # ----------------------------------------------------

        logger.info("=" * 90)

        logger.info(

            "BLOCO A — FENOMENO EDUCACIONAL"

        )

        logger.info("=" * 90)

        figura_01_evolucao_anual(

            pares

        )

        figura_02_idade_coorte(

            pares

        )

        figura_03_estados_acumulados(

            estados

        )

        figura_desistencia_grupos(

            pares,

            "CO_REGIAO",

            REGIOES,

            "fig_04_desistencia_regiao",

            "Desistência por grande região",

        )

        figura_desistencia_grupos(

            pares,

            "TP_MODALIDADE_ENSINO",

            MODALIDADES,

            "fig_05_desistencia_modalidade",

            "Desistência por modalidade de ensino",

        )

        figura_desistencia_grupos(

            pares,

            "TP_CATEGORIA_ADMINISTRATIVA",

            CATEGORIAS_ADMINISTRATIVAS,

            "fig_06_desistencia_categoria",

            "Desistência por categoria administrativa",

        )

        figura_desistencia_grupos(

            pares,

            "CO_CINE_AREA_GERAL",

            AREAS_CINE,

            "fig_07_desistencia_area_cine",

            "Desistência por área de formação",

        )

        figura_08_heterogeneidade(

            pares

        )

        del estados

        del pares

        gc.collect()

        # ----------------------------------------------------
        # BLOCO B
        # ----------------------------------------------------

        logger.info("=" * 90)

        logger.info(

            "BLOCO B — DESEMPENHO PREDITIVO"

        )

        logger.info("=" * 90)

        figura_09_comparacao(

            ranking,

            retro,

        )

        figura_10_estabilidade(

            temporal

        )

        figura_11_ablacao(

            ablacao

        )

        figura_12_observado_previsto(

            base

        )

        figura_13_calibracao(

            calibracao

        )

        figura_14_contagens(

            retro

        )

        # ----------------------------------------------------
        # BLOCO C
        # ----------------------------------------------------

        logger.info("=" * 90)

        logger.info(

            "BLOCO C — APLICABILIDADE E LIMITACOES"

        )

        logger.info("=" * 90)

        figura_15_erros_regiao(

            equidade

        )

        figura_16_erros_institucionais(

            equidade

        )

        figura_17_erros_idade_porte(

            equidade

        )

        figura_18_distribuicao_erros(

            base

        )

        figura_19_curvas_abrangencia(

            base

        )

        figura_20_criterios(

            operacao

        )

        figura_21_ganho_operacional(

            operacao

        )

        figura_22_perfil_priorizadas(

            base

        )

        # ----------------------------------------------------
        # MANIFESTO
        # ----------------------------------------------------

        exigir(

            len(FIGURAS_GERADAS) == 22,

            "Quantidade de figuras incorreta.",

        )

        gerar_catalogo()

        n_arquivos = sum(

            len(f["arquivos"])

            for f in FIGURAS_GERADAS

        )

        resultado = {

            "status": "CONCLUIDO",

            "versao": VERSAO,

            "n_figuras": len(

                FIGURAS_GERADAS

            ),

            "n_arquivos": n_arquivos,

            "dpi_png": DPI,

            "n_novos_treinamentos": 0,

            "modelo_principal":

                MODELO_PRINCIPAL,

            "ano_retrospectivo":

                ANO_RETROSPECTIVO,

            "figuras":

                FIGURAS_GERADAS,

            "avisos":

                AVISOS,

            "tempo_total_segundos":

                time.perf_counter()

                - inicio,

            "nota_metodologica": (

                "As figuras educacionais descrevem "

                "o universo de coortes presentes na Gold. "

                "As taxas agregadas usam denominadores "

                "explicitamente definidos. "

                "As comparacoes preditivas e operacionais "

                "derivam dos resultados auditados pelo 30. "

                "Nao houve reestimacao dos modelos."

            ),

        }

        salvar_json(

            resultado,

            OUT_DIR / "31_resumo_figuras.json",

        )

        logger.info("=" * 90)

        logger.info(

            "31 — FIGURAS CONCLUIDAS"

        )

        logger.info("=" * 90)

        logger.info(

            "Figuras: %d",

            len(FIGURAS_GERADAS),

        )

        logger.info(

            "Arquivos graficos: %d",

            n_arquivos,

        )

        logger.info(

            "Novos treinamentos: 0"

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

        logger.exception(

            "ERRO FATAL"

        )

        salvar_json(

            {

                "status": "ERRO",

                "versao": VERSAO,

                "erro": str(erro),

                "traceback":

                    traceback.format_exc(),

                "figuras_geradas":

                    FIGURAS_GERADAS,

            },

            OUT_DIR / "31_ultimo_erro.json",

        )

        raise

    finally:

        plt.close("all")


if __name__ == "__main__":

    main()