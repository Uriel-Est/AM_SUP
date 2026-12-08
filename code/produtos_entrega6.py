from pathlib import Path
import sys
import json
import math
import warnings

import numpy as np
import pandas as pd
import polars as pl
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator

# ============================================================
# CONFIGURACOES
# ============================================================

REPORTS = Path("./reports")

OUT = REPORTS / "entrega_06" / "figuras"

DIR_23 = REPORTS / "baselines_longitudinais"
DIR_24 = REPORTS / "modelos_lineares_regularizados_v2"
DIR_25 = REPORTS / "modelo_binomial_regularizado"
DIR_26 = REPORTS / "modelo_hibrido_risco"
DIR_27 = REPORTS / "modelos_arvores"

DPI = 300

GERAR_COM_TITULO = True
GERAR_SEM_TITULO = True

SEED = 42

OUT.mkdir(parents=True, exist_ok=True)

for pasta in ["com_titulo", "sem_titulo"]:
    (OUT / pasta).mkdir(parents=True, exist_ok=True)

KEYS = [
    "CO_IES",
    "CO_CURSO",
    "NU_ANO_INGRESSO",
    "ANO_ORIGEM",
]

TARGET = "TADA_FUTURA"
TARGET_D = "QT_DESISTENCIA_FUTURO"

NAVY = "#244B70"
TEAL = "#398D77"
OCHRE = "#C18A40"
SLATE = "#64748B"
GRAY = "#A1A1AA"
LIGHT = "#EDF3F6"
RED = "#AC5151"
INK = "#243746"
WHITE = "#FFFFFF"

MODELOS_ORDEM = [
    "Baseline",
    "Ridge",
    "Binomial",
    "Híbrido H4*",
    "Híbrido H5*",
    "Árvore",
    "CatBoost",
]

CORES_MODELOS = {
    "Baseline": GRAY,
    "Ridge": SLATE,
    "Binomial": "#547D9F",
    "Híbrido H4*": "#86B2AC",
    "Híbrido H5*": "#AED0C9",
    "Árvore": OCHRE,
    "CatBoost": NAVY,
}

# ============================================================
# ESTILO MATPLOTLIB
# ============================================================

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "DejaVu Sans",
        "Arial",
        "Liberation Sans",
    ],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlecolor": NAVY,
    "axes.grid": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ============================================================
# FUNCOES AUXILIARES
# ============================================================

def log(msg):
    print(msg, flush=True)


def fmt(x, casas=2):
    return (
        f"{x:,.{casas}f}"
        .replace(",", "@")
        .replace(".", ",")
        .replace("@", ".")
    )


def decimal_axis(casas=1):
    return FuncFormatter(
        lambda x, _: fmt(x, casas)
    )


def inteiro_axis():
    return FuncFormatter(
        lambda x, _: fmt(x, 0)
    )


def titulo_painel(ax, letra, titulo):
    ax.set_title(
        f"{letra}. {titulo}",
        loc="left",
        pad=10,
    )


def grade(ax, eixo="y"):
    ax.grid(
        axis=eixo,
        color="#DDE5EB",
        linewidth=0.6,
        alpha=0.8,
    )
    ax.set_axisbelow(True)


def salvar(fig, nome, titulo=None):

    if GERAR_SEM_TITULO:

        for ext in ["pdf", "png"]:

            fig.savefig(
                OUT / "sem_titulo" / f"{nome}.{ext}",
                dpi=DPI,
                bbox_inches="tight",
                pad_inches=0.10,
            )

    if GERAR_COM_TITULO:

        if titulo:

            fig.suptitle(
                titulo,
                fontsize=13,
                fontweight="bold",
                color=NAVY,
            )

        for ext in ["pdf", "png"]:

            fig.savefig(
                OUT / "com_titulo" / f"{nome}.{ext}",
                dpi=DPI,
                bbox_inches="tight",
                pad_inches=0.12,
            )

    plt.close(fig)

    log(f"OK | {nome}")


def ler_csv(caminho):

    caminho = Path(caminho)

    if not caminho.is_file():
        raise FileNotFoundError(caminho)

    return pd.read_csv(
        caminho,
        encoding="utf-8-sig",
        low_memory=False,
    )


def arr(df, coluna):
    return (
        df[coluna]
        .cast(pl.Float64)
        .to_numpy()
        .copy()
    )


def exigir(condicao, mensagem):
    if not bool(condicao):
        raise ValueError(mensagem)


def localizar_gold():

    arquivos = [
        "features_longitudinais.parquet",
        "alvos_longitudinais.parquet",
        "09_auditoria_vazamento.json",
    ]

    raizes = [
        Path.cwd(),
        *[Path(p) for p in sys.path if p],
    ]

    for raiz in raizes:

        candidatos = [
            raiz / "data" / "gold"
            / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz / "gold"
            / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz / "fluxo_educacao_superior"
            / "modelagem_longitudinal",

            raiz / "modelagem_longitudinal",

            raiz,
        ]

        for candidato in candidatos:

            if all(
                (candidato / arq).is_file()
                for arq in arquivos
            ):
                return candidato

    raise FileNotFoundError(
        "Gold longitudinal nao localizada."
    )


def nome_modelo(nome):

    nome = str(nome).lower()

    if "baseline" in nome:
        return "Baseline"

    if "ridge" in nome:
        return "Ridge"

    if "hibrido_h4" in nome:
        return "Híbrido H4*"

    if "hibrido_h5" in nome:
        return "Híbrido H5*"

    if "binomial" in nome:
        return "Binomial"

    if "catboost" in nome:
        return "CatBoost"

    if "arvore" in nome:
        return "Árvore"

    return nome


# ============================================================
# CARREGAMENTO DOS RESULTADOS
# ============================================================

log("=" * 80)
log("FIGURAS DO RELATORIO PARCIAL — ENTREGA 6")
log("=" * 80)

GOLD = localizar_gold()

log(f"Gold: {GOLD.resolve()}")
log(f"Saida: {OUT.resolve()}")

features = pl.scan_parquet(
    GOLD / "features_longitudinais.parquet"
)

alvos = pl.scan_parquet(
    GOLD / "alvos_longitudinais.parquet"
)

contrato = json.loads(
    (GOLD / "09_auditoria_vazamento.json")
    .read_text(encoding="utf-8")
)

exigir(
    contrato["status"] == "APROVADO",
    "Contrato longitudinal nao aprovado.",
)

comparacao = ler_csv(
    DIR_27 / "08_comparacao_modelos_2024.csv"
)

comparacao["nome"] = (
    comparacao["modelo"].map(nome_modelo)
)

equidade = ler_csv(
    DIR_27 / "11_erros_equidade_grupos_2024.csv"
)

equidade["nome"] = (
    equidade["modelo"].map(nome_modelo)
)

operacao = ler_csv(
    DIR_27 / "16_cenarios_operacionais_top_k_2024.csv"
)

operacao["nome"] = (
    operacao["modelo"].map(nome_modelo)
)

ranking_25 = ler_csv(
    DIR_25 / "05_ablacao_ranking.csv"
)

ranking_26 = ler_csv(
    DIR_26 / "05_ablacao_ranking.csv"
)

ranking_24 = ler_csv(
    DIR_24 / "05_ablacao_ranking.csv"
)

# Ridge nao foi recuperado automaticamente pelo 27.
# As metricas abaixo foram registradas na execucao do 24.
# Nao sao usadas nos diagnosticos de equidade ou calibracao.

if "Ridge" not in comparacao["nome"].values:

    comparacao = pd.concat([
        comparacao,
        pd.DataFrame([{
            "nome": "Ridge",
            "modelo": "ridge_m7_24",
            "n": 190488,
            "mae": 2.143430,
            "rmse": 4.750548,
            "r2": 0.286267,
        }]),
    ], ignore_index=True)

comparacao["ordem"] = comparacao["nome"].map({
    nome: i
    for i, nome in enumerate(MODELOS_ORDEM)
})

comparacao = (
    comparacao
    .dropna(subset=["ordem"])
    .sort_values("ordem")
    .reset_index(drop=True)
)

exigir(
    not comparacao["nome"].duplicated().any(),
    "Mais de uma configuracao por familia na comparacao.",
)

exigir(
    (comparacao["n"] == 190488).all(),
    "Amostras retrospectivas divergentes.",
)

# ============================================================
# BASE DE AVALIACAO 2024
# ============================================================

log("Carregando base de avaliacao de 2024...")

base_2024 = (
    features.select([
        *KEYS,
        "idade_coorte",
        "QT_INGRESSANTE",
        "QT_PERMANENCIA",
        "exposicao",
        "hist_ies_curso_idade_risco",
    ])
    .join(
        alvos.filter(
            pl.col("ANO_ALVO") == 2024
        ).select([
            *KEYS,
            "ANO_ALVO",
            TARGET,
            TARGET_D,
        ]),
        on=KEYS,
        how="inner",
        validate="1:1",
    )
    .collect()
    .sort(KEYS)
)

exigir(
    base_2024.height == 190488,
    "Amostra 2024 divergente.",
)

y = arr(base_2024, TARGET)
d = arr(base_2024, TARGET_D)
p = arr(base_2024, "QT_PERMANENCIA")
e = arr(base_2024, "exposicao")

ativos = p > 0

q_hist = arr(
    base_2024,
    "hist_ies_curso_idade_risco",
)

exigir(
    np.isfinite(q_hist[ativos]).all(),
    "Risco historico ausente em 2024.",
)

q_hist[~ativos] = 0

previsoes = {
    "Baseline": e * q_hist,
}

# Recupera os finalistas de arvore e CatBoost
# diretamente do manifesto do script 27.

finalistas = json.loads(
    (DIR_27 / "03_finalistas_congelados.json")
    .read_text(encoding="utf-8")
)

arquivos_predicao = {
    "Binomial":
        DIR_25 / "previsoes"
        / "M7_binomial_l2_d34604c6af27.parquet",

    "Híbrido H4*":
        DIR_26 / "previsoes"
        / "H4_hibrido_a6c07162a03f.parquet",

    "Híbrido H5*":
        DIR_26 / "previsoes"
        / "H5_hibrido_70275adbc9c0.parquet",
}

for cfg in finalistas:

    nome = nome_modelo(cfg["familia"])

    arquivos_predicao[nome] = (
        DIR_27 / "previsoes"
        / f"{cfg['id_config']}.parquet"
    )


def carregar_predicao(caminho):

    anterior = pl.read_parquet(caminho)

    exigir(
        "tada_prevista" in anterior.columns,
        f"Coluna de previsao ausente: {caminho}",
    )

    exigir(
        anterior.height == base_2024.height,
        f"Dimensao divergente: {caminho}",
    )

    exigir(
        anterior.select(
            pl.struct(KEYS).n_unique()
        ).item() == anterior.height,
        f"Duplicatas: {caminho}",
    )

    colunas = [*KEYS, "tada_prevista"]

    if TARGET in anterior.columns:

        anterior = anterior.rename({
            TARGET: "alvo_anterior",
        })

        colunas.append("alvo_anterior")

    alinhado = (
        base_2024.select([*KEYS, TARGET])
        .join(
            anterior.select(colunas),
            on=KEYS,
            how="inner",
            validate="1:1",
        )
        .sort(KEYS)
    )

    exigir(
        alinhado.height == base_2024.height,
        f"Falha no alinhamento: {caminho}",
    )

    if "alvo_anterior" in alinhado.columns:

        exigir(
            np.allclose(
                arr(alinhado, TARGET),
                arr(alinhado, "alvo_anterior"),
                atol=1e-8,
                rtol=0,
            ),
            f"Alvos divergentes: {caminho}",
        )

    pred = arr(alinhado, "tada_prevista")

    exigir(
        np.isfinite(pred).all(),
        f"Previsoes invalidas: {caminho}",
    )

    exigir(
        (
            (pred >= -1e-8)
            & (pred <= e + 1e-8)
        ).all(),
        f"Violacao da exposicao: {caminho}",
    )

    exigir(
        np.allclose(
            pred[~ativos], 0,
            atol=1e-8,
            rtol=0,
        ),
        f"Violacao de zero estrutural: {caminho}",
    )

    return pred


for nome, caminho in arquivos_predicao.items():

    if not caminho.is_file():

        log(f"AVISO | Previsao ausente: {caminho}")
        continue

    previsoes[nome] = carregar_predicao(caminho)

    log(f"Previsoes auditadas | {nome}")

exigir(
    "CatBoost" in previsoes,
    "Previsoes do CatBoost nao encontradas.",
)

exigir(
    "Árvore" in previsoes,
    "Previsoes da arvore nao encontradas.",
)

# Confere se a metrica recalculada coincide
# com a metrica consolidada.

for nome, pred in previsoes.items():

    linha = comparacao.loc[
        comparacao["nome"] == nome
    ]

    if len(linha) == 1:

        mae = np.mean(np.abs(pred - y))

        exigir(
            abs(mae - linha["mae"].iloc[0]) < 1e-5,
            f"MAE divergente: {nome}",
        )

log("Auditoria das previsoes concluida.")


# ============================================================
# FIGURA 01
# DINAMICA LONGITUDINAL
# ============================================================

log("Figura 01 | Dinamica longitudinal")

dinamica = (
    features.select([
        *KEYS,
        "idade_coorte",
        "QT_PERMANENCIA",
        "exposicao",
    ])
    .join(
        alvos.select([
            *KEYS,
            TARGET,
        ]),
        on=KEYS,
        how="inner",
        validate="1:1",
    )
    .group_by("idade_coorte")
    .agg([
        pl.len().alias("n"),

        pl.col(TARGET)
        .mean()
        .alias("tada_media"),

        (
            100
            * (pl.col("QT_PERMANENCIA") == 0)
            .mean()
        )
        .alias("pct_zero_estrutural"),

        (
            100
            * (pl.col(TARGET) == 0)
            .mean()
        )
        .alias("pct_zero_observado"),

        pl.col("exposicao")
        .mean()
        .alias("exposicao_media"),
    ])
    .sort("idade_coorte")
    .collect()
    .to_pandas()
)

fig, axs = plt.subplots(
    1, 2,
    figsize=(10.0, 3.3),
    constrained_layout=True,
)

x = dinamica["idade_coorte"]

ax = axs[0]

ax.plot(
    x,
    dinamica["tada_media"],
    color=NAVY,
    marker="o",
    markersize=4,
    linewidth=1.8,
)

ax.fill_between(
    x,
    dinamica["tada_media"],
    color=NAVY,
    alpha=0.09,
)

for xi, yi in zip(
    x,
    dinamica["tada_media"],
):

    ax.annotate(
        fmt(yi, 1),
        (xi, yi),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        fontsize=7,
    )

titulo_painel(
    ax, "A",
    "Desistência anual média",
)

ax.set_xlabel("Idade da coorte na origem (anos)")
ax.set_ylabel("TADA futura média (%)")
ax.set_xticks(x)
ax.set_ylim(
    0,
    dinamica["tada_media"].max() * 1.22,
)

ax.yaxis.set_major_formatter(decimal_axis())
grade(ax)

ax = axs[1]

ax.plot(
    x,
    dinamica["pct_zero_observado"],
    color=SLATE,
    linestyle="--",
    marker="o",
    markersize=3,
    label="Zeros observados",
)

ax.plot(
    x,
    dinamica["pct_zero_estrutural"],
    color=TEAL,
    marker="o",
    markersize=4,
    linewidth=1.8,
    label="Zeros estruturais",
)

ax.fill_between(
    x,
    dinamica["pct_zero_estrutural"],
    color=TEAL,
    alpha=0.10,
)

titulo_painel(
    ax, "B",
    "Composição dos zeros",
)

ax.set_xlabel("Idade da coorte na origem (anos)")
ax.set_ylabel("Participação nas trajetórias (%)")
ax.set_xticks(x)
ax.set_ylim(0, 105)
ax.legend(loc="best")
grade(ax)

salvar(
    fig,
    "fig_01_dinamica_longitudinal",
    "Dinâmica longitudinal da desistência",
)

# ============================================================
# FIGURA 02
# VALIDACAO TEMPORAL EXPANSIVA
# ============================================================

log("Figura 02 | Validacao temporal")

particoes = pd.DataFrame(
    contrato["particoes"]
)

particoes = particoes.loc[
    particoes["ano_alvo"].isin(
        [2020, 2021, 2022, 2023, 2024]
    )
].sort_values("ano_alvo")

fig, ax = plt.subplots(
    figsize=(10.2, 3.1),
    constrained_layout=True,
)

anos = ["≤ 2019", "2020", "2021",
        "2022", "2023", "2024"]

for i, row in enumerate(
    particoes.itertuples(index=False)
):

    ano = row.ano_alvo

    limite = ano - 2019

    for j in range(6):

        if j < limite:
            cor = NAVY

        elif j == limite:
            cor = OCHRE if ano == 2024 else TEAL

        else:
            cor = LIGHT

        ax.add_patch(
            Rectangle(
                (j - 0.46, i - 0.36),
                0.92,
                0.72,
                facecolor=cor,
                edgecolor="none",
            )
        )

    ax.text(
        5.70,
        i,
        fmt(row.n_treino, 0),
        ha="left",
        va="center",
        fontsize=8,
    )

    ax.text(
        7.20,
        i,
        fmt(row.n_avaliacao, 0),
        ha="left",
        va="center",
        fontsize=8,
    )

ax.text(
    5.70, -0.78,
    "N treino",
    fontsize=8,
    fontweight="bold",
)

ax.text(
    7.20, -0.78,
    "N avaliação",
    fontsize=8,
    fontweight="bold",
)

ax.set_xticks(range(6))
ax.set_xticklabels(anos)
ax.xaxis.tick_top()

ax.set_yticks(range(5))
ax.set_yticklabels([
    "Validação 1",
    "Validação 2",
    "Validação 3",
    "Validação 4",
    "Retrospectivo",
])

ax.set_xlim(-0.6, 8.65)
ax.set_ylim(4.6, -1.0)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(length=0)

ax.legend(
    handles=[
        Patch(color=NAVY, label="Treinamento"),
        Patch(color=TEAL, label="Validação"),
        Patch(color=OCHRE, label="Retrospectivo"),
        Patch(color=LIGHT, label="Não utilizado"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.21),
    ncol=4,
)

salvar(
    fig,
    "fig_02_validacao_temporal",
    "Protocolo de validação temporal expansiva",
)


# ============================================================
# FIGURA 03
# COMPARACAO RETROSPECTIVA
# ============================================================

log("Figura 03 | Comparacao dos modelos")

fig, axs = plt.subplots(
    1, 3,
    figsize=(11.0, 3.8),
    sharey=True,
    constrained_layout=True,
)

nomes = comparacao["nome"].tolist()
pos = np.arange(len(nomes))

cores = [
    CORES_MODELOS.get(n, SLATE)
    for n in nomes
]

metricas = [
    ("mae", "A", "MAE (p.p.)", False),
    ("rmse", "B", "RMSE (p.p.)", False),
    ("r2", "C", "$R^2$", True),
]

for ax, (col, letra, titulo, maior) in zip(
    axs, metricas
):

    valores = comparacao[col].to_numpy()

    bars = ax.barh(
        pos,
        valores,
        color=cores,
        height=0.58,
    )

    melhor = (
        np.nanargmax(valores)
        if maior
        else np.nanargmin(valores)
    )

    bars[melhor].set_edgecolor(INK)
    bars[melhor].set_linewidth(1.3)

    for j, v in enumerate(valores):

        ax.text(
            v + np.nanmax(valores) * 0.025,
            j,
            fmt(v, 3),
            va="center",
            fontsize=8,
            fontweight=(
                "bold"
                if j == melhor
                else "normal"
            ),
        )

    titulo_painel(ax, letra, titulo)

    ax.set_xlim(
        0,
        np.nanmax(valores) * 1.22,
    )

    ax.xaxis.set_major_formatter(
        decimal_axis(2 if col == "r2" else 1)
    )

    grade(ax, "x")

    ax.set_yticks(pos)
    ax.set_yticklabels(nomes)

axs[0].invert_yaxis()

fig.text(
    0.5, -0.04,
    "* Híbridos preliminares. Ridge: métricas "
    "registradas no script 24.",
    ha="center",
    fontsize=7,
    color=SLATE,
)

salvar(
    fig,
    "fig_03_comparacao_modelos",
    "Desempenho retrospectivo — ano-alvo 2024",
)


# ============================================================
# FIGURA 04
# ANALISE DE ABLACAO
# ============================================================

log("Figura 04 | Analise de ablacao")

BASELINE_VALIDACAO = 3.564263690214786


def filtrar_elegiveis(df):

    df = df.copy()

    if "elegivel_todos" in df.columns:

        flag = (
            df["elegivel_todos"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        df = df.loc[flag].copy()

    if "n_validacoes" in df.columns:

        df = df.loc[
            df["n_validacoes"] == 4
        ].copy()

    return df


def coluna_existente(df, alternativas):

    for col in alternativas:

        if col in df.columns:
            return col

    return None


def preparar_ablacao(df, ordem):

    df = filtrar_elegiveis(df)

    spec_col = coluna_existente(df, [
        "especificacao",
        "spec",
        "modelo_features",
    ])

    mae_col = coluna_existente(df, [
        "mae_medio",
        "mae_media",
        "mean_mae",
        "mae_mean",
    ])

    if spec_col is None or mae_col is None:

        raise ValueError(
            "Colunas de ablacao nao reconhecidas: "
            + str(df.columns.tolist())
        )

    df = df.rename(columns={
        spec_col: "spec_plot",
        mae_col: "mae_plot",
    })

    df = df.loc[
        df["spec_plot"].isin(ordem)
    ].copy()

    df["ordem"] = df["spec_plot"].map({
        nome: i
        for i, nome in enumerate(ordem)
    })

    df = (
        df.sort_values("mae_plot")
        .drop_duplicates("spec_plot")
        .sort_values("ordem")
    )

    exigir(
        len(df) > 0,
        "Ablacao sem configuracoes elegiveis.",
    )

    return df


# Ridge: compara apenas a familia Ridge.
# Procura o identificador do algoritmo entre
# os campos conhecidos do ranking do script 24.

df_ridge = ranking_24.copy()

col_algoritmo = coluna_existente(df_ridge, [
    "algoritmo",
    "familia",
    "modelo",
    "estimador",
])

if col_algoritmo is not None:

    df_ridge = df_ridge.loc[
        df_ridge[col_algoritmo]
        .astype(str)
        .str.contains(
            "ridge",
            case=False,
            na=False,
        )
    ].copy()

else:

    # Alternativa para rankings com identificacao
    # composta do modelo.

    col_id = coluna_existente(df_ridge, [
        "modelo_id",
        "id_modelo",
        "id_config",
    ])

    if col_id is not None:

        df_ridge = df_ridge.loc[
            df_ridge[col_id]
            .astype(str)
            .str.contains(
                "ridge",
                case=False,
                na=False,
            )
        ].copy()

    else:

        log(
            "AVISO | Estrutura do ranking Ridge "
            "nao reconhecida. Usando os tres "
            "resultados M7-M9 ja verificados."
        )

        df_ridge = pd.DataFrame({
            "especificacao": ["M7", "M8", "M9"],
            "mae_medio": [
                3.638464,
                3.625112,
                3.624371,
            ],
        })

# Mantem a comparacao na variante restrita
# pela exposicao, quando identificada.

col_variante = coluna_existente(df_ridge, [
    "variante",
    "variante_previsao",
    "tipo_previsao",
])

if col_variante is not None:

    mask = (
        df_ridge[col_variante]
        .astype(str)
        .str.contains(
            "limitad",
            case=False,
            na=False,
        )
    )

    if mask.any():
        df_ridge = df_ridge.loc[mask].copy()

ab_ridge = preparar_ablacao(
    df_ridge,
    [f"M{i}" for i in range(10)],
)

ab_binomial = preparar_ablacao(
    ranking_25,
    ["M0", "M2", "M4", "M7", "M8", "M9"],
)

ab_hibrido = preparar_ablacao(
    ranking_26,
    ["H0", "H1", "H2", "H3", "H4", "H5"],
)

fig, axs = plt.subplots(
    1, 3,
    figsize=(11.0, 3.3),
    constrained_layout=True,
)

conjuntos = [
    (ab_ridge, "A", "Ridge", NAVY),
    (ab_binomial, "B", "Binomial", TEAL),
    (ab_hibrido, "C", "Híbrido*", SLATE),
]

lim_inf = min(
    BASELINE_VALIDACAO,
    *[
        df["mae_plot"].min()
        for df, _, _, _ in conjuntos
    ],
)

lim_sup = max(
    BASELINE_VALIDACAO,
    *[
        df["mae_plot"].max()
        for df, _, _, _ in conjuntos
    ],
)

for ax, (df, letra, titulo, cor) in zip(
    axs, conjuntos
):

    ax.plot(
        df["spec_plot"],
        df["mae_plot"],
        marker="o",
        linewidth=1.6,
        markersize=4,
        color=cor,
    )

    ax.axhline(
        BASELINE_VALIDACAO,
        color=OCHRE,
        linestyle="--",
        linewidth=1.2,
    )

    titulo_painel(ax, letra, titulo)

    ax.set_xlabel("Especificação")

    ax.set_ylim(
        lim_inf - 0.05,
        lim_sup + 0.10,
    )

    ax.yaxis.set_major_formatter(
        decimal_axis(2)
    )

    ax.tick_params(
        axis="x",
        labelrotation=45,
    )

    grade(ax)

axs[0].set_ylabel(
    "MAE médio das validações (p.p.)"
)

fig.legend(
    handles=[
        Line2D(
            [0], [0],
            color=OCHRE,
            linestyle="--",
            label="Baseline histórico",
        )
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.11),
)

fig.text(
    0.5, -0.18,
    "Melhor configuração elegível por especificação. "
    "* Híbrido preliminar.",
    ha="center",
    fontsize=7,
    color=SLATE,
)

salvar(
    fig,
    "fig_04_ablacao_features",
    "Análise de ablação dos conjuntos de variáveis",
)


# ============================================================
# FIGURA 05
# ERROS E EQUIDADE
# ============================================================

log("Figura 05 | Erros e equidade")

fig, axs = plt.subplots(
    2, 2,
    figsize=(10.0, 6.5),
    constrained_layout=True,
)

pred_cb = previsoes["CatBoost"]

# ------------------------------------------------------------
# A. Observado versus previsto
# ------------------------------------------------------------

ax = axs[0, 0]

# Exclui zeros estruturais da visualizacao
# para evitar concentracao artificial na origem.

hb = ax.hexbin(
    y[ativos],
    pred_cb[ativos],
    gridsize=40,
    mincnt=1,
    bins="log",
    cmap="Blues",
    linewidths=0,
    extent=(0, 100, 0, 100),
)

ax.plot(
    [0, 100],
    [0, 100],
    color=OCHRE,
    linestyle="--",
    linewidth=1.2,
)

ax.set_xlim(0, 100)
ax.set_ylim(0, 100)

ax.set_xlabel("TADA observada (%)")
ax.set_ylabel("TADA prevista (%)")

titulo_painel(
    ax, "A",
    "Observado versus previsto",
)

cb = fig.colorbar(
    hb,
    ax=ax,
    fraction=0.045,
    pad=0.02,
)

cb.set_label("Frequência")

# ------------------------------------------------------------
# B. Distribuicao dos erros
# ------------------------------------------------------------

ax = axs[0, 1]

bins = np.linspace(-100, 100, 101)

for nome in ["Baseline", "CatBoost"]:

    erro = previsoes[nome][ativos] - y[ativos]

    ax.hist(
        erro,
        bins=bins,
        histtype="step",
        density=True,
        linewidth=1.5,
        color=CORES_MODELOS[nome],
        label=nome,
    )

ax.axvline(
    0,
    color=OCHRE,
    linestyle="--",
    linewidth=1,
)

ax.set_xlim(-50, 50)
ax.set_xlabel("Erro: previsto − observado (p.p.)")
ax.set_ylabel("Densidade")
ax.legend()

titulo_painel(
    ax, "B",
    "Distribuição dos erros",
)

# ------------------------------------------------------------
# C e D. Equidade entre grupos
# ------------------------------------------------------------

ROTULOS_MODALIDADE = {
    "1": "Presencial",
    "2": "EaD",
    "1.0": "Presencial",
    "2.0": "EaD",
    "__AUSENTE__": "Ausente",
}

ROTULOS_REGIAO = {
    "1": "Norte",
    "2": "Nordeste",
    "3": "Sudeste",
    "4": "Sul",
    "5": "Centro-Oeste",
    "1.0": "Norte",
    "2.0": "Nordeste",
    "3.0": "Sudeste",
    "4.0": "Sul",
    "5.0": "Centro-Oeste",
    "__AUSENTE__": "Ausente",
}


def painel_equidade(
    ax,
    dimensao,
    rotulos,
    letra,
    titulo,
):

    df = equidade.loc[
        (equidade["dimensao"] == dimensao)
        & equidade["nome"].isin([
            "Baseline",
            "CatBoost",
        ])
    ].copy()

    df["grupo"] = df["grupo"].astype(str)

    df["rotulo"] = df["grupo"].map(
        lambda g: rotulos.get(g, g)
    )

    # Compara grupos presentes nos dois modelos.
    # O erro entre expostos reduz o efeito da
    # diferente participacao dos zeros estruturais.

    tabela = df.pivot(
        index="rotulo",
        columns="nome",
        values="mae_expostos",
    ).dropna()

    contagens = (
        df.loc[df["nome"] == "CatBoost"]
        .set_index("rotulo")["n_expostos"]
    )

    tabela = tabela.loc[
        tabela.index.map(
            lambda g: contagens.get(g, 0) >= 30
        )
    ]

    tabela = tabela.sort_values("CatBoost")

    pos = np.arange(len(tabela))

    ax.barh(
        pos - 0.18,
        tabela["Baseline"],
        height=0.32,
        color=GRAY,
        label="Baseline",
    )

    ax.barh(
        pos + 0.18,
        tabela["CatBoost"],
        height=0.32,
        color=NAVY,
        label="CatBoost",
    )

    ax.set_yticks(pos)

    ax.set_yticklabels([
        f"{g} (n={fmt(contagens[g], 0)})"
        for g in tabela.index
    ])

    ax.set_xlabel(
        "MAE entre trajetórias expostas (p.p.)"
    )

    ax.xaxis.set_major_formatter(
        decimal_axis(1)
    )

    titulo_painel(ax, letra, titulo)

    grade(ax, "x")
    ax.legend(loc="best")


painel_equidade(
    axs[1, 0],
    "TP_MODALIDADE_ENSINO",
    ROTULOS_MODALIDADE,
    "C",
    "Erros por modalidade",
)

painel_equidade(
    axs[1, 1],
    "CO_REGIAO",
    ROTULOS_REGIAO,
    "D",
    "Erros por região",
)

fig.text(
    0.5, -0.03,
    "Ano-alvo 2024. Painéis A–B: trajetórias expostas. "
    "Painel B exibido no intervalo de −50 a +50 p.p.",
    ha="center",
    fontsize=7,
    color=SLATE,
)

salvar(
    fig,
    "fig_05_erros_equidade",
    "Diagnóstico dos erros e diferenças entre grupos",
)


# ============================================================
# FIGURA 06
# CALIBRACAO E OPERACAO
# ============================================================

log("Figura 06 | Calibracao e operacao")

fig, axs = plt.subplots(
    1, 3,
    figsize=(11.5, 3.8),
    constrained_layout=True,
)

# ------------------------------------------------------------
# A. Quantidade agregada de desistentes
# ------------------------------------------------------------

ax = axs[0]

cal = comparacao.dropna(
    subset=["desistentes_previstos"]
).copy()

cal = cal.sort_values(
    "desistentes_previstos"
)

nomes_cal = [
    "Observado",
    *cal["nome"].tolist(),
]

valores_cal = [
    float(d.sum()),
    *cal["desistentes_previstos"].tolist(),
]

cores_cal = [
    TEAL,
    *[
        CORES_MODELOS.get(n, SLATE)
        for n in cal["nome"]
    ],
]

pos = np.arange(len(nomes_cal))

ax.barh(
    pos,
    np.array(valores_cal) / 1000,
    color=cores_cal,
    height=0.60,
)

ax.set_yticks(pos)
ax.set_yticklabels(nomes_cal)

for i, v in enumerate(valores_cal):

    ax.text(
        v / 1000 + 7,
        i,
        fmt(v / 1000, 0),
        fontsize=7,
        va="center",
    )

ax.set_xlim(
    0,
    max(valores_cal) / 1000 * 1.22,
)

ax.invert_yaxis()

ax.set_xlabel("Desistentes (milhares)")
titulo_painel(ax, "A", "Calibração agregada")
grade(ax, "x")

# ------------------------------------------------------------
# B. Calibracao do risco
# ------------------------------------------------------------

ax = axs[1]

ax.plot(
    [0, 1],
    [0, 1],
    color=SLATE,
    linestyle="--",
    linewidth=1,
    label="Calibração ideal",
)

bordas = np.linspace(0, 1, 11)

for nome in [
    "Baseline",
    "Árvore",
    "CatBoost",
]:

    pred = previsoes[nome]

    qa = np.divide(
        pred[ativos],
        e[ativos],
        out=np.zeros(
            ativos.sum(),
            dtype=float,
        ),
        where=e[ativos] > 0,
    )

    qa = np.clip(qa, 0, 1)

    pa = p[ativos]
    da = d[ativos]

    classes = np.digitize(
        qa,
        bordas[1:-1],
    )

    pontos_x = []
    pontos_y = []

    for classe in range(10):

        mask = classes == classe

        if mask.sum() < 30:
            continue

        total_p = pa[mask].sum()

        if total_p <= 0:
            continue

        pontos_x.append(
            np.average(
                qa[mask],
                weights=pa[mask],
            )
        )

        pontos_y.append(
            da[mask].sum() / total_p
        )

    ax.plot(
        pontos_x,
        pontos_y,
        color=CORES_MODELOS[nome],
        marker="o",
        markersize=3,
        linewidth=1.3,
        label=nome,
    )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.xaxis.set_major_formatter(
    decimal_axis(1)
)

ax.yaxis.set_major_formatter(
    decimal_axis(1)
)

ax.set_xlabel("Risco previsto")
ax.set_ylabel("Frequência observada")
ax.legend(fontsize=6.5)

titulo_painel(ax, "B", "Calibração do risco")
grade(ax)

# ------------------------------------------------------------
# C. Capacidade de triagem
# ------------------------------------------------------------

ax = axs[2]

ops = operacao.loc[
    operacao["nome"].isin([
        "Baseline",
        "Árvore",
        "CatBoost",
    ])
].copy()

for nome, df in ops.groupby("nome"):

    df = df.sort_values(
        "fracao_capacidade"
    )

    ax.plot(
        100 * df["fracao_capacidade"],
        df["pct_desistentes_observados"],
        marker="o",
        markersize=4,
        linewidth=1.5,
        color=CORES_MODELOS[nome],
        label=nome,
    )

ax.set_xticks([1, 5, 10])
ax.set_xlabel("Capacidade de triagem (%)")

ax.set_ylabel(
    "Desistentes em trajetórias priorizadas (%)"
)

ax.set_ylim(bottom=0)

ax.yaxis.set_major_formatter(
    decimal_axis(1)
)

titulo_painel(ax, "C", "Cenários operacionais")

ax.legend(fontsize=7)
grade(ax)

fig.text(
    0.5, -0.06,
    "* Híbridos preliminares. Calibração ponderada "
    "pela exposição. Capacidade ilustrativa, não validada.",
    ha="center",
    fontsize=7,
    color=SLATE,
)

salvar(
    fig,
    "fig_06_calibracao_operacao",
    "Calibração e capacidade operacional",
)


# ============================================================
# FIGURA 07
# WIREFRAME DO MVP
# ============================================================

log("Figura 07 | Wireframe")

fig, ax = plt.subplots(
    figsize=(10.5, 5.0),
    constrained_layout=True,
)

ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")


def caixa(
    x, y, w, h,
    face=WHITE,
    borda="#CCD8E0",
    radius=1.0,
):

    patch = FancyBboxPatch(
        (x, y),
        w, h,
        boxstyle=(
            f"round,pad=0.15,"
            f"rounding_size={radius}"
        ),
        facecolor=face,
        edgecolor=borda,
        linewidth=0.8,
    )

    ax.add_patch(patch)

    return patch


def txt(
    x, y, texto,
    tamanho=8,
    cor=INK,
    peso="normal",
    ha="left",
):

    ax.text(
        x, y,
        texto,
        fontsize=tamanho,
        color=cor,
        fontweight=peso,
        ha=ha,
        va="center",
    )


caixa(
    0.5, 0.5, 99, 59,
    face="#F5F7FA",
)

# Cabecalho

caixa(
    1.5, 51, 97, 7,
    face=NAVY,
    borda=NAVY,
)

txt(
    4, 55,
    "Monitor de Trajetórias Acadêmicas",
    14, WHITE, "bold",
)

txt(
    4, 52.7,
    "Apoio à priorização de cursos e coortes",
    7.5, WHITE,
)

txt(
    95, 55,
    "Equipe C | MVP",
    8, WHITE, ha="right",
)

# Barra lateral

caixa(2, 4, 22, 45)

txt(
    4, 46.5,
    "FILTROS",
    9, NAVY, "bold",
)

filtros = [
    "Instituição",
    "Curso",
    "Coorte de ingresso",
    "Modalidade",
    "Ano de previsão",
]

for i, filtro in enumerate(filtros):

    yy = 42 - i * 6

    txt(4, yy, filtro, 7)

    caixa(
        4, yy - 4,
        18, 3,
        face=LIGHT,
    )

    txt(5, yy - 2.5, "Selecionar", 7)

    txt(
        21, yy - 2.5,
        "▼", 6,
        SLATE,
        ha="right",
    )

caixa(
    4, 5.5, 18, 5,
    face=TEAL,
    borda=TEAL,
)

txt(
    13, 8,
    "Aplicar filtros",
    8, WHITE,
    "bold",
    ha="center",
)

# Indicadores superiores

indicadores = [
    "Trajetórias",
    "TADA prevista",
    "Desistentes previstos",
]

for i, indicador in enumerate(indicadores):

    xx = 27 + i * 23.5

    caixa(xx, 38, 22, 11)

    txt(
        xx + 2, 46,
        indicador,
        7.5, SLATE,
    )

    txt(
        xx + 2, 41,
        "—",
        18, NAVY,
        "bold",
    )

# Tabela de priorizacao

caixa(27, 12, 69, 23)

txt(
    29, 32.5,
    "Trajetórias prioritárias para investigação",
    9, NAVY, "bold",
)

txt(
    29, 29.5,
    "Capacidade: k trajetórias por período",
    7, SLATE,
)

ax.add_patch(
    Rectangle(
        (28.5, 24.5),
        66, 3.3,
        facecolor=LIGHT,
        edgecolor="none",
    )
)

cabecalhos = [
    (30, "Curso"),
    (44, "Coorte"),
    (56, "TADA"),
    (68, "Desistentes"),
    (84, "Prioridade"),
]

for xx, texto in cabecalhos:

    txt(
        xx, 26.2,
        texto,
        7, NAVY,
        "bold",
    )

for i in range(3):

    yy = 22.3 - i * 3.6

    txt(30, yy, f"Curso {chr(65+i)}", 7)
    txt(44, yy, "—", 7)
    txt(56, yy, "—", 7)
    txt(68, yy, "—", 7)
    txt(84, yy, "—", 7)

    ax.plot(
        [29, 94],
        [yy - 1.5, yy - 1.5],
        color="#DDE5EB",
        linewidth=0.6,
    )

# Avisos operacionais

caixa(
    27, 4, 69, 5.5,
    face=LIGHT,
)

txt(
    29, 7.5,
    "Uso previsto: triagem e investigação pelas coordenações.",
    7.3, NAVY,
)

txt(
    29, 5.3,
    "Não realiza decisões individuais nem estima efeitos de intervenção.",
    7, SLATE,
)

salvar(
    fig,
    "fig_07_wireframe_mvp",
    "Proposta de interface do produto",
)


# ============================================================
# RESUMO FINAL
# ============================================================

log("")
log("=" * 80)
log("FIGURAS CONCLUIDAS")
log("=" * 80)

for arquivo in sorted(OUT.rglob("*.pdf")):
    log(str(arquivo.relative_to(OUT)))

log("")
log("Diretorio de saida:")
log(str(OUT.resolve()))

log("")
log("Dinamica longitudinal calculada:")

print(
    dinamica.to_string(index=False)
)

log("")
log("Comparacao retrospectiva:")

print(
    comparacao[[
        "nome",
        "mae",
        "rmse",
        "r2",
    ]].to_string(index=False)
)