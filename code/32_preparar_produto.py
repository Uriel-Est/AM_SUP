# ============================================================
# 32 — PREPARACAO DOS DADOS DO PRODUTO
# AM_SUP | Equipe C | UFPB
# ============================================================

from __future__ import annotations

import gc
import json
import logging
import sys
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

from catboost import Pool


# ============================================================
# 00. CONFIGURACOES
# ============================================================

VERSAO = "32_v2"

REPORTS_DIR = None

THREADS = 6
CHUNK_SIZE = 4096
TOP_SHAP = 5

TOL_PREVISAO = 1e-6
TOL_SHAP = 1e-5

LIMITE_WEB_MIB = 90

KEYS = [
    "CO_IES",
    "CO_CURSO",
    "NU_ANO_INGRESSO",
    "ANO_ORIGEM",
]

DIMENSOES = [
    "CO_REGIAO",
    "CO_UF",
    "CO_MUNICIPIO",
    "CO_CINE_AREA_GERAL",
    "CO_CINE_ROTULO",
    "TP_MODALIDADE_ENSINO",
    "TP_CATEGORIA_ADMINISTRATIVA",
    "TP_ORGANIZACAO_ACADEMICA",
    "TP_GRAU_ACADEMICO",
]

PROIBIDAS = [
    "TADA_FUTURA",
    "QT_DESISTENCIA_FUTURO",
    "RISCO_DESISTENCIA_FUTURO",
    "TADA_RECONSTRUIDA_FUTURA",
    "FLAG_TADA_ACIMA_EXPOSICAO",
]

LOG = logging.getLogger("32_produto")


# ============================================================
# 01. UTILITARIOS
# ============================================================

def exigir(condicao, mensagem):

    if not bool(condicao):
        raise ValueError(mensagem)


def ler_json(caminho):

    with caminho.open(
        "r",
        encoding="utf-8-sig",
    ) as f:

        return json.load(f)


def salvar_json(obj, caminho, compacto=False):

    tmp = caminho.with_suffix(
        caminho.suffix + ".tmp"
    )

    parametros = {
        "ensure_ascii": False,
        "allow_nan": False,
    }

    if compacto:
        parametros["separators"] = (",", ":")
    else:
        parametros["indent"] = 2

    with tmp.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            **parametros,
        )

    tmp.replace(caminho)


def salvar_parquet(df, caminho):

    tmp = caminho.with_suffix(".tmp.parquet")

    df.write_parquet(
        tmp,
        compression="zstd",
    )

    tmp.replace(caminho)


def sha256(caminho):

    h = hashlib.sha256()

    with caminho.open("rb") as f:

        for bloco in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            h.update(bloco)

    return h.hexdigest()


def arr(df, coluna):

    return (
        df[coluna]
        .cast(pl.Float64)
        .to_numpy()
    )


def localizar_reports():

    candidatos = []

    if REPORTS_DIR is not None:

        candidatos.append(
            Path(REPORTS_DIR)
        )

    raizes = [
        Path.cwd(),
        Path.home(),
    ]

    raizes.extend(
        Path(p)
        for p in sys.path
        if p
    )

    for raiz in raizes:

        candidatos.extend([
            raiz / "reports",
            raiz,
        ])

    for pasta in candidatos:

        contrato = (
            pasta
            / "consolidacao_final"
            / "19_contrato_mvp.json"
        )

        if contrato.is_file():

            return pasta.resolve()

    raise FileNotFoundError(
        "Diretorio reports nao localizado."
    )


def configurar_log(out):

    LOG.setLevel(logging.INFO)
    LOG.propagate = False

    for h in list(LOG.handlers):

        LOG.removeHandler(h)
        h.close()

    formato = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console = logging.StreamHandler(
        sys.stdout
    )

    console.setFormatter(formato)

    arquivo = logging.FileHandler(
        out / "32_execucao.log",
        mode="w",
        encoding="utf-8",
    )

    arquivo.setFormatter(formato)

    LOG.addHandler(console)
    LOG.addHandler(arquivo)


def etapa(nome):

    LOG.info("=" * 75)
    LOG.info(nome)
    LOG.info("=" * 75)


# ============================================================
# 02. CARREGAR CONTRATO E MODELO
# ============================================================

def carregar_modelo(reports, consolidado):

    contrato = ler_json(
        consolidado
        / "19_contrato_mvp.json"
    )

    exigir(
        contrato["modelo"] == "catboost",
        "Modelo selecionado diferente de CatBoost.",
    )

    exigir(
        contrato["ano_maximo_alvo_treino"] == 2023,
        "Corte temporal inesperado.",
    )

    exigir(
        len(contrato["arquivos_modelo"]) == 1,
        "Quantidade inesperada de modelos.",
    )

    caminho_relativo = (
        contrato["arquivos_modelo"][0]
        .replace("\\", "/")
    )

    caminho_modelo = (
        reports / caminho_relativo
    )

    exigir(
        caminho_modelo.is_file(),
        f"Modelo ausente: {caminho_modelo}",
    )

    # Carregar somente o modelo local produzido
    # pelo pipeline confiavel do projeto.

    pacote = joblib.load(
        caminho_modelo
    )

    modelo = pacote["modelo"]

    features = list(
        pacote["features"]
    )

    categoricas = list(
        pacote["categoricas"]
    )

    exigir(
        features == contrato["features"],
        "Features divergentes do contrato.",
    )

    exigir(
        categoricas == contrato["categoricas"],
        "Categoricas divergentes do contrato.",
    )

    exigir(
        len(features) == 163,
        "Quantidade inesperada de features.",
    )

    exigir(
        len(categoricas) == 9,
        "Quantidade inesperada de categoricas.",
    )

    exigir(
        len(set(features)) == len(features),
        "Features duplicadas.",
    )

    exigir(
        not set(PROIBIDAS).intersection(features),
        "Alvos futuros entre as features.",
    )

    exigir(
        list(modelo.feature_names_) == features,
        "Ordem interna das features divergente.",
    )

    exigir(
        pacote["preprocessador"] is None,
        "Preprocessamento inesperado.",
    )

    exigir(
        pacote["configuracao"]["modo"] == "risco",
        "Modelo nao estima risco condicional.",
    )

    exigir(
        pacote["ano_maximo_alvo_treino"] == 2023,
        "Corte temporal do modelo incorreto.",
    )

    LOG.info(
        "Modelo: %s",
        caminho_modelo.name,
    )

    LOG.info(
        "Features: %d",
        len(features),
    )

    LOG.info(
        "Categoricas: %d",
        len(categoricas),
    )

    LOG.info(
        "Ultimo alvo de treinamento: 2023"
    )

    return (
        modelo,
        contrato,
        caminho_modelo,
    )


# ============================================================
# 03. ENTRADAS
# ============================================================

def carregar_entradas(
    caminho,
    contrato,
    origem,
    n_esperado,
    n_expostos_esperado,
):

    LOG.info(
        "Carregando %s",
        caminho.name,
    )

    df = pl.read_parquet(
        caminho
    ).sort(KEYS)

    exigir(
        df.height == n_esperado,
        "Quantidade de entradas divergente.",
    )

    exigir(
        set(KEYS + contrato["features"])
        .issubset(df.columns),
        "Colunas obrigatorias ausentes.",
    )

    exigir(
        not set(PROIBIDAS)
        .intersection(df.columns),
        "Entradas contem informacoes futuras.",
    )

    exigir(
        df.select(
            pl.struct(KEYS).n_unique()
        ).item() == df.height,
        "Chaves duplicadas.",
    )

    exigir(
        df["ANO_ORIGEM"]
        .unique()
        .to_list() == [origem],
        "Ano de origem incorreto.",
    )

    p = arr(df, "QT_PERMANENCIA")
    n = arr(df, "QT_INGRESSANTE")
    e = arr(df, "exposicao")

    exigir(
        np.isfinite(p).all()
        and np.isfinite(n).all()
        and np.isfinite(e).all(),
        "Contagens ou exposicao nao finitas.",
    )

    exigir(
        (n > 0).all(),
        "Ingressantes invalidos.",
    )

    exigir(
        ((p >= 0) & (p <= n)).all(),
        "Permanentes invalidos.",
    )

    exigir(
        np.allclose(
            e,
            100 * p / n,
            atol=1e-4,
            rtol=1e-6,
        ),
        "Exposicao inconsistente.",
    )

    n_expostos = int(
        (p > 0).sum()
    )

    exigir(
        n_expostos == n_expostos_esperado,
        "Quantidade de expostos divergente.",
    )

    LOG.info(
        "Ano origem: %d | Total: %d | Expostos: %d",
        origem,
        df.height,
        n_expostos,
    )

    return df


# ============================================================
# 04. PREPROCESSAMENTO
# IDENTICO AO SCRIPT 27
# ============================================================

def converter_pandas(
    df,
    features,
    categoricas,
):

    cats = set(categoricas)

    dados = {}

    for c in features:

        if c in cats:

            dados[c] = (
                df[c]
                .cast(pl.String)
                .fill_null("__AUSENTE__")
                .to_numpy()
            )

        else:

            valores = (
                df[c]
                .cast(
                    pl.Float32,
                    strict=False,
                )
                .to_numpy()
                .copy()
            )

            valores[
                ~np.isfinite(valores)
            ] = np.nan

            dados[c] = valores

    return pd.DataFrame(
        dados,
        columns=features,
        copy=False,
    )


def criar_pool(
    df,
    contrato,
):

    x = converter_pandas(

        df,

        contrato["features"],

        contrato["categoricas"],

    )

    return Pool(

        x,

        cat_features=contrato["categoricas"],

        thread_count=THREADS,

    )


# ============================================================
# 05. INFERENCIA
# ============================================================

def prever(
    modelo,
    contrato,
    df,
):

    inicio = time.perf_counter()

    p = arr(df, "QT_PERMANENCIA")
    e = arr(df, "exposicao")

    bruto = np.zeros(
        df.height,
        dtype=np.float64,
    )

    for i in range(
        0,
        df.height,
        CHUNK_SIZE,
    ):

        bloco = df.slice(
            i,
            CHUNK_SIZE,
        )

        pool = criar_pool(
            bloco,
            contrato,
        )

        pred = np.asarray(

            modelo.predict(
                pool,
                thread_count=THREADS,
            ),

            dtype=np.float64,

        ).reshape(-1)

        bruto[
            i:i + bloco.height
        ] = pred

        del pool

    exigir(
        np.isfinite(bruto).all(),
        "Predicoes nao finitas.",
    )

    q = np.clip(
        bruto,
        0,
        1,
    )

    q[p == 0] = 0

    tada = e * q

    desistentes = p * q

    exigir(
        (tada <= e + 1e-8).all(),
        "Previsao superior a exposicao.",
    )

    exigir(
        (desistentes <= p + 1e-8).all(),
        "Previsao superior aos permanentes.",
    )

    exigir(
        (tada[p == 0] == 0).all(),
        "Violacao de zero estrutural.",
    )

    LOG.info(
        "Inferencia concluida em %.2fs",
        time.perf_counter() - inicio,
    )

    LOG.info(

        "Clipping entre expostos: %d",

        int(
            (
                ((bruto < 0) | (bruto > 1))
                & (p > 0)
            ).sum()
        ),

    )

    LOG.info(
        "Desistentes esperados: %.2f",
        desistentes.sum(),
    )

    return df.with_columns([

        pl.Series(
            "risco_bruto",
            bruto,
        ),

        pl.Series(
            "risco_previsto",
            q,
        ),

        pl.Series(
            "tada_prevista",
            tada,
        ),

        pl.Series(
            "desistentes_previstos",
            desistentes,
        ),

        (
            pl.col("ANO_ORIGEM") + 1
        ).alias("ANO_ALVO"),

        (
            pl.col("idade_coorte") + 1
        ).alias("idade_alvo"),

    ])


# ============================================================
# 06. REPRODUCAO RETROSPECTIVA DE 2024
# ============================================================

def reproduzir_2024(
    retro,
    consolidado,
):

    referencia = pl.read_parquet(

        consolidado

        / "18_base_retrospectiva_2024.parquet"

    ).select([

        *KEYS,

        "TADA_FUTURA",
        "QT_DESISTENCIA_FUTURO",

        "tada_catboost",
        "desistentes_catboost",

        "tada_baseline",
        "risco_baseline",
        "desistentes_baseline",

    ])

    exigir(
        referencia.height == retro.height,
        "Tamanho da referencia divergente.",
    )

    df = retro.join(

        referencia,

        on=KEYS,

        how="inner",

        validate="1:1",

    ).sort(KEYS)

    exigir(
        df.height == retro.height,
        "Chaves retrospectivas divergentes.",
    )

    erro_tada = np.abs(

        arr(df, "tada_prevista")

        - arr(df, "tada_catboost")

    )

    erro_d = np.abs(

        arr(df, "desistentes_previstos")

        - arr(df, "desistentes_catboost")

    )

    max_tada = float(
        erro_tada.max()
    )

    max_d = float(
        erro_d.max()
    )

    LOG.info(
        "Erro maximo TADA: %.12g",
        max_tada,
    )

    LOG.info(
        "Erro maximo contagem: %.12g",
        max_d,
    )

    exigir(
        max_tada <= TOL_PREVISAO,
        "REPRODUCAO 2024 REPROVADA: TADA.",
    )

    exigir(
        max_d <= TOL_PREVISAO,
        "REPRODUCAO 2024 REPROVADA: contagem.",
    )

    y = arr(
        df,
        "TADA_FUTURA",
    )

    pred = arr(
        df,
        "tada_prevista",
    )

    erro = pred - y

    mae = float(
        np.abs(erro).mean()
    )

    rmse = float(
        np.sqrt(
            np.mean(erro ** 2)
        )
    )

    r2 = float(

        1

        - np.sum(erro ** 2)

        / np.sum(
            (y - y.mean()) ** 2
        )

    )

    LOG.info(
        "MAE reproduzido: %.9f",
        mae,
    )

    LOG.info(
        "RMSE reproduzido: %.9f",
        rmse,
    )

    LOG.info(
        "R2 reproduzido: %.9f",
        r2,
    )

    LOG.info(
        "REPRODUCAO 2024 APROVADA"
    )

    auditoria = {

        "status": "APROVADO",

        "n": df.height,

        "erro_max_tada": max_tada,

        "erro_max_contagem": max_d,

        "mae": mae,

        "rmse": rmse,

        "r2": r2,

    }

    return df, auditoria


# ============================================================
# 07. EXPLICABILIDADE SHAP
# ============================================================

def calcular_shap(
    modelo,
    contrato,
    df,
):

    inicio = time.perf_counter()

    ativos = df.filter(

        pl.col("QT_PERMANENCIA") > 0

    ).sort(KEYS)

    features = contrato["features"]

    n_features = len(features)

    partes = []

    erro_maximo = 0.0

    for i in range(
        0,
        ativos.height,
        CHUNK_SIZE,
    ):

        bloco = ativos.slice(
            i,
            CHUNK_SIZE,
        )

        pool = criar_pool(
            bloco,
            contrato,
        )

        shap = np.asarray(

            modelo.get_feature_importance(

                data=pool,

                type="ShapValues",

                thread_count=THREADS,

            ),

            dtype=np.float64,

        )

        exigir(

            shap.shape == (
                bloco.height,
                n_features + 1,
            ),

            "Dimensao SHAP inesperada.",

        )

        exigir(
            np.isfinite(shap).all(),
            "SHAP nao finito.",
        )

        contribuicoes = shap[:, :-1]

        base = shap[:, -1]

        bruto = arr(
            bloco,
            "risco_bruto",
        )

        erro = np.abs(

            shap.sum(axis=1) - bruto

        )

        erro_bloco = float(
            erro.max()
        )

        erro_maximo = max(

            erro_maximo,

            erro_bloco,

        )

        exigir(
            erro_bloco <= TOL_SHAP,
            "SHAP nao reproduz o risco bruto.",
        )

        indices = np.argsort(

            -np.abs(contribuicoes),

            axis=1,

            kind="stable",

        )[:, :TOP_SHAP]

        valores = np.take_along_axis(

            contribuicoes,

            indices,

            axis=1,

        )

        outros = (

            contribuicoes.sum(axis=1)

            - valores.sum(axis=1)

        )

        parte = bloco.select(
            KEYS
        ).with_columns([

            pl.Series(
                "shap_base",
                base,
            ),

            pl.Series(

                "shap_indices",

                indices.tolist(),

                dtype=pl.List(pl.Int32),

            ),

            pl.Series(

                "shap_valores",

                valores.tolist(),

                dtype=pl.List(pl.Float64),

            ),

            pl.Series(
                "shap_outros",
                outros,
            ),

        ])

        partes.append(parte)

        concluido = min(

            i + CHUNK_SIZE,

            ativos.height,

        )

        LOG.info(

            "SHAP: %d/%d | %.1f%% | %.1fs",

            concluido,

            ativos.height,

            100 * concluido / ativos.height,

            time.perf_counter() - inicio,

        )

        del shap
        del contribuicoes
        del pool

    explicacoes = pl.concat(
        partes
    )

    del partes

    resultado = df.join(

        explicacoes,

        on=KEYS,

        how="left",

        validate="1:1",

    )

    exigir(

        resultado.filter(

            (pl.col("QT_PERMANENCIA") > 0)

            & pl.col("shap_base").is_null()

        ).height == 0,

        "Trajetorias expostas sem explicacao.",

    )

    auditoria = {

        "status": "APROVADO",

        "n_explicacoes": ativos.height,

        "erro_max_aditividade": erro_maximo,

        "top_features": TOP_SHAP,

        "escala": "risco bruto",

        "tempo_segundos":

            time.perf_counter() - inicio,

    }

    LOG.info(
        "Auditoria SHAP aprovada."
    )

    return resultado, auditoria


# ============================================================
# 08. EXPORTACAO COMPACTA
# ============================================================

def exportar_web(
    df,
    ano,
    pasta,
):

    ativos = df.filter(

        pl.col("QT_PERMANENCIA") > 0

    ).sort(KEYS)

    colunas = [

        *KEYS,

        *[
            c
            for c in DIMENSOES
            if c in ativos.columns
        ],

        "idade_alvo",

        "QT_INGRESSANTE",
        "QT_PERMANENCIA",

        "exposicao",

        "risco_bruto",
        "risco_previsto",
        "tada_prevista",
        "desistentes_previstos",

        "shap_base",
        "shap_indices",
        "shap_valores",
        "shap_outros",

    ]

    if ano == 2024:

        colunas.extend([

            "TADA_FUTURA",

            "QT_DESISTENCIA_FUTURO",

            "tada_baseline",

            "risco_baseline",

            "desistentes_baseline",

        ])

    base = ativos.select(
        colunas
    )

    # Substitui valores nao finitos de colunas
    # numericas por null antes do JSON.

    float_cols = [

        c

        for c, dtype in base.schema.items()

        if dtype in (
            pl.Float32,
            pl.Float64,
        )

    ]

    if float_cols:

        base = base.with_columns([

            pl.when(
                pl.col(c).is_finite()
            )

            .then(pl.col(c))

            .otherwise(None)

            .alias(c)

            for c in float_cols

        ])

    nome = (

        "retrospectivo_2024.json"

        if ano == 2024

        else "previsao_2025.json"

    )

    caminho = pasta / nome

    salvar_json(

        {

            "ano": ano,

            "colunas": colunas,

            "linhas": base.rows(),

        },

        caminho,

        compacto=True,

    )

    mib = (

        caminho.stat().st_size

        / 1024**2

    )

    exigir(

        mib < LIMITE_WEB_MIB,

        f"Arquivo web acima do limite: {mib:.2f} MiB",

    )

    LOG.info(

        "Exportado: %s | %.2f MiB",

        caminho.name,

        mib,

    )

    return {

        "arquivo": nome,

        "n_total": df.height,

        "n_elegiveis": ativos.height,

        "n_zero_estrutural":

            df.height - ativos.height,

        "n_idade_extrapolada":

            ativos.filter(

                pl.col("idade_alvo") > 9

            ).height,

        "tamanho_mib": mib,

        "sha256": sha256(caminho),

    }


# ============================================================
# 09. METRICAS PARA O PRODUTO
# ============================================================

def carregar_ranking(consolidado):

    ranking = pd.read_csv(

        consolidado

        / "03_ranking_validacoes.csv"

    )

    ranking = ranking.sort_values(
        "mae_medio"
    )

    colunas = [

        "modelo",
        "nome_modelo",
        "mae_medio",
        "mae_dp",
        "rmse_medio",
        "r2_medio",
        "tempo_treino_medio",

    ]

    return json.loads(

        ranking[colunas].to_json(

            orient="records",

            force_ascii=False,

            double_precision=12,

        )

    )


# ============================================================
# 10. AUDITORIA OPERACIONAL
# ============================================================

def auditar_operacao(retro):

    ativos = retro.filter(

        pl.col("QT_PERMANENCIA") > 0

    ).sort(KEYS)

    total = float(

        ativos["QT_DESISTENCIA_FUTURO"].sum()

    )

    criterios = {

        "tada": (

            "tada_prevista",

            "tada_baseline",

        ),

        "risco": (

            "risco_previsto",

            "risco_baseline",

        ),

        "contagem": (

            "desistentes_previstos",

            "desistentes_baseline",

        ),

    }

    registros = []

    for criterio, campos in criterios.items():

        cat_col, base_col = campos

        for capacidade in [
            0.01,
            0.05,
            0.10,
            0.20,
        ]:

            k = int(

                np.ceil(
                    ativos.height
                    * capacidade
                )

            )

            cat = ativos.sort(

                [cat_col, *KEYS],

                descending=[True]
                + [False] * len(KEYS),

                nulls_last=True,

            ).head(k)

            base = ativos.sort(

                [base_col, *KEYS],

                descending=[True]
                + [False] * len(KEYS),

                nulls_last=True,

            ).head(k)

            d_cat = int(

                cat["QT_DESISTENCIA_FUTURO"].sum()

            )

            d_base = int(

                base["QT_DESISTENCIA_FUTURO"].sum()

            )

            registros.append({

                "criterio": criterio,

                "capacidade": capacidade,

                "k": k,

                "desistentes_catboost": d_cat,

                "desistentes_baseline": d_base,

                "ganho": d_cat - d_base,

                "abrangencia_catboost":

                    100 * d_cat / total,

                "abrangencia_baseline":

                    100 * d_base / total,

            })

    LOG.info(
        "Cenarios operacionais calculados: %d",
        len(registros),
    )

    return registros


# ============================================================
# 11. EXECUCAO PRINCIPAL
# ============================================================

def main():

    inicio = time.perf_counter()

    reports = localizar_reports()

    consolidado = (

        reports

        / "consolidacao_final"

    )

    out = reports / "produto_mvp"

    web = out / "web_data"

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    web.mkdir(
        parents=True,
        exist_ok=True,
    )

    configurar_log(out)

    etapa("32 — PREPARACAO DO PRODUTO")

    LOG.info(
        "Versao: %s",
        VERSAO,
    )

    LOG.info(
        "Reports: %s",
        reports,
    )

    LOG.info(
        "Saida: %s",
        out,
    )

    salvar_json(

        {
            "status": "EM_EXECUCAO",
            "versao": VERSAO,
        },

        out / "32_resumo_produto.json",

    )

    try:

        resumo30 = ler_json(

            consolidado

            / "30_resumo_final.json"

        )

        exigir(

            resumo30["status"] == "CONCLUIDO",

            "Script 30 nao concluido.",

        )

        exigir(

            resumo30["contrato_09_aprovado"]

            and resumo30["auditoria_26b_aprovada"],

            "Auditorias anteriores reprovadas.",

        )

        etapa("A — MODELO CONGELADO")

        modelo, contrato, caminho_modelo = (

            carregar_modelo(

                reports,

                consolidado,

            )

        )

        # ----------------------------------------------------
        # 2024
        # ----------------------------------------------------

        etapa("B — REPRODUCAO DE 2024")

        retro = carregar_entradas(

            consolidado

            / "19_entradas_mvp_retro_2024.parquet",

            contrato,

            origem=2023,

            n_esperado=contrato["n_entradas_retro"],

            n_expostos_esperado=resumo30["n_expostos"],

        )

        retro = prever(

            modelo,

            contrato,

            retro,

        )

        retro, auditoria_retro = (

            reproduzir_2024(

                retro,

                consolidado,

            )

        )

        etapa("C — SHAP RETROSPECTIVO")

        retro, auditoria_shap24 = calcular_shap(

            modelo,

            contrato,

            retro,

        )

        salvar_parquet(

            retro,

            out / "previsoes_2024.parquet",

        )

        cenarios = auditar_operacao(
            retro
        )

        base24 = exportar_web(

            retro,

            2024,

            web,

        )

        del retro

        gc.collect()

        # ----------------------------------------------------
        # 2025
        # ----------------------------------------------------

        etapa("D — INFERENCIA DE 2025")

        futuro = carregar_entradas(

            consolidado

            / "19_entradas_mvp.parquet",

            contrato,

            origem=contrato["ano_origem"],

            n_esperado=contrato["n_entradas"],

            n_expostos_esperado=contrato["n_expostos"],

        )

        futuro = prever(

            modelo,

            contrato,

            futuro,

        )

        etapa("E — SHAP PARA 2025")

        futuro, auditoria_shap25 = calcular_shap(

            modelo,

            contrato,

            futuro,

        )

        salvar_parquet(

            futuro,

            out / "previsoes_2025.parquet",

        )

        base25 = exportar_web(

            futuro,

            2025,

            web,

        )

        del futuro

        gc.collect()

        # ----------------------------------------------------
        # METADADOS
        # ----------------------------------------------------

        etapa("F — METADADOS DO PRODUTO")

        ranking = carregar_ranking(

            consolidado

        )

        metadados = {

            "versao": VERSAO,

            "modelo": "CatBoost M7",

            "modelo_id": contrato["modelo_id"],

            "modelo_sha256":

                sha256(caminho_modelo),

            "ano_maximo_alvo_treino": 2023,

            "features": contrato["features"],

            "categoricas": contrato["categoricas"],

            "bases": {

                "2024": base24,

                "2025": base25,

            },

            "ranking": ranking,

            "cenarios_operacionais": cenarios,

            "auditoria_reproducao":

                auditoria_retro,

            "auditoria_shap": {

                "2024": auditoria_shap24,

                "2025": auditoria_shap25,

            },

            "limites": [

                "Coortes de ingresso de 2010 a 2020.",

                "2024 constitui avaliacao retrospectiva.",

                "2025 sem desfechos observados avaliados.",

                "Idades-alvo acima de nove extrapolam "
                "o suporte historico.",

                "SHAP nao possui interpretacao causal.",

                "Abrangencia nao equivale a "
                "desistencias evitadas.",

            ],

        }

        salvar_json(

            metadados,

            web / "metadados.json",

        )

        resultado = {

            "status": "CONCLUIDO",

            "versao": VERSAO,

            "modelo_id": contrato["modelo_id"],

            "n_novos_treinamentos": 0,

            "reproducao_2024":

                auditoria_retro,

            "shap_2024":

                auditoria_shap24,

            "shap_2025":

                auditoria_shap25,

            "base_web_2024":

                base24,

            "base_web_2025":

                base25,

            "cenarios_operacionais":

                cenarios,

            "tempo_total_segundos":

                time.perf_counter() - inicio,

            "diretorio_saida": str(out),

        }

        salvar_json(

            resultado,

            out / "32_resumo_produto.json",

        )

        etapa("32 — CONCLUIDO")

        LOG.info(

            "Tempo total: %.2fs",

            time.perf_counter() - inicio,

        )

        LOG.info(
            "Saida: %s",
            out,
        )

        LOG.info(
            "Dados web: %s",
            web,
        )

        LOG.info(
            "Nenhum modelo foi retreinado."
        )

        LOG.info(
            "Proxima etapa: construcao da interface."
        )

    except Exception as erro:

        LOG.exception(
            "ERRO FATAL NO SCRIPT 32"
        )

        salvar_json(

            {

                "status": "ERRO",

                "versao": VERSAO,

                "erro": str(erro),

            },

            out / "32_resumo_produto.json",

        )

        raise


# ============================================================
# 12. INICIO
# ============================================================

if __name__ == "__main__":

    main()