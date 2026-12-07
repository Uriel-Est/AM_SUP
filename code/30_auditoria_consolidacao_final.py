from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import sys
import threading
import time
import traceback

from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd
import polars as pl


# ============================================================
# 00 — CONFIGURACOES
# ============================================================

VERSAO = "30_v2"

GOLD_DIR = None
REPORTS_DIR = None

ANO_RETROSPECTIVO = 2024

ANOS_VALIDACAO = [
    2020,
    2021,
    2022,
    2023,
]

RANDOM_STATE = 42

CAPACIDADES = [
    0.01,
    0.05,
    0.10,
    0.20,
]

MIN_GRUPO = 30
TOP_ERROS = 100

HEARTBEAT_SEGUNDOS = 30

EPS = 1e-12

TOL_PREVISAO = 1e-6
TOL_METRICAS = 2e-5

EXIGIR_RIDGE = True

# Preencher somente se a identificacao automatica
# da coluna de previsao do Ridge falhar.

COLUNA_RIDGE = None

KEYS = [
    "CO_IES",
    "CO_CURSO",
    "NU_ANO_INGRESSO",
    "ANO_ORIGEM",
]

TARGET_TADA = "TADA_FUTURA"
TARGET_D = "QT_DESISTENCIA_FUTURO"
TARGET_Q = "RISCO_DESISTENCIA_FUTURO"
TARGET_REC = "TADA_RECONSTRUIDA_FUTURA"

OFFSET_FEATURE = "hist_ies_curso_idade_risco"

OFFSET_FALLBACKS = [
    "hist_curso_idade_risco",
    "hist_curso_risco",
    "hist_idade_risco",
    "hist_global_risco",
]

DIMENSOES = [
    "CO_REGIAO",
    "CO_UF",
    "TP_CATEGORIA_ADMINISTRATIVA",
    "TP_ORGANIZACAO_ACADEMICA",
    "TP_GRAU_ACADEMICO",
    "TP_MODALIDADE_ENSINO",
    "CO_CINE_AREA_GERAL",
    "idade_coorte",
    "porte_coorte",
    "faixa_tada_observada",
]

NOMES_MODELOS = {
    "baseline": "Baseline histórico",
    "ridge": "Ridge M7",
    "binomial": "Binomial M7",
    "h4": "Híbrido H4 corrigido",
    "h5": "Híbrido H5 corrigido",
    "arvore": "Árvore de decisão",
    "catboost": "CatBoost",
}

MODELO_PRINCIPAL = "catboost"

MODELOS = {
    "ridge": {
        "diretorio":
            "modelos_lineares_regularizados_v2",
        "id":
            "M7_expostos_ridge_f091ce5aecda",
        "script": "24",
        "especificacao": "M7",
    },

    "binomial": {
        "diretorio":
            "modelo_binomial_regularizado",
        "id":
            "M7_binomial_l2_d34604c6af27",
        "script": "25",
        "especificacao": "M7",
    },

    "h4": {
        "diretorio":
            "modelo_hibrido_risco_corrigido",
        "id":
            "H4_hibrido_a6c07162a03f",
        "script": "26b",
        "especificacao": "H4",
    },

    "h5": {
        "diretorio":
            "modelo_hibrido_risco_corrigido",
        "id":
            "H5_hibrido_70275adbc9c0",
        "script": "26b",
        "especificacao": "H5",
    },

    "arvore": {
        "diretorio":
            "modelos_arvores",
        "id":
            "arvore_M7_direto_87414f16f8",
        "script": "27",
        "especificacao": "M7",
    },

    "catboost": {
        "diretorio":
            "modelos_arvores",
        "id":
            "catboost_M7_risco_194d2db9c3",
        "script": "27",
        "especificacao": "M7",
    },
}

# Referencias para verificar a reproducao
# das metricas anteriormente registradas.
# As metricas finais serao recalculadas.

REFERENCIAS_2024 = {
    "baseline": {
        "mae": 1.935115045104516,
        "rmse": 4.799383562367058,
        "r2": 0.27151678313937044,
    },

    "ridge": {
        "mae": 2.143430,
        "rmse": 4.750548,
        "r2": 0.286267,
    },

    "binomial": {
        "mae": 1.976775294216166,
        "rmse": 4.705122550411347,
        "r2": 0.299850939322755,
    },

    "h4": {
        "mae": 1.9516581003649396,
        "rmse": 4.621831953990076,
        "r2": 0.3244197685456728,
    },

    "h5": {
        "mae": 1.930669003356422,
        "rmse": 4.651016081616444,
        "r2": 0.31586105502668227,
    },

    "arvore": {
        "mae": 1.972975,
        "rmse": 4.763520,
        "r2": 0.282363,
    },

    "catboost": {
        "mae": 1.978691,
        "rmse": 4.627684,
        "r2": 0.322708,
    },
}


# ============================================================
# 01 — VARIAVEIS DE EXECUCAO
# ============================================================

logger = logging.getLogger(
    "auditoria_consolidacao_final"
)

OUT_DIR = None

ARQUIVOS_UTILIZADOS = set()

AVISOS = []


# ============================================================
# 02 — FUNCOES UTILITARIAS
# ============================================================

def exigir(condicao, mensagem):

    if not bool(condicao):

        raise ValueError(mensagem)


def avisar(mensagem):

    AVISOS.append(str(mensagem))

    logger.warning(mensagem)


def unicos(lista):

    return list(
        dict.fromkeys(lista)
    )


def arr(df, coluna):

    return (
        df[coluna]
        .cast(pl.Float64)
        .to_numpy()
        .copy()
    )


def media_segura(x):

    if len(x) == 0:

        return None

    return float(
        np.mean(x)
    )


def rmse_seguro(x):

    if len(x) == 0:

        return None

    return float(
        np.sqrt(
            np.mean(x ** 2)
        )
    )


def divisao_segura(a, b):

    if b == 0:

        return None

    return float(a / b)


def normalizar_json(obj):

    if isinstance(obj, dict):

        return {
            str(k): normalizar_json(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            normalizar_json(v)
            for v in obj
        ]

    if isinstance(obj, np.ndarray):

        return normalizar_json(
            obj.tolist()
        )

    if isinstance(obj, np.bool_):

        return bool(obj)

    if isinstance(obj, np.integer):

        return int(obj)

    if isinstance(obj, np.floating):

        obj = float(obj)

    if isinstance(obj, float):

        return (
            obj
            if np.isfinite(obj)
            else None
        )

    if isinstance(obj, Path):

        return str(obj)

    return obj


def registrar_arquivo(caminho):

    caminho = Path(
        caminho
    ).resolve()

    exigir(
        caminho.is_file(),
        f"Arquivo inexistente: {caminho}",
    )

    ARQUIVOS_UTILIZADOS.add(
        caminho
    )

    return caminho


def ler_json(caminho):

    caminho = registrar_arquivo(
        caminho
    )

    return json.loads(
        caminho.read_text(
            encoding="utf-8-sig"
        )
    )


def ler_csv(caminho):

    caminho = registrar_arquivo(
        caminho
    )

    return pl.read_csv(
        caminho,
        infer_schema_length=10000,
    )


def salvar_json(obj, nome):

    caminho = OUT_DIR / nome

    tmp = caminho.with_suffix(
        caminho.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(
            normalizar_json(obj),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    tmp.replace(caminho)


def salvar_csv(df, nome):

    if isinstance(df, pd.DataFrame):

        df = pl.from_pandas(df)

    caminho = OUT_DIR / nome

    tmp = caminho.with_suffix(
        ".csv.tmp"
    )

    df.write_csv(tmp)

    tmp.replace(caminho)

    logger.info(
        "CSV salvo | %s | %s linhas",
        nome,
        f"{df.height:,}",
    )


def salvar_parquet(df, nome):

    caminho = OUT_DIR / nome

    tmp = caminho.with_suffix(
        ".parquet.tmp"
    )

    df.write_parquet(
        tmp,
        compression="zstd",
    )

    tmp.replace(caminho)

    logger.info(
        "Parquet salvo | %s | %s linhas",
        nome,
        f"{df.height:,}",
    )


def sha256_arquivo(caminho):

    h = hashlib.sha256()

    with open(caminho, "rb") as f:

        for bloco in iter(
            lambda: f.read(
                8 * 1024 * 1024
            ),
            b"",
        ):

            h.update(bloco)

    return h.hexdigest()


def titulo(texto):

    logger.info("=" * 90)
    logger.info(texto)
    logger.info("=" * 90)


def imprimir(df, n=30):

    if isinstance(df, pl.DataFrame):

        logger.info(
            "\n%s",
            df.head(n).write_csv(
                separator="\t",
                float_precision=6,
            ),
        )

    else:

        logger.info(
            "\n%s",
            df.head(n).to_string(
                index=False
            ),
        )


# ============================================================
# 03 — LOCALIZACAO UNIVERSAL
# ============================================================

def raizes_disponiveis():

    raizes = [
        Path.cwd(),
        *[
            Path(p)
            for p in sys.path
            if p
        ],
    ]

    return unicos([
        p.resolve()
        for p in raizes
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

            raiz
            / "modelagem_longitudinal",

            raiz,

        ])

    arquivos = [
        "features_longitudinais.parquet",
        "alvos_longitudinais.parquet",
        "09_auditoria_vazamento.json",
    ]

    for pasta in candidatos:

        if all(
            (pasta / a).is_file()
            for a in arquivos
        ):

            return pasta.resolve()

    raise FileNotFoundError(
        "Gold longitudinal nao encontrada "
        "a partir do cwd ou sys.path."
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

    obrigatorios = [
        "baselines_longitudinais",
        "modelo_binomial_regularizado",
        "modelo_hibrido_risco_corrigido",
        "modelos_arvores",
    ]

    if EXIGIR_RIDGE:

        obrigatorios.append(
            "modelos_lineares_regularizados_v2"
        )

    for pasta in candidatos:

        if all(
            (pasta / p).is_dir()
            for p in obrigatorios
        ):

            return pasta.resolve()

    raise FileNotFoundError(
        "Diretorio de reports nao localizado "
        "ou resultados anteriores incompletos."
    )


# ============================================================
# 04 — LOGGING E MONITORAMENTO
# ============================================================

def configurar_logging():

    logger.setLevel(logging.INFO)

    logger.propagate = False

    for handler in list(
        logger.handlers
    ):

        logger.removeHandler(handler)

        try:

            handler.close()

        except Exception:

            pass

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console = logging.StreamHandler(
        sys.stdout
    )

    console.setFormatter(formatter)

    arquivo = logging.FileHandler(
        OUT_DIR / "30_execucao.log",
        mode="a",
        encoding="utf-8",
    )

    arquivo.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(arquivo)


class Monitor:

    def __init__(self):

        self.stop = threading.Event()

        self.etapa = "Inicializacao"

        self.inicio = (
            time.perf_counter()
        )

        self.inicio_total = (
            time.perf_counter()
        )

        self.thread = None

    def loop(self):

        while not self.stop.wait(
            HEARTBEAT_SEGUNDOS
        ):

            logger.info(
                "HEARTBEAT | etapa=%s "
                "| tempo_etapa=%.1fs "
                "| sessao=%.1fmin",
                self.etapa,

                time.perf_counter()
                - self.inicio,

                (
                    time.perf_counter()
                    - self.inicio_total
                ) / 60,
            )

    def iniciar(self):

        self.stop.clear()

        self.inicio_total = (
            time.perf_counter()
        )

        self.thread = threading.Thread(
            target=self.loop,
            daemon=True,
        )

        self.thread.start()

    def parar(self):

        self.stop.set()

        if self.thread is not None:

            self.thread.join(
                timeout=2
            )

    @contextmanager
    def operacao(self, nome):

        self.etapa = nome

        self.inicio = (
            time.perf_counter()
        )

        logger.info(
            "INICIO | %s",
            nome,
        )

        try:

            yield

        finally:

            logger.info(
                "FIM | %s | %.2fs",
                nome,
                time.perf_counter()
                - self.inicio,
            )


MONITOR = Monitor()


# ============================================================
# 05 — CONTRATOS E AUDITORIAS ANTERIORES
# ============================================================

def carregar_contratos(gold, reports):

    contrato = ler_json(
        gold
        / "09_auditoria_vazamento.json"
    )

    exigir(
        contrato["status"] == "APROVADO",
        "Contrato 09 nao aprovado.",
    )

    exigir(
        contrato["chaves"] == KEYS,
        "Chaves longitudinais incompativeis.",
    )

    exigir(
        contrato["teste_sintetico"] is True,
        "Teste sintetico do 09 reprovado.",
    )

    testes = {
        t["corte"]: t
        for t in contrato[
            "testes_invariancia"
        ]
    }

    for corte in [2020, 2022, 2023]:

        exigir(
            corte in testes,
            f"Corte {corte} ausente.",
        )

        exigir(
            testes[corte]["truncamento"]
            and testes[corte]["perturbacao"],
            f"Invariancia reprovada: {corte}",
        )

    autorizadas = set(
        contrato["features_autorizadas"]
    )

    proibidas = set(
        contrato["alvos_e_controles_proibidos"]
    ) | set(
        contrato[
            "metadados_historicos_proibidos"
        ]
    )

    exigir(
        autorizadas.isdisjoint(proibidas),
        "Features proibidas no contrato.",
    )

    # --------------------------------------------------------
    # Contrato do hibrido corrigido
    # --------------------------------------------------------

    hibrido = ler_json(
        reports
        / "modelo_hibrido_risco_corrigido"
        / "26b_resumo_hibrido.json"
    )

    exigir(
        hibrido["status"] == "CONCLUIDO",
        "Script 26b incompleto.",
    )

    exigir(
        hibrido["fallback_por_alvos"] is False,
        "Fallback por alvos ainda presente.",
    )

    exigir(
        hibrido[
            "teste_offset_corrigido_aprovado"
        ] is True,
        "Correcao do offset nao aprovada.",
    )

    exigir(
        hibrido["n_ajustes_validacao"] == 8
        and hibrido[
            "n_ajustes_retrospectivos"
        ] == 2,
        "Ajustes do 26b incompletos.",
    )

    anos_auditados = {
        a["ano_alvo"]
        for a in hibrido["auditorias_offset"]
    }

    exigir(
        anos_auditados
        == set([
            *ANOS_VALIDACAO,
            ANO_RETROSPECTIVO,
        ]),
        "Auditorias do 26b incompletas.",
    )

    for a in hibrido[
        "auditorias_offset"
    ]:

        exigir(
            a["n_avaliacao_excluidos"] == 0,
            "Avaliacao alterada pelo 26b.",
        )

        exigir(
            a[
                "n_expostos_avaliacao_sem_historico"
            ] == 0,
            "Offset ausente na avaliacao.",
        )

        exigir(
            a["n_treino_antes"]
            - a["n_excluidos_sem_historico"]
            == a["n_treino_depois"],
            "Contagens do 26b incompativeis.",
        )

    exigir(
        hibrido["auditoria_baseline"][
            "reproduziu_baseline"
        ] is True,
        "Baseline do 26b nao reproduzido.",
    )

    for r in hibrido[
        "resultados_retrospectivos"
    ]:

        exigir(
            r["elegivel"]
            and r["convergiu"]
            and r["estacionario"],
            "Hibrido corrigido nao convergente.",
        )

    for r in hibrido[
        "ranking_validacoes"
    ]:

        exigir(
            r["elegivel_todos"]
            and r["convergiu_todos"]
            and r["estacionario_todos"],
            "Validacoes do 26b inelegiveis.",
        )

    # --------------------------------------------------------
    # Contrato dos modelos de arvores
    # --------------------------------------------------------

    arvores = ler_json(
        reports
        / "modelos_arvores"
        / "27_resumo_arvores.json"
    )

    exigir(
        arvores["status"] == "CONCLUIDO",
        "Script 27 incompleto.",
    )

    # A estrutura de manifestos pode variar.
    # Campos disponiveis sao auditados.
    # Campos ausentes nao sao tratados
    # automaticamente como aprovados.

    campos_verificacao = [
        "contrato_09_aprovado",
        "testes_sinteticos_aprovados",
        "baseline_reproduzido",
    ]

    for campo in campos_verificacao:

        if campo in arvores:

            exigir(
                arvores[campo] is True,
                f"Auditoria 27 reprovada: {campo}",
            )

        else:

            logger.info(
                "Campo %s nao presente no manifesto 27.",
                campo,
            )

    logger.info(
        "Contratos anteriores carregados."
    )

    return contrato, hibrido, arvores


# ============================================================
# 06 — BASE COMUM DE AVALIACAO
# ============================================================

def carregar_base(gold, contrato):

    arquivo_f = registrar_arquivo(
        gold
        / "features_longitudinais.parquet"
    )

    arquivo_y = registrar_arquivo(
        gold
        / "alvos_longitudinais.parquet"
    )

    lf_f = pl.scan_parquet(
        arquivo_f
    )

    lf_y = pl.scan_parquet(
        arquivo_y
    )

    colunas_f = unicos([

        *KEYS,

        "QT_INGRESSANTE",
        "QT_PERMANENCIA",
        "exposicao",
        "idade_coorte",

        "CO_REGIAO",
        "CO_UF",
        "CO_MUNICIPIO",
        "CO_CINE_AREA_GERAL",
        "CO_CINE_ROTULO",

        "TP_CATEGORIA_ADMINISTRATIVA",
        "TP_ORGANIZACAO_ACADEMICA",
        "TP_GRAU_ACADEMICO",
        "TP_MODALIDADE_ENSINO",

        "TADA",
        "TDA",
        "TAP",
        "TCA",

        OFFSET_FEATURE,
        *OFFSET_FALLBACKS,

    ])

    colunas_y = [

        *KEYS,

        "ANO_ALVO",

        TARGET_TADA,
        TARGET_D,
        TARGET_Q,
        TARGET_REC,

        "FLAG_TADA_ACIMA_EXPOSICAO",

    ]

    # --------------------------------------------------------
    # Auditoria dos metadados temporais
    # --------------------------------------------------------

    metadados = contrato[
        "metadados_historicos_proibidos"
    ]

    auditoria_historica = (

        lf_f.select([

            (
                pl.col(c)
                > pl.col("ANO_ORIGEM")
            )
            .fill_null(False)
            .sum()
            .alias(c)

            for c in metadados

        ])

        .collect()
        .row(0, named=True)

    )

    exigir(
        sum(
            auditoria_historica.values()
        ) == 0,
        "Historicos posteriores a origem.",
    )

    # --------------------------------------------------------
    # Join da avaliacao retrospectiva
    # --------------------------------------------------------

    base = (

        lf_f

        .select(colunas_f)

        .join(

            lf_y

            .filter(
                pl.col("ANO_ALVO")
                == ANO_RETROSPECTIVO
            )

            .select(colunas_y),

            on=KEYS,

            how="inner",

            validate="1:1",

        )

        .sort(KEYS)

        .collect()

    )

    esperado = next(

        p["n_avaliacao"]

        for p in contrato["particoes"]

        if p["ano_alvo"]
        == ANO_RETROSPECTIVO

    )

    exigir(
        base.height == esperado,
        "Tamanho da avaliacao incorreto.",
    )

    exigir(
        base.select(
            pl.struct(KEYS).n_unique()
        ).item() == base.height,
        "Chaves duplicadas na avaliacao.",
    )

    exigir(
        not any(
            base.select(KEYS)
            .null_count()
            .row(0)
        ),
        "Chaves nulas na avaliacao.",
    )

    exigir(
        (
            base["ANO_ORIGEM"]
            == base["ANO_ALVO"] - 1
        ).all(),
        "Horizonte diferente de um ano.",
    )

    n = arr(
        base,
        "QT_INGRESSANTE",
    )

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    d = arr(
        base,
        TARGET_D,
    )

    y = arr(
        base,
        TARGET_TADA,
    )

    e = arr(
        base,
        "exposicao",
    )

    exigir(
        all(
            np.isfinite(a).all()
            for a in [
                n, p, d, y, e
            ]
        ),
        "Contagens ou taxas nao finitas.",
    )

    exigir(
        (
            (n > 0)
            & (p >= 0)
            & (p <= n)
            & (d >= 0)
            & (d <= p)
            & (y >= 0)
            & (y <= 100)
        ).all(),
        "Contagens ou taxas invalidas.",
    )

    exigir(
        all(
            np.allclose(
                a,
                np.round(a),
                atol=1e-8,
                rtol=0,
            )
            for a in [
                n, p, d
            ]
        ),
        "Contagens nao inteiras.",
    )

    exigir(
        np.allclose(
            e,
            100 * p / n,
            atol=1e-4,
            rtol=0,
        ),
        "Exposicao inconsistente.",
    )

    ativos = p > 0

    exigir(
        (
            (d[~ativos] == 0)
            & (y[~ativos] == 0)
        ).all(),
        "Violacao do zero estrutural.",
    )

    q = arr(
        base,
        TARGET_Q,
    )

    exigir(
        np.allclose(
            q[ativos],
            d[ativos] / p[ativos],
            atol=1e-5,
            rtol=0,
        ),
        "Risco observado inconsistente.",
    )

    exigir(
        np.isnan(q[~ativos]).all(),
        "Risco definido em zero estrutural.",
    )

    rec = arr(
        base,
        TARGET_REC,
    )

    exigir(
        np.allclose(
            rec,
            100 * d / n,
            atol=1e-4,
            rtol=0,
        ),
        "TADA reconstruida inconsistente.",
    )

    # --------------------------------------------------------
    # Grupos para diagnosticos descritivos
    # --------------------------------------------------------

    base = base.with_columns([

        pl.when(
            pl.col("QT_INGRESSANTE") <= 10
        )
        .then(
            pl.lit("1-10")
        )
        .when(
            pl.col("QT_INGRESSANTE") <= 30
        )
        .then(
            pl.lit("11-30")
        )
        .when(
            pl.col("QT_INGRESSANTE") <= 100
        )
        .then(
            pl.lit("31-100")
        )
        .when(
            pl.col("QT_INGRESSANTE") <= 300
        )
        .then(
            pl.lit("101-300")
        )
        .otherwise(
            pl.lit("301+")
        )
        .alias("porte_coorte"),

        pl.when(
            pl.col(TARGET_TADA) == 0
        )
        .then(
            pl.lit("0")
        )
        .when(
            pl.col(TARGET_TADA) <= 5
        )
        .then(
            pl.lit("(0,5]")
        )
        .when(
            pl.col(TARGET_TADA) <= 10
        )
        .then(
            pl.lit("(5,10]")
        )
        .when(
            pl.col(TARGET_TADA) <= 20
        )
        .then(
            pl.lit("(10,20]")
        )
        .when(
            pl.col(TARGET_TADA) <= 50
        )
        .then(
            pl.lit("(20,50]")
        )
        .otherwise(
            pl.lit("(50,100]")
        )
        .alias("faixa_tada_observada"),

    ])

    auditoria = {

        "status": "APROVADO",

        "ano_alvo":
            ANO_RETROSPECTIVO,

        "n":
            base.height,

        "n_expostos":
            int(ativos.sum()),

        "n_zero_estrutural":
            int((~ativos).sum()),

        "n_ies":
            base["CO_IES"].n_unique(),

        "n_cursos":
            base.select(
                pl.struct([
                    "CO_IES",
                    "CO_CURSO",
                ]).n_unique()
            ).item(),

        "desistentes_observados":
            float(d.sum()),

        "n_tada_acima_exposicao":
            int(
                base[
                    "FLAG_TADA_ACIMA_EXPOSICAO"
                ].sum()
            ),

        "auditoria_historica":
            auditoria_historica,

    }

    salvar_json(
        auditoria,
        "00_auditoria_base.json",
    )

    logger.info(
        "Base comum aprovada: %s",
        auditoria,
    )

    return base


# ============================================================
# 07 — METRICAS COMUNS
# ============================================================

def risco_implicito(
    tada,
    exposicao,
    ativos,
):

    risco = np.zeros(
        len(tada),
        dtype=np.float64,
    )

    np.divide(
        tada,
        exposicao,
        out=risco,
        where=ativos,
    )

    return np.clip(
        risco,
        0,
        1,
    )


def metricas_basicas(
    y,
    pred,
):

    erro = pred - y

    sst = np.sum(
        (y - y.mean()) ** 2
    )

    return {

        "mae":
            float(
                np.abs(erro).mean()
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        erro ** 2
                    )
                )
            ),

        "r2":
            float(
                1
                - np.sum(erro ** 2)
                / sst
            )
            if sst > EPS
            else None,

        "vies":
            float(
                erro.mean()
            ),

    }


def calcular_metricas(
    base,
    tada,
):

    y = arr(
        base,
        TARGET_TADA,
    )

    d = arr(
        base,
        TARGET_D,
    )

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    n = arr(
        base,
        "QT_INGRESSANTE",
    )

    e = arr(
        base,
        "exposicao",
    )

    ativos = p > 0

    risco = risco_implicito(
        tada,
        e,
        ativos,
    )

    d_pred = p * risco

    erro = tada - y

    abs_erro = np.abs(
        erro
    )

    pa = p[ativos]
    da = d[ativos]

    q_obs = da / pa

    q_pred = risco[ativos]

    q_clip = np.clip(
        q_pred,
        EPS,
        1 - EPS,
    )

    logloss = -np.sum(

        da * np.log(q_clip)

        + (pa - da)
        * np.log1p(-q_clip)

    ) / pa.sum()

    brier = np.sum(

        da * (1 - q_pred) ** 2

        + (pa - da)
        * q_pred ** 2

    ) / pa.sum()

    total_obs = d.sum()

    total_pred = d_pred.sum()

    resultado = metricas_basicas(
        y,
        tada,
    )

    metricas_exp = metricas_basicas(
        y[ativos],
        tada[ativos],
    )

    resultado.update({

        "n":
            len(y),

        "n_expostos":
            int(ativos.sum()),

        "n_zero_estrutural":
            int((~ativos).sum()),

        "media_observada":
            float(y.mean()),

        "media_prevista":
            float(tada.mean()),

        "mae_expostos":
            metricas_exp["mae"],

        "rmse_expostos":
            metricas_exp["rmse"],

        "r2_expostos":
            metricas_exp["r2"],

        "vies_expostos":
            metricas_exp["vies"],

        "mae_positivos":
            media_segura(
                abs_erro[y > 0]
            ),

        "mae_zero_estrutural":
            media_segura(
                abs_erro[~ativos]
            ),

        "mae_zero_exposto":
            media_segura(
                abs_erro[
                    ativos & (y == 0)
                ]
            ),

        "mae_ponderado_ingressantes":
            float(
                np.average(
                    abs_erro,
                    weights=n,
                )
            ),

        "mae_tada_reconstruida":
            float(
                np.abs(
                    tada
                    - arr(base, TARGET_REC)
                ).mean()
            ),

        "risco_mae":
            float(
                np.abs(
                    q_pred - q_obs
                ).mean()
            ),

        "risco_rmse":
            float(
                np.sqrt(
                    np.mean(
                        (q_pred - q_obs) ** 2
                    )
                )
            ),

        "risco_real_ponderado":
            float(
                da.sum()
                / pa.sum()
            ),

        "risco_pred_ponderado":
            float(
                np.average(
                    q_pred,
                    weights=pa,
                )
            ),

        "logloss_binomial":
            float(logloss),

        "brier_individual":
            float(brier),

        "desistentes_observados":
            float(total_obs),

        "desistentes_previstos":
            float(total_pred),

        "vies_total_desistentes":
            float(
                total_pred
                - total_obs
            ),

        "vies_pct_desistentes":
            divisao_segura(
                100 * (
                    total_pred
                    - total_obs
                ),
                total_obs,
            ),

        "mae_contagem":
            float(
                np.abs(
                    d_pred - d
                ).mean()
            ),

        "pct_pred_acima_exposicao":
            float(
                100 * (
                    tada
                    > e + TOL_PREVISAO
                ).mean()
            ),

        "pct_pred_zero":
            float(
                100 * (
                    tada == 0
                ).mean()
            ),

    })

    return resultado


# ============================================================
# 08 — AUDITORIA DAS PREVISOES
# ============================================================

def alinhar_arquivo(
    base,
    caminho,
):

    caminho = registrar_arquivo(
        caminho
    )

    df = pl.read_parquet(
        caminho
    )

    exigir(
        set(KEYS).issubset(
            df.columns
        ),
        f"Chaves ausentes: {caminho.name}",
    )

    exigir(
        df.height == base.height,
        f"Dimensao incorreta: {caminho.name}",
    )

    df = df.with_columns([

        pl.col(c).cast(
            base.schema[c],
            strict=True,
        )

        for c in KEYS

    ])

    exigir(
        df.select(
            pl.struct(KEYS).n_unique()
        ).item() == df.height,
        f"Chaves duplicadas: {caminho.name}",
    )

    df = df.sort(KEYS)

    exigir(
        df.select(KEYS).equals(
            base.select(KEYS)
        ),
        f"Chaves desalinhadas: {caminho.name}",
    )

    for coluna in [

        "ANO_ALVO",

        TARGET_TADA,
        TARGET_D,
        TARGET_Q,

        "QT_INGRESSANTE",
        "QT_PERMANENCIA",
        "exposicao",

    ]:

        if coluna in df.columns:

            exigir(
                np.allclose(
                    arr(df, coluna),
                    arr(base, coluna),
                    atol=1e-6,
                    rtol=0,
                    equal_nan=True,
                ),
                (
                    f"Variavel divergente: "
                    f"{coluna} "
                    f"em {caminho.name}"
                ),
            )

    return df


def auditar_tada(
    base,
    tada,
    modelo,
):

    e = arr(
        base,
        "exposicao",
    )

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    exigir(
        len(tada) == base.height,
        f"{modelo}: dimensao incorreta.",
    )

    exigir(
        np.isfinite(tada).all(),
        f"{modelo}: previsoes nao finitas.",
    )

    exigir(
        (
            tada >= -TOL_PREVISAO
        ).all(),
        f"{modelo}: previsoes negativas.",
    )

    exigir(
        (
            tada <= e + TOL_PREVISAO
        ).all(),
        f"{modelo}: acima da exposicao.",
    )

    exigir(
        (
            np.abs(tada[p == 0])
            <= TOL_PREVISAO
        ).all(),
        f"{modelo}: zero estrutural violado.",
    )

    # Corrige exclusivamente residuos
    # numericos dentro da tolerancia.

    tada = np.clip(
        tada,
        0,
        e,
    )

    tada[p == 0] = 0

    calculadas = metricas_basicas(
        arr(base, TARGET_TADA),
        tada,
    )

    referencia = REFERENCIAS_2024[
        modelo
    ]

    for metrica in [
        "mae",
        "rmse",
        "r2",
    ]:

        exigir(
            abs(
                calculadas[metrica]
                - referencia[metrica]
            ) <= TOL_METRICAS,
            (
                f"{modelo}: {metrica} divergente. "
                f"Recalculado={calculadas[metrica]} "
                f"Referencia={referencia[metrica]}"
            ),
        )

    return tada


def localizar_previsao(
    reports,
    modelo,
):

    cfg = MODELOS[
        modelo
    ]

    pasta = (
        reports
        / cfg["diretorio"]
        / "previsoes"
    )

    caminho = (
        pasta
        / f"{cfg['id']}.parquet"
    )

    if caminho.is_file():

        return caminho

    candidatos = sorted(
        pasta.glob(
            f"*{cfg['id']}*.parquet"
        )
    )

    exigir(
        len(candidatos) == 1,
        (
            "Previsao nao localizada "
            f"univocamente: {modelo}. "
            f"Diretorio: {pasta}"
        ),
    )

    return candidatos[0]


def recuperar_coluna_ridge(
    base,
    df,
):

    if COLUNA_RIDGE is not None:

        exigir(
            COLUNA_RIDGE in df.columns,
            "Coluna Ridge configurada ausente.",
        )

        return COLUNA_RIDGE

    # A escolha da coluna reproduz a
    # configuracao congelada no script 24.
    # Nao corresponde a uma nova selecao
    # pelo desempenho retrospectivo.

    candidatos = [

        c

        for c in df.columns

        if (

            "prev" in c.lower()

            or "pred" in c.lower()

            or "limitada" in c.lower()

        )

        and df.schema[c].is_numeric()

    ]

    y = arr(
        base,
        TARGET_TADA,
    )

    e = arr(
        base,
        "exposicao",
    )

    validos = []

    ref = REFERENCIAS_2024[
        "ridge"
    ]

    for c in candidatos:

        pred = arr(
            df,
            c,
        )

        if not np.isfinite(
            pred
        ).all():

            continue

        if not (

            (pred >= -TOL_PREVISAO)

            & (
                pred
                <= e + TOL_PREVISAO
            )

        ).all():

            continue

        m = metricas_basicas(
            y,
            pred,
        )

        if all(

            abs(
                m[k] - ref[k]
            ) <= TOL_METRICAS

            for k in [
                "mae",
                "rmse",
                "r2",
            ]

        ):

            validos.append(c)

    logger.info(
        "Colunas Ridge candidatas: %s",
        candidatos,
    )

    logger.info(
        "Colunas Ridge reproduzidas: %s",
        validos,
    )

    exigir(
        len(validos) >= 1,
        (
            "Nenhuma coluna Ridge reproduziu "
            "as metricas congeladas. "
            f"Colunas disponiveis: {df.columns}"
        ),
    )

    if len(validos) > 1:

        principal = arr(
            df,
            validos[0],
        )

        exigir(
            all(
                np.allclose(
                    principal,
                    arr(df, c),
                    atol=1e-8,
                    rtol=0,
                )
                for c in validos[1:]
            ),
            (
                "Colunas Ridge ambiguas. "
                "Defina COLUNA_RIDGE "
                "apos conferir os artefatos."
            ),
        )

    return validos[0]


def construir_baseline(base):

    risco = np.full(
        base.height,
        np.nan,
    )

    for c in [

        OFFSET_FEATURE,

        *OFFSET_FALLBACKS,

    ]:

        q = arr(
            base,
            c,
        )

        validos = (

            ~np.isfinite(risco)

            & np.isfinite(q)

            & (q >= 0)

            & (q <= 1)

        )

        risco[validos] = q[validos]

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    ativos = p > 0

    exigir(
        np.isfinite(
            risco[ativos]
        ).all(),
        "Baseline sem historico em expostos.",
    )

    risco[~ativos] = 0

    tada = (
        arr(base, "exposicao")
        * risco
    )

    return auditar_tada(
        base,
        tada,
        "baseline",
    )


def reunir_previsoes(
    base,
    reports,
):

    previsoes = {}

    auditorias = []

    previsoes["baseline"] = (
        construir_baseline(base)
    )

    auditorias.append({

        "modelo": "baseline",

        "script": "23",

        "origem":
            "Reconstrucao pelo historico Gold",

        "coluna":
            OFFSET_FEATURE,

        "n":
            base.height,

        "status":
            "APROVADO",

    })

    for modelo, cfg in MODELOS.items():

        with MONITOR.operacao(
            f"Auditoria: {modelo}"
        ):

            try:

                caminho = localizar_previsao(
                    reports,
                    modelo,
                )

                df = alinhar_arquivo(
                    base,
                    caminho,
                )

                if modelo == "ridge":

                    coluna = (
                        recuperar_coluna_ridge(
                            base,
                            df,
                        )
                    )

                else:

                    coluna = "tada_prevista"

                    exigir(
                        coluna in df.columns,
                        (
                            f"{modelo}: "
                            "tada_prevista ausente. "
                            f"Colunas={df.columns}"
                        ),
                    )

                tada = auditar_tada(
                    base,
                    arr(df, coluna),
                    modelo,
                )

                p = arr(
                    base,
                    "QT_PERMANENCIA",
                )

                e = arr(
                    base,
                    "exposicao",
                )

                ativos = p > 0

                risco = risco_implicito(
                    tada,
                    e,
                    ativos,
                )

                if (

                    "risco_previsto"
                    in df.columns

                    and modelo != "ridge"

                ):

                    q_original = arr(
                        df,
                        "risco_previsto",
                    )

                    exigir(
                        np.allclose(
                            q_original[ativos],
                            risco[ativos],
                            atol=1e-5,
                            rtol=0,
                        ),
                        (
                            f"{modelo}: "
                            "risco inconsistente."
                        ),
                    )

                if (

                    "desistentes_previstos"
                    in df.columns

                    and modelo != "ridge"

                ):

                    exigir(
                        np.allclose(
                            arr(
                                df,
                                "desistentes_previstos",
                            ),
                            p * risco,
                            atol=1e-4,
                            rtol=1e-6,
                        ),
                        (
                            f"{modelo}: "
                            "contagem inconsistente."
                        ),
                    )

                previsoes[modelo] = tada

                auditorias.append({

                    "modelo": modelo,

                    "script": cfg["script"],

                    "origem": str(caminho),

                    "coluna": coluna,

                    "n": len(tada),

                    "status": "APROVADO",

                })

                logger.info(
                    "Previsao aprovada | %s",
                    modelo,
                )

                del df

                gc.collect()

            except Exception as erro:

                if (

                    modelo == "ridge"

                    and not EXIGIR_RIDGE

                ):

                    avisar(
                        f"Ridge omitido: {erro}"
                    )

                    auditorias.append({

                        "modelo": "ridge",

                        "status":
                            "NAO_VALIDADO",

                        "erro":
                            str(erro),

                    })

                    continue

                raise

    salvar_json(
        auditorias,
        "01_auditoria_previsoes.json",
    )

    return previsoes


# ============================================================
# 09 — COMPARACAO RETROSPECTIVA
# ============================================================

def comparar_modelos(
    base,
    previsoes,
):

    registros = []

    for modelo, tada in previsoes.items():

        m = calcular_metricas(
            base,
            tada,
        )

        registros.append({

            "modelo": modelo,

            "nome_modelo":
                NOMES_MODELOS[modelo],

            **m,

        })

    df = pl.DataFrame(
        registros
    )

    baseline = next(

        r

        for r in registros

        if r["modelo"] == "baseline"

    )

    df = df.with_columns([

        (
            pl.col("mae")
            - baseline["mae"]
        )
        .alias("delta_mae_baseline"),

        (
            pl.col("rmse")
            - baseline["rmse"]
        )
        .alias("delta_rmse_baseline"),

        (
            pl.col("r2")
            - baseline["r2"]
        )
        .alias("delta_r2_baseline"),

        (
            100
            * (
                baseline["mae"]
                - pl.col("mae")
            )
            / baseline["mae"]
        )
        .alias("reducao_mae_pct"),

        (
            100
            * (
                baseline["rmse"]
                - pl.col("rmse")
            )
            / baseline["rmse"]
        )
        .alias("reducao_rmse_pct"),

    ]).sort("mae")

    salvar_csv(
        df,
        "02_comparacao_final_2024.csv",
    )

    imprimir(

        df.select([

            "modelo",
            "mae",
            "rmse",
            "r2",
            "mae_expostos",
            "vies_pct_desistentes",

        ])

    )

    return df


# ============================================================
# 10 — VALIDACOES TEMPORAIS
# ============================================================

def filtrar_configuracao(
    df,
    filtros,
    origem,
):

    for coluna, valor in filtros.items():

        exigir(
            coluna in df.columns,
            (
                f"Coluna ausente: {coluna}. "
                f"Origem: {origem}"
            ),
        )

        if isinstance(
            valor,
            float,
        ):

            df = df.filter(
                (
                    pl.col(coluna)
                    - valor
                ).abs() < 1e-9
            )

        else:

            df = df.filter(
                pl.col(coluna)
                == valor
            )

    return df


def selecionar_linha_unica(
    df,
    filtros,
    origem,
):

    df = filtrar_configuracao(
        df,
        filtros,
        origem,
    )

    exigir(
        df.height == 1,
        (
            "Configuracao nao identificada "
            f"univocamente em {origem}. "
            f"Filtros={filtros} "
            f"Linhas={df.height}"
        ),
    )

    return df.row(
        0,
        named=True,
    )


def registro_validacao(
    modelo,
    linha,
    origem,
):

    exigir(
        modelo in NOMES_MODELOS,
        f"Modelo desconhecido: {modelo}",
    )

    exigir(
        int(
            linha.get(
                "n_validacoes",
                4,
            )
        ) == 4,
        "Validacoes temporais incompletas.",
    )

    if "elegivel_todos" in linha:

        exigir(
            bool(
                linha["elegivel_todos"]
            ),
            f"Modelo inelegivel: {modelo}",
        )

    return {

        "modelo": modelo,

        "nome_modelo":
            NOMES_MODELOS[modelo],

        "n_validacoes":
            4,

        "mae_medio":
            float(
                linha["mae_medio"]
            ),

        "mae_dp":
            linha.get("mae_dp"),

        "rmse_medio":
            float(
                linha["rmse_medio"]
            ),

        "r2_medio":
            float(
                linha["r2_medio"]
            ),

        "tempo_treino_medio":
            linha.get(
                "tempo_treino_medio",
                linha.get("tempo_medio"),
            ),

        "origem":
            str(origem),

        "configuracao":
            json.dumps(
                normalizar_json(linha),
                ensure_ascii=False,
            ),

    }


def consolidar_validacoes(
    reports,
    hibrido,
    arvores,
    previsoes,
):

    registros = []

    # --------------------------------------------------------
    # Baseline historico
    # --------------------------------------------------------

    caminho = (

        reports

        / "baselines_longitudinais"

        / "01_metricas_completas.csv"

    )

    df = ler_csv(
        caminho
    )

    df = df.filter(

        (
            pl.col("modelo")
            == OFFSET_FEATURE
        )

        & pl.col("ano_alvo").is_in(
            ANOS_VALIDACAO
        )

    )

    exigir(
        df.height == 4
        and df["ano_alvo"].n_unique() == 4,
        "Baseline: validacoes incompletas.",
    )

    linha = {

        "n_validacoes": 4,

        "mae_medio":
            df["mae"].mean(),

        "mae_dp":
            df["mae"].std(),

        "rmse_medio":
            df["rmse"].mean(),

        "r2_medio":
            df["r2"].mean(),

        "tempo_treino_medio":
            None,

    }

    registros.append(

        registro_validacao(
            "baseline",
            linha,
            caminho,
        )

    )

    # --------------------------------------------------------
    # Ridge M7
    # --------------------------------------------------------

    if "ridge" in previsoes:

        caminho = (

            reports

            / "modelos_lineares_regularizados_v2"

            / "05_ablacao_ranking.csv"

        )

        linha = selecionar_linha_unica(

            ler_csv(caminho),

            {

                "especificacao": "M7",

                "estrategia": "expostos",

                "algoritmo": "ridge",

                "alpha": 0.001,

                "variante":
                    "limitada_exposicao",

            },

            caminho.name,

        )

        registros.append(

            registro_validacao(
                "ridge",
                linha,
                caminho,
            )

        )

    # --------------------------------------------------------
    # Binomial M7
    # --------------------------------------------------------

    caminho = (

        reports

        / "modelo_binomial_regularizado"

        / "05_ablacao_ranking.csv"

    )

    linha = selecionar_linha_unica(

        ler_csv(caminho),

        {

            "especificacao": "M7",

            "alpha": 0.1,

        },

        caminho.name,

    )

    registros.append(

        registro_validacao(
            "binomial",
            linha,
            caminho,
        )

    )

    # --------------------------------------------------------
    # Hibridos corrigidos
    # --------------------------------------------------------

    for linha in hibrido[
        "ranking_validacoes"
    ]:

        modelo = linha[
            "especificacao"
        ].lower()

        exigir(
            linha["elegivel_todos"],
            f"Hibrido inelegivel: {modelo}",
        )

        registros.append(

            registro_validacao(
                modelo,
                linha,
                "26b_resumo_hibrido.json",
            )

        )

    # --------------------------------------------------------
    # Arvore e CatBoost
    # --------------------------------------------------------

    caminho_arvores = (

        reports

        / "modelos_arvores"

        / "05_validacao_completa_ranking.csv"

    )

    if caminho_arvores.is_file():

        df_arvores = ler_csv(
            caminho_arvores
        )

        linhas_arvores = (
            df_arvores.to_dicts()
        )

    elif "ranking_validacoes" in arvores:

        linhas_arvores = arvores[
            "ranking_validacoes"
        ]

    else:

        raise ValueError(
            "Ranking de arvores nao localizado."
        )

    encontrados = {}

    for linha in linhas_arvores:

        familia = str(

            linha.get(

                "familia",

                linha.get(

                    "algoritmo",

                    linha.get("modelo", ""),

                ),

            )

        ).lower()

        modelo_id = str(
            linha.get("modelo_id", "")
        ).lower()

        texto = familia + " " + modelo_id

        if "catboost" in texto:

            modelo = "catboost"

        elif (

            "arvore" in texto

            or "tree" in texto

        ):

            modelo = "arvore"

        else:

            continue

        exigir(
            modelo not in encontrados,
            (
                "Mais de uma configuracao "
                f"final encontrada: {modelo}"
            ),
        )

        encontrados[modelo] = linha

    exigir(
        set(encontrados) == {
            "arvore",
            "catboost",
        },
        (
            "Finalistas de arvores "
            "nao identificados."
        ),
    )

    for modelo, linha in encontrados.items():

        registros.append(

            registro_validacao(
                modelo,
                linha,
                caminho_arvores,
            )

        )

    # --------------------------------------------------------
    # Ranking comum
    # --------------------------------------------------------

    df = pl.DataFrame(
        registros
    )

    exigir(
        df["modelo"].n_unique()
        == df.height,
        "Modelos duplicados no ranking.",
    )

    exigir(
        set(df["modelo"].to_list())
        == set(previsoes),
        "Ranking e previsoes incompativeis.",
    )

    exigir(
        (
            df["n_validacoes"] == 4
        ).all(),
        "Validacoes incompletas.",
    )

    baseline = df.filter(
        pl.col("modelo") == "baseline"
    ).row(
        0,
        named=True,
    )

    df = df.with_columns([

        (
            pl.col("mae_medio")
            - baseline["mae_medio"]
        )
        .alias("delta_mae_baseline"),

        (
            pl.col("rmse_medio")
            - baseline["rmse_medio"]
        )
        .alias("delta_rmse_baseline"),

        (
            pl.col("r2_medio")
            - baseline["r2_medio"]
        )
        .alias("delta_r2_baseline"),

    ])

    df = df.sort([

        "mae_medio",

        "rmse_medio",

    ])

    salvar_csv(
        df,
        "03_ranking_validacoes.csv",
    )

    imprimir(

        df.select([

            "modelo",

            "mae_medio",

            "rmse_medio",

            "r2_medio",

            "tempo_treino_medio",

        ])

    )

    return df


# ============================================================
# 11 — ESTABILIDADE TEMPORAL DESCRITIVA
# ============================================================

def consolidar_estabilidade_temporal(
    reports,
    previsoes,
):

    fontes = [

        (
            "baseline",

            reports
            / "baselines_longitudinais"
            / "01_metricas_completas.csv",

            {

                "modelo":
                    OFFSET_FEATURE,

            },

        ),

        (
            "ridge",

            reports
            / "modelos_lineares_regularizados_v2"
            / "04_ablacao_metricas.csv",

            {

                "especificacao": "M7",

                "estrategia": "expostos",

                "algoritmo": "ridge",

                "alpha": 0.001,

                "variante":
                    "limitada_exposicao",

            },

        ),

        (
            "binomial",

            reports
            / "modelo_binomial_regularizado"
            / "04_ablacao_metricas.csv",

            {

                "especificacao": "M7",

                "alpha": 0.1,

            },

        ),

        (
            "h4",

            reports
            / "modelo_hibrido_risco_corrigido"
            / "04_validacao_corrigida_metricas.csv",

            {

                "especificacao": "H4",

                "alpha": 0.001,

                "gamma": 0.5,

            },

        ),

        (
            "h5",

            reports
            / "modelo_hibrido_risco_corrigido"
            / "04_validacao_corrigida_metricas.csv",

            {

                "especificacao": "H5",

                "alpha": 0.01,

                "gamma": 0.0,

            },

        ),

    ]

    tabelas = []

    for modelo, caminho, filtros in fontes:

        if modelo not in previsoes:

            continue

        if not caminho.is_file():

            avisar(
                f"Serie temporal ausente: {caminho}"
            )

            continue

        df = ler_csv(
            caminho
        )

        try:

            df = filtrar_configuracao(
                df,
                filtros,
                caminho.name,
            )

            df = df.filter(
                pl.col("ano_alvo").is_in(
                    ANOS_VALIDACAO
                )
            )

            exigir(
                df.height == 4
                and df["ano_alvo"].n_unique() == 4,
                "Serie temporal incompleta.",
            )

            tabelas.append(

                df.select([

                    pl.lit(
                        modelo
                    ).alias("modelo"),

                    "ano_alvo",

                    "mae",

                    "rmse",

                    "r2",

                    "vies",

                ])

            )

        except Exception as erro:

            avisar(
                f"Estabilidade {modelo}: {erro}"
            )

    caminho = (

        reports

        / "modelos_arvores"

        / "04_validacao_completa_metricas.csv"

    )

    if caminho.is_file():

        df = ler_csv(
            caminho
        )

        coluna_familia = next(

            (
                c

                for c in [
                    "familia",
                    "algoritmo",
                    "modelo",
                ]

                if c in df.columns
            ),

            None,

        )

        if coluna_familia is not None:

            for modelo in [
                "arvore",
                "catboost",
            ]:

                g = df.filter(

                    pl.col(
                        coluna_familia
                    )
                    .cast(pl.String)
                    .str.to_lowercase()
                    .str.contains(
                        "arvore|tree"
                        if modelo == "arvore"
                        else "catboost"
                    )

                    & pl.col(
                        "ano_alvo"
                    ).is_in(
                        ANOS_VALIDACAO
                    )

                )

                if (

                    g.height == 4

                    and g["ano_alvo"].n_unique() == 4

                ):

                    tabelas.append(

                        g.select([

                            pl.lit(
                                modelo
                            ).alias("modelo"),

                            "ano_alvo",

                            "mae",

                            "rmse",

                            "r2",

                            "vies",

                        ])

                    )

                else:

                    avisar(
                        f"Serie temporal incompleta: {modelo}"
                    )

    exigir(
        len(tabelas) > 0,
        "Nenhuma serie temporal recuperada.",
    )

    temporal = pl.concat(
        tabelas,
        how="vertical_relaxed",
    )

    # Acrescenta o retrospectivo de 2024
    # usando a tabela recalculada.

    retrospectivo = pl.read_csv(

        OUT_DIR

        / "02_comparacao_final_2024.csv"

    )

    retro = retrospectivo.select([

        "modelo",

        pl.lit(
            ANO_RETROSPECTIVO
        ).alias("ano_alvo"),

        "mae",

        "rmse",

        "r2",

        "vies",

    ])

    temporal = pl.concat(
        [
            temporal,
            retro,
        ],
        how="vertical_relaxed",
    )

    referencia = (

        temporal

        .filter(
            pl.col("modelo") == "baseline"
        )

        .select([

            "ano_alvo",

            pl.col(
                "mae"
            ).alias("mae_baseline"),

            pl.col(
                "rmse"
            ).alias("rmse_baseline"),

            pl.col(
                "r2"
            ).alias("r2_baseline"),

        ])

    )

    temporal = (

        temporal

        .join(
            referencia,
            on="ano_alvo",
            how="left",
            validate="m:1",
        )

        .with_columns([

            (
                pl.col("mae")
                - pl.col("mae_baseline")
            )
            .alias("delta_mae"),

            (
                pl.col("rmse")
                - pl.col("rmse_baseline")
            )
            .alias("delta_rmse"),

            (
                pl.col("r2")
                - pl.col("r2_baseline")
            )
            .alias("delta_r2"),

            pl.when(
                pl.col("ano_alvo")
                == ANO_RETROSPECTIVO
            )
            .then(
                pl.lit("retrospectivo")
            )
            .otherwise(
                pl.lit("validacao")
            )
            .alias("papel"),

        ])

        .sort([
            "modelo",
            "ano_alvo",
        ])

    )

    salvar_csv(
        temporal,
        "04_estabilidade_temporal.csv",
    )

    resumo = (

        temporal

        .filter(
            pl.col("ano_alvo").is_in(
                ANOS_VALIDACAO
            )
        )

        .group_by("modelo")

        .agg([

            pl.len()
            .alias("n_anos"),

            pl.col("mae")
            .mean()
            .alias("mae_medio"),

            pl.col("mae")
            .std()
            .alias("mae_dp_entre_anos"),

            pl.col("mae")
            .min()
            .alias("mae_minimo"),

            pl.col("mae")
            .max()
            .alias("mae_maximo"),

            (
                pl.col("delta_mae") < 0
            )
            .sum()
            .alias("anos_superou_baseline_mae"),

            (
                pl.col("delta_rmse") < 0
            )
            .sum()
            .alias("anos_superou_baseline_rmse"),

            (
                pl.col("delta_r2") > 0
            )
            .sum()
            .alias("anos_superou_baseline_r2"),

        ])

        .sort("mae_medio")

    )

    salvar_csv(
        resumo,
        "05_resumo_estabilidade.csv",
    )

    return temporal, resumo


# ============================================================
# 12 — EQUIDADE E DESEMPENHO POR GRUPO
# ============================================================

def diagnosticar_equidade(
    base,
    previsoes,
):

    dados = base.select(

        unicos([

            *KEYS,

            *DIMENSOES,

            TARGET_TADA,

            TARGET_D,

            "QT_PERMANENCIA",

            "QT_INGRESSANTE",

            "exposicao",

        ])

    ).to_pandas()

    registros = []

    dados["exposto"] = (
        dados["QT_PERMANENCIA"] > 0
    )

    for modelo, tada in previsoes.items():

        dados["pred"] = tada

        dados["erro"] = (
            dados["pred"]
            - dados[TARGET_TADA]
        )

        dados["abs_erro"] = (
            dados["erro"].abs()
        )

        dados["erro2"] = (
            dados["erro"] ** 2
        )

        risco = risco_implicito(

            tada,

            dados[
                "exposicao"
            ].to_numpy(),

            dados[
                "exposto"
            ].to_numpy(),

        )

        dados["d_pred"] = (

            dados[
                "QT_PERMANENCIA"
            ].to_numpy()

            * risco

        )

        for dimensao in DIMENSOES:

            grupos = dados.groupby(

                dimensao,

                dropna=False,

                observed=True,

            )

            for grupo, g in grupos:

                exp = g[
                    g["exposto"]
                ]

                n = len(g)

                n_exp = len(exp)

                d_obs = g[
                    TARGET_D
                ].sum()

                d_pred = g[
                    "d_pred"
                ].sum()

                registros.append({

                    "modelo": modelo,

                    "dimensao":
                        dimensao,

                    "grupo":

                        "Ausente"

                        if pd.isna(grupo)

                        else str(grupo),

                    "n":
                        n,

                    "n_expostos":
                        n_exp,

                    "grupo_pequeno":
                        n < MIN_GRUPO,

                    "grupo_exposto_pequeno":
                        n_exp < MIN_GRUPO,

                    "mae":
                        g["abs_erro"].mean(),

                    "rmse":
                        np.sqrt(
                            g["erro2"].mean()
                        ),

                    "vies":
                        g["erro"].mean(),

                    "mae_expostos":
                        exp["abs_erro"].mean()
                        if n_exp > 0
                        else None,

                    "rmse_expostos":
                        np.sqrt(
                            exp["erro2"].mean()
                        )
                        if n_exp > 0
                        else None,

                    "vies_expostos":
                        exp["erro"].mean()
                        if n_exp > 0
                        else None,

                    "tada_observada":
                        g[TARGET_TADA].mean(),

                    "tada_prevista":
                        g["pred"].mean(),

                    "pct_zero_estrutural":
                        100 * (
                            1 - n_exp / n
                        ),

                    "mae_ponderado":
                        np.average(
                            g["abs_erro"],
                            weights=g[
                                "QT_INGRESSANTE"
                            ],
                        ),

                    "desistentes_observados":
                        d_obs,

                    "desistentes_previstos":
                        d_pred,

                    "vies_pct_desistentes":
                        divisao_segura(
                            100 * (
                                d_pred - d_obs
                            ),
                            d_obs,
                        ),

                })

        logger.info(
            "Equidade concluida: %s",
            modelo,
        )

    df = pl.from_pandas(
        pd.DataFrame(
            registros
        )
    )

    salvar_csv(
        df,
        "06_equidade_grupos.csv",
    )

    # --------------------------------------------------------
    # Comparacao com baseline
    # --------------------------------------------------------

    baseline = (

        df

        .filter(
            pl.col("modelo")
            == "baseline"
        )

        .select([

            "dimensao",

            "grupo",

            pl.col("mae")
            .alias("mae_baseline"),

            pl.col("mae_expostos")
            .alias("mae_expostos_baseline"),

        ])

    )

    comparacao = (

        df

        .join(

            baseline,

            on=[

                "dimensao",

                "grupo",

            ],

            how="left",

            validate="m:1",

        )

        .with_columns([

            (
                pl.col("mae")
                - pl.col("mae_baseline")
            )
            .alias("delta_mae"),

            (
                pl.col("mae_expostos")
                - pl.col(
                    "mae_expostos_baseline"
                )
            )
            .alias("delta_mae_expostos"),

        ])

    )

    salvar_csv(
        comparacao,
        "07_equidade_vs_baseline.csv",
    )

    # --------------------------------------------------------
    # Disparidades descritivas entre grupos
    # --------------------------------------------------------

    disparidades = []

    for modelo in previsoes:

        for dimensao in DIMENSOES:

            # Faixa observada e diagnostico
            # de erro, nao grupo de equidade.

            if dimensao == "faixa_tada_observada":

                continue

            for metrica, coluna_n in [

                ("mae", "n"),

                (
                    "mae_expostos",
                    "n_expostos",
                ),

            ]:

                g = df.filter(

                    (
                        pl.col("modelo")
                        == modelo
                    )

                    & (
                        pl.col("dimensao")
                        == dimensao
                    )

                    & (
                        pl.col(coluna_n)
                        >= MIN_GRUPO
                    )

                    & pl.col(
                        metrica
                    ).is_not_null()

                ).sort(metrica)

                if g.height < 2:

                    continue

                menor = g.row(
                    0,
                    named=True,
                )

                maior = g.row(
                    -1,
                    named=True,
                )

                minimo = menor[
                    metrica
                ]

                maximo = maior[
                    metrica
                ]

                disparidades.append({

                    "modelo":
                        modelo,

                    "dimensao":
                        dimensao,

                    "metrica":
                        metrica,

                    "n_grupos":
                        g.height,

                    "grupo_menor_erro":
                        menor["grupo"],

                    "grupo_maior_erro":
                        maior["grupo"],

                    "erro_minimo":
                        minimo,

                    "erro_maximo":
                        maximo,

                    "diferenca":
                        maximo - minimo,

                    "razao":
                        maximo / minimo
                        if minimo > EPS
                        else None,

                })

    salvar_csv(

        pl.DataFrame(
            disparidades
        ),

        "08_equidade_disparidades.csv",

    )

    salvar_json(

        {

            "minimo_grupo":
                MIN_GRUPO,

            "nota": (

                "Diagnosticos descritivos "
                "de disparidades preditivas "
                "no universo retrospectivo. "

                "Grupos pequenos sao sinalizados. "

                "As metricas sao apresentadas "
                "para a populacao completa e "
                "separadamente para os expostos. "

                "Diferencas entre grupos podem "
                "refletir composicao, exposicao "
                "e heterogeneidade dos cursos. "

                "Nao constituem evidencia causal "
                "de discriminacao."

            ),

        },

        "08_nota_equidade.json",

    )

    return df


# ============================================================
# 13 — ERROS EXTREMOS
# ============================================================

def diagnosticar_extremos(
    base,
    previsoes,
):

    y = arr(
        base,
        TARGET_TADA,
    )

    resumo = []

    casos = []

    for modelo, tada in previsoes.items():

        erro = tada - y

        abs_erro = np.abs(
            erro
        )

        resumo.append({

            "modelo": modelo,

            "n":
                len(y),

            "n_subestimacoes":
                int(
                    (erro < 0).sum()
                ),

            "n_superestimacoes":
                int(
                    (erro > 0).sum()
                ),

            "n_previsoes_exatas":
                int(
                    (erro == 0).sum()
                ),

            "n_erro_ge_10pp":
                int(
                    (abs_erro >= 10).sum()
                ),

            "n_erro_ge_20pp":
                int(
                    (abs_erro >= 20).sum()
                ),

            "n_erro_ge_50pp":
                int(
                    (abs_erro >= 50).sum()
                ),

            "p50":
                np.quantile(
                    abs_erro,
                    0.50,
                ),

            "p90":
                np.quantile(
                    abs_erro,
                    0.90,
                ),

            "p95":
                np.quantile(
                    abs_erro,
                    0.95,
                ),

            "p99":
                np.quantile(
                    abs_erro,
                    0.99,
                ),

            "erro_maximo":
                abs_erro.max(),

        })

        df = base.with_columns([

            pl.lit(
                modelo
            ).alias("modelo"),

            pl.Series(
                "tada_prevista",
                tada,
            ),

            pl.Series(
                "erro",
                erro,
            ),

            pl.Series(
                "erro_absoluto",
                abs_erro,
            ),

        ])

        casos.append(

            df.sort(

                [
                    "erro_absoluto",
                    *KEYS,
                ],

                descending=[

                    True,

                    *[False]
                    * len(KEYS),

                ],

            )

            .head(TOP_ERROS)

        )

    salvar_csv(

        pl.DataFrame(resumo),

        "09_resumo_erros_extremos.csv",

    )

    salvar_csv(

        pl.concat(
            casos,
            how="vertical_relaxed",
        ),

        "10_casos_extremos.csv",

    )


# ============================================================
# 14 — CALIBRACAO
# ============================================================

def diagnosticar_calibracao(
    base,
    previsoes,
):

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    e = arr(
        base,
        "exposicao",
    )

    d = arr(
        base,
        TARGET_D,
    )

    ativos = p > 0

    registros = []

    for modelo, tada in previsoes.items():

        risco = risco_implicito(
            tada,
            e,
            ativos,
        )

        q = risco[ativos]

        pa = p[ativos]

        da = d[ativos]

        # Intervalos de mesma largura.
        # O risco igual a 1 pertence
        # ao ultimo intervalo.

        bins = np.minimum(

            np.floor(
                q * 10
            ).astype(int),

            9,

        )

        for j in range(10):

            mask = bins == j

            n = int(
                mask.sum()
            )

            if n == 0:

                continue

            total_p = pa[
                mask
            ].sum()

            previsto = np.sum(

                pa[mask]

                * q[mask]

            )

            observado = da[
                mask
            ].sum()

            registros.append({

                "modelo":
                    modelo,

                "faixa":
                    j + 1,

                "limite_inferior":
                    j / 10,

                "limite_superior":
                    (j + 1) / 10,

                "n_trajetorias":
                    n,

                "n_expostos":
                    total_p,

                "desistentes_observados":
                    observado,

                "desistentes_previstos":
                    previsto,

                "risco_observado":
                    observado / total_p,

                "risco_previsto":
                    previsto / total_p,

                "erro_calibracao":
                    (
                        previsto
                        - observado
                    ) / total_p,

                "grupo_pequeno":
                    n < MIN_GRUPO,

            })

    df = pl.DataFrame(
        registros
    )

    salvar_csv(
        df,
        "11_calibracao_risco.csv",
    )

    ece = (

        df

        .group_by("modelo")

        .agg([

            (

                (

                    pl.col(
                        "erro_calibracao"
                    ).abs()

                    * pl.col(
                        "n_expostos"
                    )

                ).sum()

                / pl.col(
                    "n_expostos"
                ).sum()

            )
            .alias(
                "ece_ponderado_exposicao"
            ),

        ])

        .sort(
            "ece_ponderado_exposicao"
        )

    )

    salvar_csv(
        ece,
        "12_resumo_calibracao.csv",
    )

    # --------------------------------------------------------
    # Calibracao por idade da coorte
    # --------------------------------------------------------

    tabelas = []

    for modelo, tada in previsoes.items():

        risco = risco_implicito(
            tada,
            e,
            ativos,
        )

        g = (

            base

            .select([

                "idade_coorte",

                "QT_PERMANENCIA",

                TARGET_TADA,

                TARGET_D,

            ])

            .with_columns([

                pl.Series(
                    "tada_prevista",
                    tada,
                ),

                pl.Series(
                    "desistentes_previstos",
                    p * risco,
                ),

            ])

            .group_by(
                "idade_coorte"
            )

            .agg([

                pl.len()
                .alias("n"),

                pl.col(
                    "QT_PERMANENCIA"
                )
                .sum()
                .alias("n_expostos"),

                pl.col(
                    TARGET_D
                )
                .sum()
                .alias(
                    "desistentes_observados"
                ),

                pl.col(
                    "desistentes_previstos"
                ).sum(),

                pl.col(
                    TARGET_TADA
                )
                .mean()
                .alias(
                    "tada_observada"
                ),

                pl.col(
                    "tada_prevista"
                ).mean(),

                (
                    pl.col("tada_prevista")
                    - pl.col(TARGET_TADA)
                )
                .abs()
                .mean()
                .alias("mae"),

            ])

            .with_columns(

                pl.lit(
                    modelo
                ).alias("modelo")

            )

        )

        tabelas.append(g)

    salvar_csv(

        pl.concat(
            tabelas,
            how="vertical_relaxed",
        ).sort([

            "modelo",

            "idade_coorte",

        ]),

        "12_calibracao_por_idade.csv",

    )

    return df


# ============================================================
# 15 — CENARIOS OPERACIONAIS
# ============================================================

def ordem_decrescente(score):

    # A base foi ordenada pelas chaves.
    # A ordenacao estavel torna o
    # desempate deterministico.

    return np.argsort(
        -score,
        kind="stable",
    )


def diagnosticar_operacao(
    base,
    previsoes,
):

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    e = arr(
        base,
        "exposicao",
    )

    y = arr(
        base,
        TARGET_TADA,
    )

    d = arr(
        base,
        TARGET_D,
    )

    elegiveis = np.flatnonzero(
        p > 0
    )

    pa = p[elegiveis]

    da = d[elegiveis]

    ya = y[elegiveis]

    qa = da / pa

    n_elegiveis = len(
        elegiveis
    )

    total_d = da.sum()

    rankings_reais = {

        "tada":
            ordem_decrescente(ya),

        "risco":
            ordem_decrescente(qa),

        "contagem":
            ordem_decrescente(da),

    }

    registros = []

    selecionados = []

    for modelo, tada in previsoes.items():

        risco = risco_implicito(
            tada,
            e,
            p > 0,
        )

        d_pred = p * risco

        scores = {

            "tada":
                tada[elegiveis],

            "risco":
                risco[elegiveis],

            "contagem":
                d_pred[elegiveis],

        }

        for criterio, score in scores.items():

            ranking = ordem_decrescente(
                score
            )

            ranking_real = rankings_reais[
                criterio
            ]

            for capacidade in CAPACIDADES:

                k = min(

                    n_elegiveis,

                    math.ceil(
                        capacidade
                        * n_elegiveis
                    ),

                )

                idx_local = ranking[
                    :k
                ]

                idx = elegiveis[
                    idx_local
                ]

                top_real = ranking_real[
                    :k
                ]

                overlap = np.intersect1d(

                    idx_local,

                    top_real,

                ).size

                oracle_idx = rankings_reais[
                    "contagem"
                ][:k]

                oracle_d = da[
                    oracle_idx
                ].sum()

                abrangidos = da[
                    idx_local
                ].sum()

                g = base[
                    idx.tolist()
                ]

                cursos_distintos = (

                    g.select(

                        pl.struct([

                            "CO_IES",

                            "CO_CURSO",

                        ]).n_unique()

                    ).item()

                )

                ies_distintas = g[
                    "CO_IES"
                ].n_unique()

                limiar = float(
                    score[
                        idx_local[-1]
                    ]
                )

                registros.append({

                    "modelo":
                        modelo,

                    "criterio":
                        criterio,

                    "fracao_capacidade":
                        capacidade,

                    "n_elegiveis":
                        n_elegiveis,

                    "k_trajetorias":
                        k,

                    "n_ies_distintas":
                        ies_distintas,

                    "n_cursos_distintos":
                        cursos_distintos,

                    "limiar_score_top_k":
                        limiar,

                    "n_empates_no_limiar":
                        int(
                            (score == limiar).sum()
                        ),

                    "n_permanentes_selecionados":
                        float(
                            pa[idx_local].sum()
                        ),

                    "tada_observada_media":
                        float(
                            ya[idx_local].mean()
                        ),

                    "tada_prevista_media":
                        float(
                            tada[idx].mean()
                        ),

                    "risco_observado_ponderado":
                        divisao_segura(
                            abrangidos,
                            pa[idx_local].sum(),
                        ),

                    "desistentes_observados":
                        float(abrangidos),

                    "desistentes_previstos":
                        float(
                            d_pred[idx].sum()
                        ),

                    "pct_desistentes_observados":
                        divisao_segura(
                            100 * abrangidos,
                            total_d,
                        ),

                    "pct_sobreposicao_top_k_real":
                        float(
                            100 * overlap / k
                        ),

                    "oracle_desistentes":
                        float(oracle_d),

                    "pct_oracle":
                        divisao_segura(
                            100 * abrangidos,
                            oracle_d,
                        ),

                })

                if modelo in [

                    MODELO_PRINCIPAL,

                    "arvore",

                ]:

                    selecionados.append(

                        g.select(KEYS)

                        .with_columns([

                            pl.lit(
                                modelo
                            )
                            .alias("modelo"),

                            pl.lit(
                                criterio
                            )
                            .alias("criterio"),

                            pl.lit(
                                capacidade
                            )
                            .alias(
                                "fracao_capacidade"
                            ),

                            pl.Series(

                                "posicao",

                                np.arange(
                                    1,
                                    k + 1,
                                ),

                            ),

                            pl.Series(

                                "score",

                                score[idx_local],

                            ),

                        ])

                    )

        logger.info(
            "Operacao concluida: %s",
            modelo,
        )

    df = pl.DataFrame(
        registros
    )

    referencia = (

        df

        .filter(
            pl.col("modelo")
            == "baseline"
        )

        .select([

            "criterio",

            "fracao_capacidade",

            pl.col(
                "desistentes_observados"
            )
            .alias(
                "desistentes_baseline"
            ),

            pl.col(
                "pct_desistentes_observados"
            )
            .alias(
                "pct_desistentes_baseline"
            ),

        ])

    )

    df = (

        df

        .join(

            referencia,

            on=[

                "criterio",

                "fracao_capacidade",

            ],

            how="left",

            validate="m:1",

        )

        .with_columns([

            (
                pl.col(
                    "desistentes_observados"
                )
                - pl.col(
                    "desistentes_baseline"
                )
            )
            .alias(
                "ganho_desistentes_abrangidos"
            ),

            (
                pl.col(
                    "pct_desistentes_observados"
                )
                - pl.col(
                    "pct_desistentes_baseline"
                )
            )
            .alias(
                "ganho_abrangencia_pp"
            ),

        ])

        .sort([

            "criterio",

            "fracao_capacidade",

            "modelo",

        ])

    )

    exigir(

        df.height

        == len(previsoes)

        * 3

        * len(CAPACIDADES),

        "Quantidade de cenarios incorreta.",

    )

    salvar_csv(
        df,
        "13_cenarios_operacionais.csv",
    )

    salvar_parquet(

        pl.concat(

            selecionados,

            how="vertical_relaxed",

        ),

        "14_trajetorias_priorizadas.parquet",

    )

    salvar_json(

        {

            "capacidades":
                CAPACIDADES,

            "criterios": {

                "tada":
                    "Taxa anual prevista",

                "risco":
                    "Risco condicional previsto",

                "contagem":
                    "Desistentes esperados",

            },

            "populacao":
                "Trajetorias expostas",

            "desempate":
                KEYS,

            "unidade_capacidade":
                "Numero de trajetorias",

            "nota": (

                "Abrangencia retrospectiva nao "
                "equivale a desistencias evitadas. "

                "O custo de investigar trajetorias "
                "pode variar com o porte. "

                "As capacidades sao ilustrativas. "

                "O limiar de escore depende "
                "da capacidade e do universo "
                "de trajetorias elegiveis. "

                "Empates sao resolvidos "
                "deterministicamente pelas chaves. "

                "O oracle utiliza os resultados "
                "observados e nao constitui "
                "uma regra operacional disponivel."

            ),

        },

        "14_nota_operacional.json",

    )

    return df


# ============================================================
# 16 — CONSOLIDACAO DAS ABLACOES
# ============================================================

def consolidar_ablacoes(
    reports,
    previsoes,
):

    fontes = [

        (

            "lineares",

            reports
            / "modelos_lineares_regularizados_v2"
            / "05_ablacao_ranking.csv",

            "24",

            False,

        ),

        (

            "binomial",

            reports
            / "modelo_binomial_regularizado"
            / "05_ablacao_ranking.csv",

            "25",

            False,

        ),

        (

            "hibrido_original",

            reports
            / "modelo_hibrido_risco"
            / "05_ablacao_ranking.csv",

            "26",

            True,

        ),

        (

            "hibrido_corrigido",

            reports
            / "modelo_hibrido_risco_corrigido"
            / "05_validacao_corrigida_ranking.csv",

            "26b",

            False,

        ),

    ]

    tabelas = []

    for familia, caminho, script, preliminar in fontes:

        if not caminho.is_file():

            if (

                familia == "lineares"

                and "ridge" not in previsoes

            ):

                continue

            if familia == "hibrido_original":

                avisar(
                    "Ablacao historica do 26 ausente."
                )

                continue

            raise FileNotFoundError(
                caminho
            )

        df = ler_csv(
            caminho
        )

        exigir(

            {

                "especificacao",

                "mae_medio",

                "rmse_medio",

                "r2_medio",

            }.issubset(
                df.columns
            ),

            (
                "Ranking de ablacao "
                f"incompativel: {caminho}"
            ),

        )

        df = df.with_columns([

            pl.lit(
                familia
            )
            .alias("familia_ablacao"),

            pl.lit(
                script
            )
            .alias("script_origem"),

            pl.lit(
                preliminar
            )
            .alias("offset_preliminar"),

        ])

        tabelas.append(df)

    completo = pl.concat(

        tabelas,

        how="diagonal_relaxed",

    )

    salvar_csv(
        completo,
        "15_ablacao_completa.csv",
    )

    # --------------------------------------------------------
    # Configuracoes fixas
    # --------------------------------------------------------

    comparaveis = []

    for df in tabelas:

        familia = df[
            "familia_ablacao"
        ][0]

        if "elegivel_todos" in df.columns:

            df = df.filter(

                pl.col(
                    "elegivel_todos"
                ).cast(pl.Boolean)

            )

        if "n_validacoes" in df.columns:

            df = df.filter(

                pl.col(
                    "n_validacoes"
                ) == 4

            )

        if familia == "lineares":

            df = df.filter(

                (
                    pl.col("algoritmo")
                    == "ridge"
                )

                & (
                    pl.col("estrategia")
                    == "expostos"
                )

                & (
                    pl.col("variante")
                    == "limitada_exposicao"
                )

                & (

                    (
                        pl.col("alpha")
                        - 0.001
                    ).abs()

                    < 1e-9

                )

            )

            df = df.with_columns(

                pl.lit(
                    "Ridge alpha=0.001"
                )
                .alias("serie_ablacao")

            )

        elif familia == "binomial":

            df = df.filter(

                (
                    pl.col("alpha")
                    - 0.1
                ).abs()

                < 1e-9

            )

            df = df.with_columns(

                pl.lit(
                    "Binomial alpha=0.1"
                )
                .alias("serie_ablacao")

            )

        elif familia == "hibrido_original":

            df = df.filter(

                (

                    (
                        pl.col("alpha")
                        - 0.01
                    ).abs()

                    < 1e-9

                )

                & (
                    pl.col("gamma")
                    == 0
                )

            )

            df = df.with_columns(

                pl.lit(
                    "Hibrido original alpha=0.01 gamma=0"
                )
                .alias("serie_ablacao")

            )

        else:

            df = df.with_columns(

                pl.lit(
                    "Finalistas corrigidos"
                )
                .alias("serie_ablacao")

            )

        comparaveis.append(df)

    df = pl.concat(

        comparaveis,

        how="diagonal_relaxed",

    )

    salvar_csv(

        df,

        "16_ablacao_configuracoes_fixas.csv",

    )

    salvar_json(

        {

            "nota": (

                "Ablacoes dos scripts 24 e 25 "
                "consolidadas em configuracoes fixas. "

                "A ablacao original do hibrido "
                "permanece historica e preliminar "
                "quanto ao offset temporal. "

                "H4 e H5 corrigidos possuem "
                "hiperparametros diferentes. "

                "Nao constituem uma ablacao "
                "isolada do offset. "

                "As comparacoes de especificacoes "
                "nao possuem interpretacao causal."

            ),

        },

        "16_nota_ablacao.json",

    )

    return df


# ============================================================
# 17 — SELECAO DEFINITIVA DO MODELO
# ============================================================

def selecionar_modelo(
    ranking,
    retrospectivo,
):

    escolhido = ranking.row(
        0,
        named=True,
    )

    exigir(

        escolhido["modelo"]
        == MODELO_PRINCIPAL,

        (
            "Modelo principal diverge da "
            "selecao por validacao temporal. "
            "Revisao metodologica necessaria."
        ),

    )

    resultado = (

        retrospectivo

        .filter(

            pl.col("modelo")
            == MODELO_PRINCIPAL

        )

        .row(
            0,
            named=True,
        )

    )

    selecao = {

        "modelo":
            MODELO_PRINCIPAL,

        "nome_modelo":
            NOMES_MODELOS[
                MODELO_PRINCIPAL
            ],

        "modelo_id":
            MODELOS[
                MODELO_PRINCIPAL
            ]["id"],

        "especificacao":
            "M7",

        "criterio_selecao":
            "Menor MAE medio 2020-2023",

        "desempate":
            "Menor RMSE medio",

        "ano_retrospectivo":
            ANO_RETROSPECTIVO,

        "hiperparametros": {

            "iterations": 250,

            "depth": 7,

            "learning_rate": 0.08,

            "l2_leaf_reg": 10.0,

        },

        "metricas_validacao":
            escolhido,

        "metricas_retrospectivas":
            resultado,

        "modelo_operacional_comparativo":
            "arvore",

        "criterio_padrao_mvp":
            "tada",

        "criterios_alternativos": [

            "risco",

            "contagem",

        ],

        "capacidade_padrao_ilustrativa":
            0.05,

        "selecao_usou_2024":
            False,

        "capacidade_validada_demandante":
            False,

        "nota": (

            "CatBoost selecionado para previsao "
            "de taxas pelo desempenho medio "
            "nas validacoes temporais. "

            "A arvore permanece como "
            "alternativa comparativa. "

            "Os resultados de 2024 "
            "sao retrospectivos e nao "
            "constituem teste externo "
            "independente. "

            "O criterio e a capacidade "
            "de uso devem ser validados "
            "com o demandante."

        ),

    }

    salvar_json(

        selecao,

        "17_modelo_selecionado.json",

    )

    return selecao


# ============================================================
# 18 — EXPORTACAO DA BASE RETROSPECTIVA
# ============================================================

def exportar_base_retrospectiva(
    base,
    previsoes,
):

    p = arr(
        base,
        "QT_PERMANENCIA",
    )

    e = arr(
        base,
        "exposicao",
    )

    y = arr(
        base,
        TARGET_TADA,
    )

    ativos = p > 0

    saida = base.select(

        unicos([

            *KEYS,

            "ANO_ALVO",

            "CO_REGIAO",

            "CO_UF",

            "CO_MUNICIPIO",

            "CO_CINE_AREA_GERAL",

            "CO_CINE_ROTULO",

            "TP_MODALIDADE_ENSINO",

            "TP_CATEGORIA_ADMINISTRATIVA",

            "TP_ORGANIZACAO_ACADEMICA",

            "TP_GRAU_ACADEMICO",

            "idade_coorte",

            "porte_coorte",

            "QT_INGRESSANTE",

            "QT_PERMANENCIA",

            "exposicao",

            TARGET_TADA,

            TARGET_D,

            TARGET_Q,

            TARGET_REC,

            "FLAG_TADA_ACIMA_EXPOSICAO",

        ])

    )

    colunas = []

    for modelo, tada in previsoes.items():

        q = risco_implicito(
            tada,
            e,
            ativos,
        )

        q_export = q.copy()

        q_export[~ativos] = np.nan

        colunas.extend([

            pl.Series(

                f"tada_{modelo}",

                tada,

            ),

            pl.Series(

                f"risco_{modelo}",

                q_export,

            ).fill_nan(None),

            pl.Series(

                f"desistentes_{modelo}",

                p * q,

            ),

            pl.Series(

                f"erro_{modelo}",

                tada - y,

            ),

        ])

    saida = saida.with_columns(
        colunas
    )

    salvar_parquet(

        saida,

        "18_base_retrospectiva_2024.parquet",

    )

    return saida


# ============================================================
# 19 — PREPARACAO DAS ENTRADAS PARA O MVP
# ============================================================

def localizar_modelo_catboost(
    reports,
):

    cfg = MODELOS[
        MODELO_PRINCIPAL
    ]

    pasta = (

        reports

        / cfg["diretorio"]

        / "modelos"

    )

    candidatos = [

        p.resolve()

        for p in pasta.glob(

            f"*{cfg['id']}*"

        )

        if p.is_file()

        and p.suffix.lower() in [

            ".joblib",

            ".cbm",

            ".pkl",

        ]

    ]

    exigir(
        len(candidatos) > 0,
        "Modelo CatBoost serializado ausente.",
    )

    for p in candidatos:

        registrar_arquivo(p)

    return candidatos


def recuperar_features_m7(
    reports,
    contrato,
):

    pasta = (

        reports

        / "modelos_arvores"

    )

    caminhos = [

        pasta
        / "00_especificacoes_features.json",

        pasta
        / "00_configuracao_execucao.json",

    ]

    for caminho in caminhos:

        if not caminho.is_file():

            continue

        cfg = ler_json(
            caminho
        )

        candidatos = [

            cfg.get("M7"),

            cfg.get(
                "specs", {}
            ).get("M7"),

            cfg.get(
                "especificacoes", {}
            ).get("M7"),

            cfg.get(
                "features", {}
            ).get("M7")

            if isinstance(
                cfg.get("features"),
                dict,
            )

            else None,

        ]

        for candidato in candidatos:

            if isinstance(
                candidato,
                dict,
            ):

                candidato = candidato.get(
                    "features"
                )

            if (

                isinstance(
                    candidato,
                    list,
                )

                and len(candidato) == 163

                and all(
                    isinstance(c, str)
                    for c in candidato
                )

            ):

                return candidato

    # Fallback de recuperacao da
    # especificacao previamente definida.
    # Nao estima nem seleciona features.

    m0 = [

        "TADA",

        "QT_INGRESSANTE",

        "ANO_ORIGEM",

        "NU_ANO_INGRESSO",

        "CO_REGIAO",

        "CO_UF",

        "CO_CINE_AREA_GERAL",

        "TP_CATEGORIA_ADMINISTRATIVA",

        "TP_ORGANIZACAO_ACADEMICA",

        "TP_GRAU_ACADEMICO",

        "TP_MODALIDADE_ENSINO",

    ]

    m1 = m0 + [

        "idade_coorte",

        "exposicao",

        "zero_estrutural",

        "QT_PERMANENCIA",

        "log_QT_PERMANENCIA",

    ]

    m2 = m1 + [

        "TAP",

        "TDA",

        "TCA",

        "QT_DESISTENCIA",

        "QT_CONCLUINTE",

        "log_QT_INGRESSANTE",

        "log_QT_DESISTENCIA",

        "log_QT_CONCLUINTE",

        "risco_atual",

    ]

    autorizadas = contrato[
        "features_autorizadas"
    ]

    dinamicas = [

        c

        for c in autorizadas

        if any(

            termo in c

            for termo in [

                "_lag1",

                "_lag2",

                "_lag3",

                "_delta1",

                "_media3",

                "_inclinacao2",

            ]

        )

    ]

    m4 = m2 + dinamicas + [

        "CO_MUNICIPIO",

        "CO_CINE_ROTULO",

    ]

    historicas = [

        c

        for c in autorizadas

        if c.startswith("hist_")

    ]

    features = unicos(
        m4 + historicas
    )

    exigir(
        len(features) == 163,
        "Nao foi possivel recuperar M7.",
    )

    avisar(

        "M7 recuperada pelo contrato 09. "

        "A ordem exata de entrada devera "

        "ser confirmada pelo modelo "

        "serializado no script 32."

    )

    return features


def exportar_entradas_mvp(
    gold,
    reports,
    contrato,
):

    features = recuperar_features_m7(
        reports,
        contrato,
    )

    autorizadas = set(
        contrato[
            "features_autorizadas"
        ]
    )

    proibidas = set(

        contrato[
            "alvos_e_controles_proibidos"
        ]

    ) | set(

        contrato[
            "metadados_historicos_proibidos"
        ]

    )

    exigir(
        len(features) == 163,
        "Especificacao M7 incorreta.",
    )

    exigir(
        len(set(features)) == len(features),
        "Features duplicadas em M7.",
    )

    exigir(
        set(features).issubset(
            autorizadas
        ),
        "MVP contem features nao autorizadas.",
    )

    exigir(
        set(features).isdisjoint(
            proibidas
        ),
        "MVP contem alvos proibidos.",
    )

    caminho = registrar_arquivo(

        gold

        / "features_longitudinais.parquet"

    )

    lf = pl.scan_parquet(
        caminho
    )

    ano_origem = int(

        lf.select(

            pl.col(
                "ANO_ORIGEM"
            ).max()

        )

        .collect()

        .item()

    )

    colunas = unicos([

        *KEYS,

        *features,

        "QT_INGRESSANTE",

        "QT_PERMANENCIA",

        "exposicao",

    ])

    # --------------------------------------------------------
    # Entradas mais recentes disponiveis
    # --------------------------------------------------------

    entradas = (

        lf

        .filter(
            pl.col("ANO_ORIGEM")
            == ano_origem
        )

        .select(colunas)

        .sort(KEYS)

        .collect()

    )

    exigir(
        entradas.height > 0,
        "Nenhuma entrada para o MVP.",
    )

    exigir(
        entradas.select(
            pl.struct(KEYS).n_unique()
        ).item() == entradas.height,
        "Chaves duplicadas nas entradas MVP.",
    )

    exigir(
        not (
            set(entradas.columns)
            & proibidas
        ),
        "Colunas proibidas nas entradas MVP.",
    )

    salvar_parquet(

        entradas,

        "19_entradas_mvp.parquet",

    )

    # --------------------------------------------------------
    # Entradas de 2023 para reproduzir
    # as previsoes retrospectivas de 2024
    # sem fornecer os respectivos alvos.
    # --------------------------------------------------------

    arquivo_alvos = registrar_arquivo(

        gold

        / "alvos_longitudinais.parquet"

    )

    chaves_retro = (

        pl.scan_parquet(
            arquivo_alvos
        )

        .filter(

            pl.col("ANO_ALVO")
            == ANO_RETROSPECTIVO

        )

        .select(KEYS)

    )

    entradas_retro = (

        lf

        .filter(

            pl.col("ANO_ORIGEM")
            == ANO_RETROSPECTIVO - 1

        )

        .select(colunas)

        .join(

            chaves_retro,

            on=KEYS,

            how="inner",

            validate="1:1",

        )

        .sort(KEYS)

        .collect()

    )

    esperado = next(

        p["n_avaliacao"]

        for p in contrato["particoes"]

        if p["ano_alvo"]
        == ANO_RETROSPECTIVO

    )

    exigir(
        entradas_retro.height == esperado,
        "Entradas retrospectivas incompletas.",
    )

    exigir(
        set(
            entradas_retro.columns
        ).isdisjoint(proibidas),
        "Entradas retrospectivas com alvos.",
    )

    salvar_parquet(

        entradas_retro,

        "19_entradas_mvp_retro_2024.parquet",

    )

    # --------------------------------------------------------
    # Localizacao do modelo congelado
    # --------------------------------------------------------

    modelos = localizar_modelo_catboost(
        reports
    )

    metadados = {

        "ano_origem":
            ano_origem,

        "ano_previsao":
            ano_origem + 1,

        "n_entradas":
            entradas.height,

        "n_expostos":
            int(
                (
                    entradas[
                        "QT_PERMANENCIA"
                    ] > 0
                ).sum()
            ),

        "n_entradas_retro":
            entradas_retro.height,

        "modelo":
            MODELO_PRINCIPAL,

        "modelo_id":
            MODELOS[
                MODELO_PRINCIPAL
            ]["id"],

        "arquivos_modelo": [

            str(
                p.relative_to(
                    reports
                )
            )

            for p in modelos

        ],

        "features":
            features,

        "numericas": [

            c

            for c in features

            if c in contrato[
                "numericas"
            ]

        ],

        "categoricas": [

            c

            for c in features

            if c in contrato[
                "categoricas"
            ]

        ],

        "ano_maximo_alvo_treino":
            2023,

        "inferencia_realizada":
            False,

        "explicabilidade_realizada":
            False,

        "nota": (

            "Entradas sem alvos futuros. "

            "O script 32 devera carregar "
            "o modelo congelado, confirmar "
            "a ordem das features, reproduzir "
            "o tratamento das categorias "
            "e calcular previsoes e explicacoes. "

            "A reproducao das previsoes de 2024 "
            "devera anteceder a inferencia "
            "nas entradas mais recentes. "

            "A disponibilidade dos indicadores "
            "na data real da decisao e a "
            "possivel degradacao temporal "
            "permanecem limitacoes."

        ),

    }

    salvar_json(

        metadados,

        "19_contrato_mvp.json",

    )

    return metadados


# ============================================================
# 20 — TESTES SINTETICOS
# ============================================================

def testes_sinteticos():

    y = np.array([

        0.0,

        10.0,

        20.0,

        30.0,

    ])

    pred = np.array([

        0.0,

        12.0,

        18.0,

        30.0,

    ])

    m = metricas_basicas(
        y,
        pred,
    )

    exigir(
        np.isclose(
            m["mae"],
            1.0,
        ),
        "Teste MAE reprovado.",
    )

    exigir(
        np.isclose(
            m["rmse"],
            np.sqrt(2),
        ),
        "Teste RMSE reprovado.",
    )

    exigir(
        np.isclose(
            m["r2"],
            0.984,
        ),
        "Teste R2 reprovado.",
    )

    exigir(
        np.isclose(
            m["vies"],
            0.0,
        ),
        "Teste vies reprovado.",
    )

    e = np.array([

        0.0,

        20.0,

        40.0,

        100.0,

    ])

    risco = risco_implicito(

        pred,

        e,

        e > 0,

    )

    exigir(

        np.allclose(

            risco,

            [
                0,
                0.6,
                0.45,
                0.3,
            ],

        ),

        "Teste risco reprovado.",

    )

    score = np.array([

        5.0,

        5.0,

        1.0,

        8.0,

    ])

    exigir(

        np.array_equal(

            ordem_decrescente(
                score
            ),

            [
                3,
                0,
                1,
                2,
            ],

        ),

        "Desempate nao deterministico.",

    )

    logger.info(
        "TESTES SINTETICOS APROVADOS"
    )


# ============================================================
# 21 — RASTREABILIDADE
# ============================================================

def gerar_manifesto_arquivos():

    hashes = []

    for caminho in sorted(
        ARQUIVOS_UTILIZADOS
    ):

        logger.info(
            "SHA-256 | %s",
            caminho.name,
        )

        hashes.append({

            "arquivo":
                str(caminho),

            "bytes":
                caminho.stat().st_size,

            "sha256":
                sha256_arquivo(
                    caminho
                ),

        })

    df = pl.DataFrame(
        hashes
    )

    salvar_csv(

        df,

        "20_manifesto_arquivos.csv",

    )

    return df


# ============================================================
# 22 — MAIN
# ============================================================

def main():

    global OUT_DIR

    inicio = time.perf_counter()

    ARQUIVOS_UTILIZADOS.clear()

    AVISOS.clear()

    # A localizacao e a criacao das
    # pastas ocorrem dentro do main.

    gold = localizar_gold()

    reports = localizar_reports()

    OUT_DIR = (

        reports

        / "consolidacao_final"

    ).resolve()

    OUT_DIR.mkdir(

        parents=True,

        exist_ok=True,

    )

    configurar_logging()

    MONITOR.iniciar()

    try:

        titulo(
            "30 — AUDITORIA E CONSOLIDACAO FINAL"
        )

        logger.info(
            "Versao: %s",
            VERSAO,
        )

        logger.info(
            "Diretorio atual: %s",
            Path.cwd(),
        )

        logger.info(
            "Gold: %s",
            gold,
        )

        logger.info(
            "Reports: %s",
            reports,
        )

        logger.info(
            "Saida: %s",
            OUT_DIR,
        )

        salvar_json(

            {

                "status":
                    "EM_PROCESSAMENTO",

                "versao":
                    VERSAO,

                "ano_alvo":
                    ANO_RETROSPECTIVO,

            },

            "30_resumo_final.json",

        )

        # ----------------------------------------------------
        # ETAPA 01 — TESTES SINTETICOS
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Testes sinteticos"
        ):

            testes_sinteticos()

        # ----------------------------------------------------
        # ETAPA 02 — CONTRATOS
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Contratos anteriores"
        ):

            contrato, hibrido, arvores = (

                carregar_contratos(

                    gold,

                    reports,

                )

            )

        # ----------------------------------------------------
        # ETAPA 03 — BASE COMUM
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Base comum de avaliacao"
        ):

            base = carregar_base(

                gold,

                contrato,

            )

        # ----------------------------------------------------
        # ETAPA 04 — PREVISOES
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Alinhamento das previsoes"
        ):

            previsoes = reunir_previsoes(

                base,

                reports,

            )

        # ----------------------------------------------------
        # ETAPA 05 — RETROSPECTIVO
        # ----------------------------------------------------

        titulo(
            "COMPARACAO RETROSPECTIVA 2024"
        )

        with MONITOR.operacao(
            "Metricas retrospectivas"
        ):

            retrospectivo = comparar_modelos(

                base,

                previsoes,

            )

        # ----------------------------------------------------
        # ETAPA 06 — VALIDACOES TEMPORAIS
        # ----------------------------------------------------

        titulo(
            "VALIDACOES TEMPORAIS"
        )

        with MONITOR.operacao(
            "Ranking temporal"
        ):

            ranking = consolidar_validacoes(

                reports,

                hibrido,

                arvores,

                previsoes,

            )

        # ----------------------------------------------------
        # ETAPA 07 — ESTABILIDADE TEMPORAL
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Estabilidade temporal descritiva"
        ):

            temporal, estabilidade = (

                consolidar_estabilidade_temporal(

                    reports,

                    previsoes,

                )

            )

        # ----------------------------------------------------
        # ETAPA 08 — EQUIDADE
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Diagnosticos de equidade"
        ):

            equidade = diagnosticar_equidade(

                base,

                previsoes,

            )

        # ----------------------------------------------------
        # ETAPA 09 — ERROS EXTREMOS
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Erros extremos"
        ):

            diagnosticar_extremos(

                base,

                previsoes,

            )

        # ----------------------------------------------------
        # ETAPA 10 — CALIBRACAO
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Calibracao do risco"
        ):

            calibracao = (

                diagnosticar_calibracao(

                    base,

                    previsoes,

                )

            )

        # ----------------------------------------------------
        # ETAPA 11 — OPERACAO
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Cenarios de capacidade operacional"
        ):

            operacao = (

                diagnosticar_operacao(

                    base,

                    previsoes,

                )

            )

        # ----------------------------------------------------
        # ETAPA 12 — ABLACOES
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Consolidacao das ablacões"
        ):

            ablacao = consolidar_ablacoes(

                reports,

                previsoes,

            )

        # ----------------------------------------------------
        # ETAPA 13 — SELECAO DEFINITIVA
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Selecao do modelo"
        ):

            selecao = selecionar_modelo(

                ranking,

                retrospectivo,

            )

        # ----------------------------------------------------
        # ETAPA 14 — EXPORTACAO RETROSPECTIVA
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Exportacao retrospectiva"
        ):

            base_exportada = (

                exportar_base_retrospectiva(

                    base,

                    previsoes,

                )

            )

            n_exportado = (
                base_exportada.height
            )

            del base_exportada

            gc.collect()

        # ----------------------------------------------------
        # ETAPA 15 — ENTRADAS PARA O MVP
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Exportacao das entradas MVP"
        ):

            mvp = exportar_entradas_mvp(

                gold,

                reports,

                contrato,

            )

        # ----------------------------------------------------
        # ETAPA 16 — RASTREABILIDADE
        # ----------------------------------------------------

        with MONITOR.operacao(
            "Hashes dos arquivos de origem"
        ):

            manifesto = (

                gerar_manifesto_arquivos()

            )

        # ----------------------------------------------------
        # ETAPA 17 — RESUMO FINAL
        # ----------------------------------------------------

        resumo = {

            "status":
                "CONCLUIDO",

            "versao":
                VERSAO,

            "ano_alvo":
                ANO_RETROSPECTIVO,

            "testes_sinteticos_aprovados":
                True,

            "contrato_09_aprovado":
                True,

            "auditoria_26b_aprovada":
                True,

            "n_novos_treinamentos":
                0,

            "n_modelos":
                len(previsoes),

            "modelos":
                list(previsoes),

            "ridge_revalidado":
                "ridge" in previsoes,

            "n_avaliacao":
                base.height,

            "n_expostos":
                int(
                    (
                        base[
                            "QT_PERMANENCIA"
                        ] > 0
                    ).sum()
                ),

            "n_exportado":
                n_exportado,

            "n_registros_temporais":
                temporal.height,

            "n_grupos_equidade":
                equidade.height,

            "n_registros_calibracao":
                calibracao.height,

            "n_cenarios_operacionais":
                operacao.height,

            "n_registros_ablacao":
                ablacao.height,

            "n_arquivos_auditados":
                manifesto.height,

            "modelo_selecionado":
                selecao,

            "ranking_validacoes":
                ranking.to_dicts(),

            "resultados_retrospectivos":
                retrospectivo.to_dicts(),

            "estabilidade_temporal":
                estabilidade.to_dicts(),

            "contrato_mvp":
                mvp,

            "graficos_produzidos":
                False,

            "mvp_implementado":
                False,

            "avisos":
                AVISOS,

            "tempo_total_segundos":

                time.perf_counter()
                - inicio,

            "pendencias": [

                "Script 31: figuras definitivas.",

                "Script 32: inferencia, "
                "explicabilidade e interface.",

                "Validacao operacional "
                "com demandante.",

                "Teste de reproducao "
                "em ambiente limpo.",

                "Documentacao e tags "
                "do repositorio.",

            ],

            "nota_metodologica": (

                "Comparacao descritiva "
                "do desempenho no universo "
                "retrospectivo observado. "

                "Selecao fundamentada "
                "nas validacoes temporais "
                "de 2020 a 2023. "

                "2024 constitui avaliacao "
                "retrospectiva previamente "
                "explorada. "

                "Nao foram realizados novos "
                "treinamentos. "

                "Diferencas entre modelos "
                "e grupos sao interpretadas "
                "descritivamente."

            ),

        }

        salvar_json(

            resumo,

            "30_resumo_final.json",

        )

        # ----------------------------------------------------
        # IMPRESSAO FINAL
        # ----------------------------------------------------

        titulo(
            "30 — CONSOLIDACAO CONCLUIDA"
        )

        titulo(
            "RANKING TEMPORAL"
        )

        imprimir(

            ranking.select([

                "modelo",

                "mae_medio",

                "rmse_medio",

                "r2_medio",

            ])

        )

        titulo(
            "RETROSPECTIVO 2024"
        )

        imprimir(

            retrospectivo.select([

                "modelo",

                "mae",

                "rmse",

                "r2",

                "mae_expostos",

                "vies_pct_desistentes",

            ])

        )

        titulo(
            "ESTABILIDADE TEMPORAL"
        )

        imprimir(
            estabilidade
        )

        titulo(
            "CENARIOS OPERACIONAIS — CATBOOST"
        )

        imprimir(

            operacao.filter(

                (
                    pl.col("modelo")
                    == MODELO_PRINCIPAL
                )

            ).select([

                "criterio",

                "fracao_capacidade",

                "k_trajetorias",

                "desistentes_observados",

                "pct_desistentes_observados",

                "ganho_desistentes_abrangidos",

            ]),

        )

        titulo(
            "RESUMO DA EXECUCAO"
        )

        logger.info(

            "Modelo selecionado: %s",

            MODELO_PRINCIPAL,

        )

        logger.info(

            "Modelos auditados: %d",

            len(previsoes),

        )

        logger.info(

            "Cenarios operacionais: %d",

            operacao.height,

        )

        logger.info(

            "Observacoes retrospectivas: %s",

            f"{base.height:,}",

        )

        logger.info(

            "Novos treinamentos: 0"

        )

        logger.info(

            "Avisos: %d",

            len(AVISOS),

        )

        logger.info(

            "Tempo total: %.2f minutos",

            (

                time.perf_counter()

                - inicio

            ) / 60,

        )

        logger.info(

            "Resultados: %s",

            OUT_DIR,

        )

    except KeyboardInterrupt:

        logger.warning(
            "Execucao interrompida."
        )

        salvar_json(

            {

                "status":
                    "INTERROMPIDO",

                "versao":
                    VERSAO,

            },

            "30_resumo_final.json",

        )

        raise

    except Exception as erro:

        logger.exception(
            "ERRO FATAL"
        )

        salvar_json(

            {

                "status":
                    "ERRO",

                "versao":
                    VERSAO,

                "erro":
                    str(erro),

                "traceback":
                    traceback.format_exc(),

            },

            "30_ultimo_erro.json",

        )

        salvar_json(

            {

                "status":
                    "ERRO",

                "versao":
                    VERSAO,

                "erro":
                    str(erro),

            },

            "30_resumo_final.json",

        )

        raise

    finally:

        MONITOR.parar()


if __name__ == "__main__":

    main()