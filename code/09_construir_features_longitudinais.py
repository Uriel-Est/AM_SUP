"""Features point-in-time para TADA; execute no Positron ou terminal.
Dependências: polars >= 1.24. Sem argparse ou dependência do repositório.
"""
from __future__ import annotations
import json
import logging
import os
import sys
from pathlib import Path
import polars as pl
from polars.testing import assert_frame_equal

SILVER_DIR = None
OUT_DIR = None  # padrão: pasta data/gold adjacente à Silver
VALIDACOES = [2020, 2021, 2022, 2023]
TESTE = 2024
CORTES_AUDITORIA = [2020, 2022, 2023]
LAMBDA_RISCO = 20.0  # pseudo-estudantes, fixado a priori
LAMBDA_TADA = 20.0   # pseudo-observações
TOL = 0.01
KEYS = ['CO_IES','CO_CURSO','NU_ANO_INGRESSO']
YEAR = 'NU_ANO_REFERENCIA'
ID = KEYS + ['ANO_ORIGEM']
RATES = ['TADA','TDA','TAP','TCA']
COUNTS = ['QT_INGRESSANTE','QT_PERMANENCIA','QT_DESISTENCIA','QT_CONCLUINTE']
NUM = RATES + COUNTS
CATS = ['CO_REGIAO','CO_UF','CO_MUNICIPIO','CO_CINE_AREA_GERAL','CO_CINE_ROTULO','TP_CATEGORIA_ADMINISTRATIVA','TP_ORGANIZACAO_ACADEMICA','TP_GRAU_ACADEMICO','TP_MODALIDADE_ENSINO']
GROUPS = {'ies':['CO_IES'], 'curso':['CO_CURSO'], 'ies_curso':['CO_IES','CO_CURSO'], 'ies_idade':['CO_IES','idade_coorte'], 'curso_idade':['CO_CURSO','idade_coorte'], 'ies_curso_idade':['CO_IES','CO_CURSO','idade_coorte'], 'cine_idade':['CO_CINE_ROTULO','idade_coorte'], 'modalidade_idade':['TP_MODALIDADE_ENSINO','idade_coorte']}
LOG = logging.getLogger('features_tada')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def resolve_silver():
    explicit = SILVER_DIR or os.getenv('AM_SUP_SILVER_DIR')
    roots = [Path(explicit).expanduser()] if explicit else [Path.cwd(), *[Path(p) for p in sys.path if p]]
    folder = 'fluxo_educacao_superior'
    for root in roots:
        for p in (root/'data'/'silver'/folder, root/'silver'/folder, root/folder, root):
            if (explicit or p.name == folder) and p.is_dir() and any(p.glob('*.parquet')):
                return p.resolve()
    raise FileNotFoundError('Silver não encontrada; configure SILVER_DIR.')

def read_base(silver):
    parts = []
    files = sorted(p for p in silver.glob('*.parquet') if not p.name.endswith('.tmp.parquet'))
    require(bool(files), 'Nenhum parquet encontrado')
    for p in files:
        lf = pl.scan_parquet(p)
        names = set(lf.collect_schema().names())
        required = KEYS + [YEAR] + NUM
        require(set(required)<=names, f'{p.name}: faltam {set(required)-names}')
        parts.append(lf.select(
            *[pl.col(c).cast(pl.String,strict=False).str.strip_chars().alias(c) for c in KEYS[:2]],
            *[pl.col(c).cast(pl.Float64,strict=False).alias(c) for c in [KEYS[2],YEAR]+NUM],
            *[(pl.col(c).cast(pl.String,strict=False).str.strip_chars() if c in names else pl.lit(None,dtype=pl.String)).alias(c) for c in CATS]))
    b = pl.concat(parts).collect()
    require(not b.select(pl.any_horizontal([pl.col(c).is_null() | ~pl.col(c).is_finite() for c in [KEYS[2],YEAR]+NUM]).any()).item(),'Taxas, contagens ou anos inválidos')
    require(not b.select(pl.any_horizontal([pl.col(c).is_null() | (pl.col(c)=='') for c in KEYS[:2]]).any()).item(),'Chave vazia')
    require(not b.select(pl.any_horizontal([pl.col(c)!=pl.col(c).floor() for c in [KEYS[2],YEAR]+COUNTS]).any()).item(),'Contagem ou ano não inteiro')
    require(not b.select(pl.any_horizontal([~pl.col(c).is_between(0,100) for c in RATES]+[pl.col(c)<0 for c in COUNTS]+[pl.col('QT_INGRESSANTE')<=0,pl.col('QT_PERMANENCIA')>pl.col('QT_INGRESSANTE'),pl.col(YEAR)<pl.col(KEYS[2])]).any()).item(),'Valores fora do domínio')
    b=b.with_columns(pl.col(KEYS[2],YEAR).cast(pl.Int32),pl.col(COUNTS).cast(pl.Int64))
    require(not b.select(KEYS+[YEAR]).is_duplicated().any(),'Chave duplicada')
    require(not b.group_by(KEYS).agg(pl.col('QT_INGRESSANTE').n_unique().alias('n')).filter(pl.col('n')!=1).height,'Denominador variável')
    return b.sort(KEYS+[YEAR])

def safe_div(n,d):
    return pl.when(d>0).then(n/d).otherwise(None)

def events(b):
    # Um evento observado em s usa apenas exposição em s-1 e desfecho em s.
    prev=b.select(*KEYS,(pl.col(YEAR)+1).alias(YEAR),pl.col('QT_PERMANENCIA').alias('p_anterior'),*[pl.col(c).alias(c) for c in CATS])
    e=b.drop(CATS).join(prev,on=KEYS+[YEAR],how='inner',validate='1:1').with_columns(
        (pl.col(YEAR)-pl.col(KEYS[2])-1).alias('idade_coorte'))
    require(not e.filter((pl.col('QT_DESISTENCIA')>pl.col('p_anterior')) | ((pl.col('p_anterior')==0)&(pl.col('TADA')!=0))).height,'Violação da exposição/zero estrutural')
    return e

def build_features(b):
    # Não depende de existir observação no ano seguinte.
    f=b.rename({YEAR:'ANO_ORIGEM'}).with_columns(
        (pl.col('ANO_ORIGEM')-pl.col(KEYS[2])).alias('idade_coorte'),
        (100*pl.col('QT_PERMANENCIA')/pl.col('QT_INGRESSANTE')).alias('exposicao'),
        (pl.col('QT_PERMANENCIA')==0).alias('zero_estrutural'),
        *[pl.col(c).cast(pl.Float64).log1p().alias('log_'+c) for c in COUNTS])
    cats=KEYS[:2]+CATS+['ies_curso']
    f=f.with_columns(pl.concat_str([pl.col('CO_IES').str.len_bytes().cast(pl.String),pl.col('CO_IES'),pl.col('CO_CURSO')],separator=':').alias('ies_curso'))
    approved=KEYS+[ 'ANO_ORIGEM']+CATS+NUM+['idade_coorte','exposicao','zero_estrutural','ies_curso']+['log_'+c for c in COUNTS]
    lagcols=NUM
    for k in (1,2,3):
        names=[f'{c}_lag{k}' for c in lagcols]
        lag=b.select(*KEYS,(pl.col(YEAR)+k).alias('ANO_ORIGEM'),*[pl.col(c).alias(n) for c,n in zip(lagcols,names)])
        f=f.join(lag,on=ID,how='left',validate='1:1')
        approved+=names
    for c in NUM:
        names=[c]+[f'{c}_lag{k}' for k in (1,2)]
        # Janela estritamente retrospectiva; faltas preservadas nos lags.
        exprs=[(pl.col(c)-pl.col(c+'_lag1')).alias(c+'_delta1'),pl.mean_horizontal(names).alias(c+'_media3'),pl.sum_horizontal([pl.col(n).is_not_null().cast(pl.Int8) for n in names]).alias(c+'_n_media3'),((pl.col(c)-pl.col(c+'_lag2'))/2).alias(c+'_inclinacao2')]
        f=f.with_columns(exprs)
        approved += [c+s for s in ['_delta1','_media3','_n_media3','_inclinacao2']]
    f=f.with_columns(safe_div(pl.col('QT_DESISTENCIA'),pl.col('QT_PERMANENCIA_lag1')).alias('risco_atual'))
    approved+=['risco_atual']
    e=events(b)
    # Históricos acumulados por ano de resultado observado. Idade do evento = idade na sua origem.
    # Agrega estatísticas suficientes; join asof por ano evita cruzar cada linha com todo o passado.
    def add_history(frame, group, name, fallback):
        h=e.group_by(group+[YEAR]).agg(pl.len().alias('n'),pl.col('TADA').sum().alias('s'),pl.col('TADA').pow(2).sum().alias('s2'),pl.col('QT_DESISTENCIA').sum().alias('d'),pl.col('p_anterior').sum().alias('p'),(pl.col('p_anterior')>0).sum().alias('ativos')).sort(group+[YEAR])
        stats=['n','s','s2','d','p','ativos']
        h=h.with_columns([pl.col(c).cum_sum().over(group).alias(c) if group else pl.col(c).cum_sum().alias(c) for c in stats])
        prefix='hist_'+name+'_'
        h=h.rename({YEAR:prefix+'ano',**{c:prefix+c for c in stats}})
        kwargs={'by':group,'check_sortedness':False} if group else {}
        frame=frame.sort(group+['ANO_ORIGEM']).join_asof(h.sort(group+[prefix+'ano']),left_on='ANO_ORIGEM',right_on=prefix+'ano',strategy='backward',**kwargs)
        require(not frame.filter(pl.col(prefix+'ano')>pl.col('ANO_ORIGEM')).height,'Histórico futuro: '+name)
        n,s,s2,d,p,ativos=[pl.col(prefix+c).fill_null(0) for c in stats]
        rawq=safe_div(d,p); rawy=safe_div(s,n)
        q0=pl.col(fallback+'risco') if fallback else pl.lit(None,dtype=pl.Float64)
        y0=pl.col(fallback+'tada') if fallback else pl.lit(None,dtype=pl.Float64)
        q=pl.when(q0.is_not_null()).then((d+LAMBDA_RISCO*q0)/(p+LAMBDA_RISCO)).otherwise(rawq)
        y=pl.when(y0.is_not_null()).then((s+LAMBDA_TADA*y0)/(n+LAMBDA_TADA)).otherwise(rawy)
        frame=frame.with_columns(n.alias(prefix+'n'),p.alias(prefix+'expostos'),ativos.alias(prefix+'ativos'),q.alias(prefix+'risco'),y.alias(prefix+'tada'),rawq.alias(prefix+'risco_bruto'),rawy.alias(prefix+'tada_bruta'),(safe_div(s2,n)-rawy.pow(2)).clip(lower_bound=0).sqrt().alias(prefix+'dp_tada'))
        cols=[prefix+c for c in ['n','expostos','ativos','risco','tada','risco_bruto','tada_bruta','dp_tada']]
        # Ano de disponibilidade é metadado auditável, nunca preditor.
        frame=frame.drop([prefix+c for c in ['s','s2','d','p']])
        return frame,cols,prefix+'ano'
    audits=[]
    f,cols,a=add_history(f,[],'global',None); approved+=cols; audits.append(a)
    f,cols,a=add_history(f,['idade_coorte'],'idade','hist_global_'); approved+=cols; audits.append(a)
    for name,group in GROUPS.items():
        LOG.info('Histórico temporal: %s',name)
        f,cols,a=add_history(f,group,name,'hist_idade_' if 'idade_coorte' in group else 'hist_global_'); approved+=cols; audits.append(a)
    require(len(approved)==len(set(approved)),'Features repetidas')
    require(set(f.columns)==set(approved+audits),'Colunas inesperadas em X')
    require(f.height==b.height and not f.select(ID).is_duplicated().any(),'Chaves alteradas na engenharia')
    return f.select(approved+audits).sort(ID),approved,cats,audits

def build_targets(b):
    e=events(b)
    return e.select(*KEYS,(pl.col(YEAR)-1).alias('ANO_ORIGEM'),pl.col(YEAR).alias('ANO_ALVO'),pl.col('TADA').alias('TADA_FUTURA'),pl.col('QT_DESISTENCIA').alias('QT_DESISTENCIA_FUTURO'),safe_div(pl.col('QT_DESISTENCIA'),pl.col('p_anterior')).alias('RISCO_DESISTENCIA_FUTURO'),(100*pl.col('QT_DESISTENCIA')/pl.col('QT_INGRESSANTE')).alias('TADA_RECONSTRUIDA_FUTURA'),(pl.col('TADA')>100*pl.col('p_anterior')/pl.col('QT_INGRESSANTE')+TOL).alias('FLAG_TADA_ACIMA_EXPOSICAO')).sort(ID)

def compare(a,b,cut):
    a=a.filter(pl.col('ANO_ORIGEM')<=cut).sort(ID)
    b=b.filter(pl.col('ANO_ORIGEM')<=cut).sort(ID)
    assert_frame_equal(a,b,check_exact=False,rel_tol=1e-9,abs_tol=1e-8)

def synthetic_test():
    rows=[]
    for course in ['a','b']:
        for year,p,d in [(2019,8,2),(2020,5,3),(2021,3,2),(2022,0,3),(2023,0,0)]:
            rows.append(dict(CO_IES='x',CO_CURSO=course,NU_ANO_INGRESSO=2019,NU_ANO_REFERENCIA=year,TADA=float(d*10),TDA=float((10-p)*10),TAP=float(p*10),TCA=0.,QT_INGRESSANTE=10,QT_PERMANENCIA=p,QT_DESISTENCIA=d,QT_CONCLUINTE=0,**{c:'c' for c in CATS}))
    b=pl.DataFrame(rows).with_columns(pl.col(YEAR,KEYS[2]).cast(pl.Int32))
    f,*_=build_features(b)
    row=f.filter((pl.col('CO_CURSO')=='a')&(pl.col('ANO_ORIGEM')==2020)).row(0,named=True)
    require(row['TADA_lag1']==20 and row['TADA_lag2'] is None,'Falha de lag sintético')
    require(abs(row['hist_global_risco']-3/8)<1e-12,'Falha de histórico sintético')
    require(row['hist_global_ano']==2020,'Falha de disponibilidade sintética')
    trunc,*_=build_features(b.filter(pl.col(YEAR)<=2020)); compare(f,trunc,2020)
    y=build_targets(b)
    require(y.height==8 and y.filter(pl.col('ANO_ORIGEM')==2022)['RISCO_DESISTENCIA_FUTURO'].null_count()==2,'Falha de alvo sintético')

def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    silver=resolve_silver()
    out=Path(OUT_DIR) if OUT_DIR else silver.parent.parent/'gold'/'fluxo_educacao_superior'/'modelagem_longitudinal'
    LOG.info('Silver: %s | Saída: %s',silver,out)
    # Invalida o manifesto anterior durante uma reconstrução, evitando usar resultados antigos como se fossem novos.
    out.mkdir(parents=True,exist_ok=True)
    (out/'09_auditoria_vazamento.json').write_text(json.dumps({'status':'EM_PROCESSAMENTO'},ensure_ascii=False),encoding='utf-8')
    synthetic_test()
    b=read_base(silver)
    f,features,cats,audits=build_features(b)
    y=build_targets(b)
    require(y.height==b.height-b.select(KEYS).unique().height,'Lacunas temporais inesperadas')
    require(not y.select(ID).is_duplicated().any(),'Alvos duplicados')
    require(not y.filter(pl.col('ANO_ALVO')!=pl.col('ANO_ORIGEM')+1).height,'Horizonte inválido')
    require(not y.join(f.select(ID),on=ID,how='anti').height,'Alvo sem origem')
    require(not set(features)&(set(y.columns)-set(ID)),'Alvo presente em features')
    paired=f.select(ID+['zero_estrutural','exposicao','QT_PERMANENCIA']).join(y,on=ID,how='inner',validate='1:1')
    require(paired.height==y.height,'Perda de pares')
    require(not paired.filter(pl.col('zero_estrutural') != pl.col('RISCO_DESISTENCIA_FUTURO').is_null()).height,'Risco nulo fora dos zeros estruturais')
    require(not paired.filter(pl.col('QT_DESISTENCIA_FUTURO')>pl.col('QT_PERMANENCIA')).height,'Desistentes acima da exposição')
    del paired
    tests=[]
    for cut in CORTES_AUDITORIA:
        LOG.info('Teste real de invariância e perturbação: %s',cut)
        trunc=b.filter(pl.col(YEAR)<=cut)
        ft,*_=build_features(trunc); compare(f,ft,cut); del ft,trunc
        # Modifica simultaneamente taxas e contagens futuras mantendo consistência dos eventos:
        # a partir do corte, todos os remanescentes saem no primeiro ano seguinte.
        last=b.filter(pl.col(YEAR)==cut).select(*KEYS,pl.col('QT_PERMANENCIA').alias('_p'))
        pert=b.join(last,on=KEYS,how='left').with_columns(
            pl.when(pl.col(YEAR)>cut).then(0).otherwise(pl.col('QT_PERMANENCIA')).alias('QT_PERMANENCIA'),
            pl.when(pl.col(YEAR)==cut+1).then(pl.col('_p').fill_null(0)).when(pl.col(YEAR)>cut).then(0).otherwise(pl.col('QT_DESISTENCIA')).alias('QT_DESISTENCIA'),
            *[pl.when(pl.col(YEAR)>cut).then(0.).otherwise(pl.col(c)).alias(c) for c in RATES],
            *[pl.when(pl.col(YEAR)>cut).then(pl.lit('__FUTURO_ALTERADO__')).otherwise(pl.col(c)).alias(c) for c in CATS]) .drop('_p')
        fp,*_=build_features(pert); compare(f,fp,cut); del fp,pert,last
        tests.append({'corte':cut,'truncamento':True,'perturbacao':True})
    splits=[]
    for a in VALIDACOES+[TESTE]:
        tr=y.filter(pl.col('ANO_ALVO')<a); te=y.filter(pl.col('ANO_ALVO')==a)
        require(tr.height>0 and te.height>0 and tr['ANO_ALVO'].max()<te['ANO_ALVO'].min(),'Partição inválida')
        require(not tr.select(ID).join(te.select(ID),on=ID,how='inner').height,'Sobreposição de partições')
        splits.append({'ano_alvo':a,'n_treino':tr.height,'n_avaliacao':te.height,'papel':'retrospectivo' if a==TESTE else 'validacao'})
    # Só grava após todos os testes. Features incluem origens sem alvo observado.
    out.mkdir(parents=True,exist_ok=True)
    contract={'status':'APROVADO','n_features_linhas':f.height,'n_alvos':y.height,'n_origens_sem_alvo':f.height-y.height,'n_zero_estrutural_pares':y['RISCO_DESISTENCIA_FUTURO'].null_count(),'n_tada_acima_exposicao':int(y['FLAG_TADA_ACIMA_EXPOSICAO'].sum()),'chaves':ID,'features_autorizadas':features,'categoricas':cats,'numericas':[c for c in features if c not in cats],'metadados_historicos_proibidos':audits,'alvos_e_controles_proibidos':[c for c in y.columns if c not in ID],'particoes':splits,'testes_invariancia':tests,'teste_sintetico':True,'lambda_risco':LAMBDA_RISCO,'lambda_tada':LAMBDA_TADA,'nota':'Históricos usam ano do resultado <= origem; disponibilidade real e revisões do Inep não verificadas. Fit de encoder/scaler e seleção de hiperparâmetros devem ocorrer dentro de cada fold. 2024 já explorado. Risco nulo quando exposição zero.'}
    for name,df in [('features_longitudinais',f),('alvos_longitudinais',y)]:
        tmp=out/(name+'.tmp.parquet'); df.write_parquet(tmp,compression='zstd'); tmp.replace(out/(name+'.parquet'))
    tmp=out/'09_auditoria_vazamento.tmp.json'; tmp.write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(out/'09_auditoria_vazamento.json')
    print(json.dumps(contract,ensure_ascii=False,indent=2))
    LOG.info('Concluído: %s',out)

if __name__=='__main__':
    main()
