"""Reconstrói o produto estático a partir dos resultados auditados do 32.
Não treina modelos, não recalcula SHAP, não usa a interface anterior."""
from pathlib import Path
import json, hashlib, math, re, shutil, time, sys
import polars as pl

VERSAO = "33_v4"
REPORTS = Path.home() / "reports"
SILVER = Path.home() / "data/silver/fluxo_educacao_superior"
# Ajuste somente se o repositório estiver em outro local.
REPO = Path.home() / "Documents/UFPB Estatística/AM Supervisionada/AM_SUP"
CHUNK = 512
KEYS = ["CO_IES","CO_CURSO","NU_ANO_INGRESSO","ANO_ORIGEM"]
DIMS = ["CO_REGIAO","CO_UF","CO_MUNICIPIO","CO_CINE_AREA_GERAL","CO_CINE_ROTULO",
        "TP_CATEGORIA_ADMINISTRATIVA","TP_ORGANIZACAO_ACADEMICA","TP_GRAU_ACADEMICO","TP_MODALIDADE_ENSINO"]
SHAP = ["shap_base","shap_indices","shap_valores","shap_outros"]
DIC = {
"CO_REGIAO":dict(zip("12345",["Norte","Nordeste","Sudeste","Sul","Centro-Oeste"])),
"CO_UF":dict(zip("11 12 13 14 15 16 17 21 22 23 24 25 26 27 28 29 31 32 33 35 41 42 43 50 51 52 53".split(),
"Rondônia|Acre|Amazonas|Roraima|Pará|Amapá|Tocantins|Maranhão|Piauí|Ceará|Rio Grande do Norte|Paraíba|Pernambuco|Alagoas|Sergipe|Bahia|Minas Gerais|Espírito Santo|Rio de Janeiro|São Paulo|Paraná|Santa Catarina|Rio Grande do Sul|Mato Grosso do Sul|Mato Grosso|Goiás|Distrito Federal".split("|"))),
"TP_CATEGORIA_ADMINISTRATIVA":dict(zip("123457",["Pública federal","Pública estadual","Pública municipal","Privada com fins lucrativos","Privada sem fins lucrativos","Especial"])),
"TP_ORGANIZACAO_ACADEMICA":dict(zip("12345",["Universidade","Centro universitário","Faculdade","Instituto Federal","CEFET"])),
"TP_GRAU_ACADEMICO":dict(zip("123",["Bacharelado","Licenciatura","Tecnológico"])),
"TP_MODALIDADE_ENSINO":{"1":"Presencial","2":"A distância"}}
BASE = dict(zip(
["CO_IES","CO_CURSO","NU_ANO_INGRESSO","ANO_ORIGEM","CO_REGIAO","CO_UF","CO_MUNICIPIO","CO_CINE_AREA_GERAL","CO_CINE_ROTULO","TP_CATEGORIA_ADMINISTRATIVA","TP_ORGANIZACAO_ACADEMICA","TP_GRAU_ACADEMICO","TP_MODALIDADE_ENSINO","TADA","TDA","TAP","TCA","QT_INGRESSANTE","QT_PERMANENCIA","QT_DESISTENCIA","QT_CONCLUINTE","idade_coorte","exposicao","zero_estrutural","risco_atual","ies_curso"],
["Instituição","Curso","Ano de ingresso","Ano de referência","Região","UF","Município do curso","Área geral de formação","Área detalhada de formação","Categoria administrativa","Organização acadêmica","Grau acadêmico","Modalidade","Taxa anual de desistência","Taxa acumulada de desistência","Taxa de permanência","Taxa acumulada de conclusão","Ingressantes originais","Estudantes permanentes","Desistentes no ano","Concluintes no ano","Idade da coorte","Exposição à desistência","Ausência de permanentes","Risco atual de desistência","Instituição e curso"]))
GRUPOS=dict(zip(["global","idade","ies","curso","ies_curso","ies_idade","curso_idade","ies_curso_idade","cine_idade","modalidade_idade"],["todas as trajetórias","mesma idade","mesma instituição","mesmo curso","mesmo curso e instituição","instituição e idade","curso e idade","curso, instituição e idade","área e idade","modalidade e idade"]))
METRICAS=dict(zip(["n","expostos","ativos","risco","tada","risco_bruto","tada_bruta","dp_tada"],["Número histórico de trajetórias","Estudantes historicamente expostos","Trajetórias historicamente expostas","Risco histórico suavizado","Taxa anual histórica suavizada","Risco histórico bruto","Taxa anual histórica bruta","Desvio-padrão histórico da taxa anual"]))
SUF={"_lag1":"há um ano","_lag2":"há dois anos","_lag3":"há três anos","_delta1":"variação anual","_media3":"média de até três anos","_n_media3":"observações na média recente","_inclinacao2":"inclinação recente"}
def label(c):
    if c in BASE: return BASE[c]
    if c.startswith("log_") and c[4:] in BASE: return "Transformação logarítmica: "+BASE[c[4:]]
    for g in sorted(GRUPOS,key=len,reverse=True):
        prefix="hist_"+g+"_"
        if c.startswith(prefix) and c[len(prefix):] in METRICAS:
            return METRICAS[c[len(prefix):]]+" — "+GRUPOS[g]
    for s in sorted(SUF,key=len,reverse=True):
        if c.endswith(s) and c[:-len(s)] in BASE: return BASE[c[:-len(s)]]+" — "+SUF[s]
    raise ValueError("Feature sem tradução: "+c)
def check(x,msg):
    if not x: raise RuntimeError(msg)
def log(s): print(time.strftime("%H:%M:%S"),"|",s,flush=True)
def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def clean(x):
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    return x
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(obj),ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""): h.update(b)
    return h.hexdigest()
def code(v):
    return None if v is None else re.sub(r"\.0+$","",str(v).strip())
def key(row,idx):
    return tuple(code(row[idx[c]]) for c in KEYS)
def catalog():
    cols=["CO_IES","NO_IES","CO_CURSO","NO_CURSO","CO_CINE_AREA_GERAL","NO_CINE_AREA_GERAL","CO_CINE_ROTULO","NO_CINE_ROTULO","NU_ANO_REFERENCIA"]
    files=sorted(SILVER.glob("indicadores_trajetoria_*.parquet"))
    check(len(files)==11,"Esperados 11 arquivos Silver.")
    parts=[]
    for f in files:
        log("Catálogo: "+f.name)
        parts.append(pl.scan_parquet(f).select(cols).unique().collect())
    return pl.concat(parts,how="vertical_relaxed").with_columns(
        [pl.col(c).cast(pl.String).str.strip_chars().str.replace(r"\.0+$","") for c in ["CO_IES","CO_CURSO","CO_CINE_AREA_GERAL","CO_CINE_ROTULO"]]
    )
def make_map(cat,keys,name):
    x=cat.select(keys+[name,"NU_ANO_REFERENCIA"]).drop_nulls().with_columns(pl.col(name).str.strip_chars()).filter(pl.col(name)!="").unique()
    conflicts=x.group_by(keys).agg(pl.col(name).n_unique().alias("n")).filter(pl.col("n")>1).height
    x=x.sort(["NU_ANO_REFERENCIA",name],descending=[True,False]).unique(subset=keys,keep="first")
    return {"|".join(str(r[k]) for k in keys):r[name] for r in x.iter_rows(named=True)},conflicts
def dictionaries(cat,year,rows,idx):
    cat=cat.filter(pl.col("NU_ANO_REFERENCIA")<=year-1)
    ies,a=make_map(cat,["CO_IES"],"NO_IES")
    cursos,b=make_map(cat,["CO_IES","CO_CURSO"],"NO_CURSO")
    areas,c=make_map(cat,["CO_CINE_AREA_GERAL"],"NO_CINE_AREA_GERAL")
    cine,d=make_map(cat,["CO_CINE_ROTULO"],"NO_CINE_ROTULO")
    used_i={code(r[idx["CO_IES"]]) for r in rows}
    used_c={code(r[idx["CO_IES"]])+"|"+code(r[idx["CO_CURSO"]]) for r in rows}
    missing_i=used_i-ies.keys(); missing_c=used_c-cursos.keys()
    log(f"{year}: IES sem nome {len(missing_i)}; cursos sem nome {len(missing_c)}; conflitos históricos {a}/{b}")
    categories={**DIC,"CO_CINE_AREA_GERAL":areas,"CO_CINE_ROTULO":cine}
    unknown={c:sorted({code(r[idx[c]]) for r in rows if r[idx[c]] is not None}-set(m)) for c,m in categories.items()}
    log(f"{year}: classificações CINE detalhadas sem rótulo: {len(unknown['CO_CINE_ROTULO'])}")
    return {"ies":{k:ies[k] for k in used_i if k in ies},"cursos":{k:cursos[k] for k in used_c if k in cursos},"categorias":categories}, {"ies_sem_nome":len(missing_i),"cursos_sem_nome":len(missing_c),"conflitos":[a,b,c,d],"categorias_desconhecidas":unknown}
def metrics(rows,idx):
    y=[r[idx["TADA_FUTURA"]] for r in rows]; p=[r[idx["tada_prevista"]] for r in rows]
    check(all(v is not None and math.isfinite(v) for v in y+p),"Taxa retrospectiva inválida.")
    e=[a-b for a,b in zip(p,y)]; n=len(y); mean=sum(y)/n
    sse=sum(v*v for v in e); sst=sum((v-mean)**2 for v in y)
    return {"mae":sum(abs(v) for v in e)/n,"rmse":math.sqrt(sse/n),"r2":1-sse/sst if sst else None,
            "previstos":sum(r[idx["desistentes_previstos"]] for r in rows),"observados":sum(r[idx["QT_DESISTENCIA_FUTURO"]] for r in rows)}
def prepare(year,meta,cat,stage,prod):
    info=meta["bases"][str(year)]; src=prod/"web_data"/info["arquivo"]
    check(sha(src)==info["sha256"],"SHA256 divergente: "+str(src))
    obj=read(src); cols=obj["colunas"]; old={c:i for i,c in enumerate(cols)}
    exposed=obj["linhas"]; check(len(exposed)==info["n_elegiveis"],"Total exposto divergente")
    keep=[c for c in cols if c not in SHAP]
    idx={c:i for i,c in enumerate(keep)}
    check(set(KEYS+DIMS+["QT_INGRESSANTE","QT_PERMANENCIA","tada_prevista","desistentes_previstos","risco_previsto"]).issubset(idx),"Colunas de comparação ausentes")
    rows=[[r[old[c]] for c in keep] for r in exposed]
    check(all(r[idx["QT_PERMANENCIA"]]>0 for r in rows),"Exposto inválido")
    out=stage/"data"/str(year)
    max_err=0.
    for i in range(0,len(exposed),CHUNK):
        block=[]
        for r in exposed[i:i+CHUNK]:
            b,ids,vals,other=[r[old[c]] for c in SHAP]
            check(len(ids)==len(vals)==5 and all(0<=j<len(meta["features"]) for j in ids),"Índices SHAP inválidos")
            err=abs(b+sum(vals)+other-r[old["risco_bruto"]]); max_err=max(max_err,err)
            block.append([b,ids,vals,other])
        write(out/"shap"/f"{i//CHUNK:05d}.json",{"inicio":i,"colunas":SHAP,"linhas":block})
    check(max_err<=1e-5,"Aditividade SHAP reprovada")
    pq=prod/f"previsoes_{year}.parquet"
    zeros=pl.scan_parquet(pq).filter(pl.col("QT_PERMANENCIA")==0).select(keep).collect().sort(KEYS)
    zrows=[list(r) for r in zeros.iter_rows()]
    check(len(zrows)==info["n_zero_estrutural"],"Zeros divergentes")
    for r in zrows:
        check(r[idx["tada_prevista"]]==0 and r[idx["desistentes_previstos"]]==0,"Zero estrutural inválido")
    allrows=rows+zrows
    check(all(r[idx["QT_INGRESSANTE"]] is not None and r[idx["QT_INGRESSANTE"]]>0 and 0<=r[idx["QT_PERMANENCIA"]]<=r[idx["QT_INGRESSANTE"]] for r in allrows),"Denominadores inválidos para agregação")
    check(len(allrows)==info["n_total"],"Total divergente")
    check(len({key(r,idx) for r in allrows})==len(allrows),"Chaves duplicadas")
    extra=sum(r[idx["idade_alvo"]]>9 for r in rows)
    check(extra==info["n_idade_extrapolada"],"Extrapolações divergentes")
    dic,audit=dictionaries(cat,year,allrows,idx)
    write(out/"ranking.json",{"ano":year,"colunas":keep,"linhas":rows})
    write(out/"zeros.json",{"ano":year,"colunas":keep,"linhas":zrows})
    write(out/"dicionarios.json",dic)
    audit.update({"n":len(allrows),"expostos":len(rows),"zeros":len(zrows),"extrapolados":extra,"erro_shap":max_err,"ranking_sha256":sha(out/"ranking.json"),"ranking_mib":(out/"ranking.json").stat().st_size/1024**2})
    if year==2024:
        m=metrics(allrows,idx); ref=meta["auditoria_reproducao"]
        for c in ["mae","rmse","r2"]: check(abs(m[c]-ref[c])<1e-8,"Métrica divergente: "+c)
        fields={"contagem":("desistentes_previstos","desistentes_baseline"),"tada":("tada_prevista","tada_baseline"),"risco":("risco_previsto","risco_baseline")}
        for ref in meta["cenarios_operacionais"]:
            a,b=fields[ref["criterio"]]; k=ref["k"]
            def rank(c): return sorted(rows,key=lambda r:-(r[idx[c]] if r[idx[c]] is not None else -math.inf))
            for field,expected in [(a,"desistentes_catboost"),(b,"desistentes_baseline")]:
                observed=sum(r[idx["QT_DESISTENCIA_FUTURO"]] for r in rank(field)[:k])
                check(observed==ref[expected],"Cenário operacional divergente: "+str(ref))
        check(len(meta["cenarios_operacionais"])==12,"Cenários incompletos")
        audit["metricas"]=m; audit["cenarios_aprovados"]=12
        log("2024: métricas globais e 12 cenários operacionais reproduzidos.")
    log(f"{year}: {len(allrows)} trajetórias; {len(rows)} expostas; {len(zrows)} zeros; {extra} extrapoladas.")
    return audit
def main():
    start=time.perf_counter(); prod=REPORTS/"produto_mvp"; out=REPORTS/"produto_final"
    out.mkdir(parents=True,exist_ok=True)
    check((REPO/"app/index.html").is_file(),"Extraia os arquivos app/ na raiz do repositório.")
    ref=read(prod/"32_resumo_produto.json")
    check(ref["status"]=="CONCLUIDO" and all(ref[k]["status"]=="APROVADO" for k in ["reproducao_2024","shap_2024","shap_2025"]),"32 não aprovado")
    meta=read(prod/"web_data/metadados.json")
    check(len(meta["features"])==163,"Features divergentes")
    meta["feature_labels"]={c:label(c) for c in meta["features"]}
    meta["shap_chunk"]=CHUNK; meta["versao_interface"]=VERSAO
    stage=REPO/".am_sup_docs_build"
    if stage.exists(): shutil.rmtree(stage)
    shutil.copytree(REPO/"app",stage)
    cat=catalog()
    audits={str(y):prepare(y,meta,cat,stage,prod) for y in [2024,2025]}
    meta["auditoria_produto"]=audits
    figs=REPORTS/"entrega_final/figuras/png"
    titles=["Evolução da desistência","Dinâmica por idade da coorte","Destinos acadêmicos acumulados","Perfil da desistência","Comparação de modelos","Estabilidade temporal","Desistentes previstos","Heterogeneidade dos erros","Curvas de abrangência","Critérios de priorização"]
    catalogo=[]
    (stage/"figuras").mkdir(exist_ok=True)
    for f in sorted(figs.glob("fig_*.png")):
        m=re.match(r"fig_(\d{2})_",f.name)
        if m and 1<=int(m[1])<=10:
            j=int(m[1]); shutil.copy2(f,stage/"figuras"/f.name)
            catalogo.append({"arquivo":f.name,"titulo":titles[j-1],"bloco":"panorama" if j<=4 else "avaliacao"})
    check(len(catalogo)==10,"Esperadas 10 figuras do 31; encontradas "+str(len(catalogo)))
    write(stage/"data/figuras.json",catalogo); write(stage/"data/metadados.json",meta)
    (stage/".nojekyll").touch()
    for f in stage.rglob("*"):
        if f.is_file(): check(f.stat().st_size<90*1024**2,"Arquivo web demasiado grande: "+str(f))
    docs=REPO/"docs"; backup=out/"docs_anterior"
    # Preservar documentação científica e configuração do Pages já existentes.
    # Não copiar dados, figuras nem a interface antiga.
    preserved=[]
    if docs.is_dir():
        for f in docs.rglob("*"):
            rel=f.relative_to(docs)
            if rel.parts[0] in {"data","figuras","css","js"}:
                continue
            if f.is_file() and (f.suffix.lower() in {".md",".pdf",".txt"} or rel.as_posix()=="CNAME"):
                target=stage/rel
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(f,target)
                    preserved.append(rel.as_posix())
    log("Documentos/configuração preservados: "+", ".join(preserved))
    # Publicação local só depois de passar todas as auditorias.
    if backup.exists(): shutil.rmtree(backup)
    if docs.exists(): shutil.move(str(docs),str(backup))
    try: stage.rename(docs)
    except Exception:
        if backup.exists() and not docs.exists(): shutil.move(str(backup),str(docs))
        raise
    summary={"status":"CONCLUIDO","versao":VERSAO,"bases":audits,"features_traduzidas":len(meta["features"]),"novos_treinamentos":0,"novos_calculos_shap":0,"documentos_preservados":preserved,"validacao_navegador":"PENDENTE","tempo_segundos":time.perf_counter()-start}
    write(out/"33_resumo_produto.json",summary)
    log(json.dumps(summary,ensure_ascii=False,indent=2)); log("33 CONCLUÍDO — http://localhost:8000")
if __name__=="__main__":
    main()
