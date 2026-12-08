"use strict";
const $=id=>document.getElementById(id), el=(tag,t)=>{let e=document.createElement(tag);if(t!==undefined)e.textContent=t;return e};
const num=(v,d=0)=>v==null||!Number.isFinite(v)?"—":v.toLocaleString("pt-BR",{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=v=>num(v,2)+"%", code=v=>v==null?null:String(v).trim().replace(/\.0+$/,""), norm=v=>String(v??"").normalize("NFD").replace(/[\u0300-\u036f]/g,"").toLowerCase();
const defs=[["CO_REGIAO","Região"],["CO_UF","UF"],["TP_CATEGORIA_ADMINISTRATIVA","Categoria administrativa"],["TP_ORGANIZACAO_ACADEMICA","Organização acadêmica"],["TP_GRAU_ACADEMICO","Grau"],["TP_MODALIDADE_ENSINO","Modalidade"],["CO_CINE_AREA_GERAL","Área CINE"],["CO_CINE_ROTULO","Formação detalhada (CINE)"],["NOME_CURSO_BR","Nome do curso no Brasil"],["CO_IES","Instituição"],["CO_CURSO","Oferta específica (IES + curso)"],["NU_ANO_INGRESSO","Coorte"]];
const searchable=new Set(["CO_CINE_ROTULO","NOME_CURSO_BR","CO_IES","CO_CURSO"]);

const fields={contagem:"desistentes_previstos",tada:"tada_prevista",risco:"risco_previsto"}, bases={contagem:"desistentes_baseline",tada:"tada_baseline",risco:"risco_baseline"};
const notes={contagem:"Prioriza o volume esperado de desistências; tende a favorecer coortes maiores.",tada:"Prioriza a taxa anual em relação aos ingressantes originais.",risco:"Prioriza o risco entre estudantes ainda permanentes, independentemente do tamanho da coorte."};
let analysisRows=[],analysisPage=0,analysisGroups=[];
let meta,year=2025,tab="2025",state=null,seq=0,modalSeq=0,selected=[],excluded=[],page=0,exPage=0,loading=true;
const cache=new Map(),shapCache=new Map(),PAGE=25;
async function load(path){const r=await fetch(path);if(!r.ok)throw Error(path+" — HTTP "+r.status);return r.json()}
function unpack(obj,offset=0){return obj.linhas.map((v,i)=>Object.assign(Object.fromEntries(obj.colunas.map((c,j)=>[c,v[j]])),{__order:offset+i}))}
function kpi(target,label,value){let d=el("div");d.className="kpi";d.append(el("span",label),el("strong",value));target.append(d)}
function cards(id,items){$(id).replaceChildren();items.forEach(([a,b])=>kpi($(id),a,b))}
function courseKey(r){return code(r.CO_IES)+"|"+code(r.CO_CURSO)}
function nameIES(r){return state.dic.ies[code(r.CO_IES)]??"IES "+r.CO_IES}
function nameCourse(r){return state.dic.cursos[courseKey(r)]??"Curso "+r.CO_CURSO}
function nameKey(r){const n=state.dic.cursos[courseKey(r)];return n?norm(n).trim().replace(/\s+/g," "):"__SEM_NOME__"}
function val(r,c){if(c==="CO_CURSO")return courseKey(r);if(c==="NOME_CURSO_BR")return nameKey(r);return code(r[c])??"__NULL__"}
function label(r,c){if(c==="NOME_CURSO_BR")return nameKey(r)==="__SEM_NOME__"?"Nome não informado":nameCourse(r);if(c==="CO_IES")return nameIES(r)+" ["+code(r.CO_IES)+"]";if(c==="CO_CURSO")return nameCourse(r)+" — "+nameIES(r)+" ["+code(r.CO_CURSO)+"]";return r[c]==null?"Não informado":state.dic.categorias[c]?.[code(r[c])]??String(r[c])}
function filterUI(){for(const [c,title] of defs){let l=el("label",title);if(searchable.has(c)){let q=el("input");q.id="q"+c;q.placeholder="Pesquisar nome ou código";q.oninput=()=>{if(!loading){options(c);update()}};l.append(q)}let s=el("select");s.id=c;s.onchange=()=>{if(!loading){options(c);update()}};l.append(s);$("filters").append(l)}}
function matches(r,skip=null){return defs.every(([c])=>c===skip||!$(c).value||val(r,c)===$(c).value)}
function options(changed=null){
 // Cascata: classificação nacional precede instituição e oferta. Busca textual
 // apenas restringe opções; escolher uma opção é que aplica o filtro.
 for(const [c] of defs){
  const s=$(c),prev=s.value,search=norm($("q"+c)?.value),map=new Map();
  if(c==="CO_CURSO"&&!$("CO_IES").value){
   s.replaceChildren(new Option("Selecione uma instituição",""));s.disabled=true;continue;
  }
  s.disabled=false;
  const earlier=defs.slice(0,defs.findIndex(d=>d[0]===c));
  for(const r of state.all){
   if(!earlier.every(([k])=>!$(k).value||val(r,k)===$(k).value))continue;
   const v=val(r,c);if(map.has(v))continue;
   const l=label(r,c);if(search&&!norm(l+" "+v).includes(search))continue;map.set(v,l);
  }
  s.replaceChildren(new Option("Todos",""));
  for(const [v,l] of [...map].sort((a,b)=>a[1].localeCompare(b[1],"pt-BR",{numeric:true})))s.add(new Option(l,v));
  if(map.has(prev))s.value=prev;
 }
}
function reset(){if(loading)return;for(const [c] of defs){$(c).value="";if($("q"+c))$("q"+c).value=""}options();update()}
async function switchTab(t){
 tab=t;const token=++seq;modalSeq++;if($("modal").open)$("modal").close();
 document.querySelectorAll("[data-tab]").forEach(b=>b.classList.toggle("active",b.dataset.tab===t));
 $("work").hidden=!(t==="2024"||t==="2025");$("panorama").hidden=t!=="panorama";$("avaliacao").hidden=t!=="avaliacao";
 if($("work").hidden){$("status").textContent="";return}
 loading=true;$("work").style.opacity=".55";$("export").disabled=true;$("status").textContent="Carregando "+t+"...";
 try{
 if(!cache.has(t)){const [a,b,dic]=await Promise.all([load(`data/${t}/ranking.json`),load(`data/${t}/zeros.json`),load(`data/${t}/dicionarios.json`)]);const exposed=unpack(a),zeros=unpack(b,exposed.length);if(exposed.length!==meta.bases[t].n_elegiveis||zeros.length!==meta.bases[t].n_zero_estrutural)throw Error("Totais divergentes");cache.set(t,{exposed,zeros,all:exposed.concat(zeros),dic})}
 if(token!==seq)return;year=Number(t);state=cache.get(t);loading=false;$("work").style.opacity="1";
 $("heading").textContent=year===2024?"Simulação e validação histórica — 2024":"Planejamento preditivo — 2025";
 $("intro").textContent=year===2024?"Previsões a partir de informações até 2023, comparadas aos desfechos observados de 2024.":"Previsões a partir de informações até 2024; os desfechos de 2025 não foram avaliados nesta base.";
 $("retro").hidden=year!==2024;options();update();
 }catch(e){if(token===seq)$("status").textContent="Erro: "+e.message}
}
const sum=(rows,c)=>rows.reduce((a,r)=>a+(r[c]??0),0);
const sort=(rows,c)=>[...rows].sort((a,b)=>(b[c]??-Infinity)-(a[c]??-Infinity)||a.__order-b.__order);
function capacity(n){let v=Number($("cap").value);if(!Number.isFinite(v))return 0;return Math.max(0,Math.min(n,$("unit").value==="absolute"?Math.floor(v):Math.ceil(n*Math.min(100,v)/100)))}
function evaluate(rows){
 let n=rows.length,actual=sum(rows,"QT_DESISTENCIA_FUTURO"),pred=sum(rows,"desistentes_previstos"),mean=n?sum(rows,"TADA_FUTURA")/n:0,abs=0,sse=0,sst=0;
 for(const r of rows){let e=r.tada_prevista-r.TADA_FUTURA;abs+=Math.abs(e);sse+=e*e;sst+=(r.TADA_FUTURA-mean)**2}
 return {n,actual,pred,bias:pred-actual,relative:actual?100*(pred-actual)/actual:null,mae:n?abs/n:null,rmse:n?Math.sqrt(sse/n):null,r2:n>1&&sst>0?1-sse/sst:null}
}
function metricsCards(m){return [["Trajetórias avaliadas",num(m.n)],["Desistentes previstos",num(m.pred,1)],["Desistentes observados",num(m.actual)],["Erro agregado",num(m.bias,1)],["Viés relativo",m.relative===null?"—":pct(m.relative)],["MAE (p.p.)",num(m.mae,3)],["RMSE (p.p.)",num(m.rmse,3)],["R²",num(m.r2,3)]]}
function bars(m){let target=$("bars");target.replaceChildren(el("h3","Contagem prevista e observada"));let max=Math.max(m.actual,m.pred,1);for(const [name,v,cls] of [["Previsto",m.pred,""],["Observado",m.actual,"obs"]]){let b=el("div");b.className="bar "+cls;let fill=el("div");fill.style.width=100*v/max+"%";b.append(fill);target.append(el("p",name+": "+num(v,1)),b)}}
function scatter(rows){let cv=$("scatter"),ctx=cv.getContext("2d"),w=cv.width,h=cv.height,L=55,B=48,T=18,R=18;ctx.clearRect(0,0,w,h);let max=1;for(const r of rows)max=Math.max(max,r.TADA_FUTURA,r.tada_prevista);max=Math.ceil(max/5)*5;const x=v=>L+v/max*(w-L-R),y=v=>h-B-v/max*(h-B-T);ctx.font="14px system-ui";ctx.fillStyle="#586B75";ctx.strokeStyle="#D4DDE1";for(let i=0;i<=5;i++){let v=max*i/5;ctx.beginPath();ctx.moveTo(x(v),T);ctx.lineTo(x(v),h-B);ctx.moveTo(L,y(v));ctx.lineTo(w-R,y(v));ctx.stroke();ctx.fillText(num(v,1),x(v)-10,h-B+18);ctx.fillText(num(v,1),5,y(v)+4)}ctx.strokeStyle="#B56B3F";ctx.setLineDash([5,5]);ctx.beginPath();ctx.moveTo(x(0),y(0));ctx.lineTo(x(max),y(max));ctx.stroke();ctx.setLineDash([]);const step=Math.max(1,Math.ceil(rows.length/15000));ctx.fillStyle="#146D7350";for(let i=0;i<rows.length;i+=step){let r=rows[i];ctx.beginPath();ctx.arc(x(r.TADA_FUTURA),y(r.tada_prevista),2.5,0,Math.PI*2);ctx.fill()}ctx.fillStyle="#263640";ctx.fillText("TADA observada (%)",w/2-70,h-6);ctx.save();ctx.translate(14,h/2+70);ctx.rotate(-Math.PI/2);ctx.fillText("TADA prevista (%)",0,0);ctx.restore();$("scatter-note").textContent=`${num(Math.ceil(rows.length/step))} pontos exibidos de ${num(rows.length)}; métricas calculadas sobre todos. Diagonal = previsão perfeita.`}
function update(){
 if(loading)return;const rows=state.all.filter(r=>matches(r)),zero=rows.filter(r=>r.QT_PERMANENCIA===0),extra=rows.filter(r=>r.QT_PERMANENCIA>0&&r.idade_alvo>9),eligible=rows.filter(r=>r.QT_PERMANENCIA>0&&($("extra").checked||r.idade_alvo<=9));
 const c=$("criterion").value,k=capacity(eligible.length);selected=sort(eligible,fields[c]).slice(0,k);excluded=rows.filter(r=>r.QT_PERMANENCIA===0||(!$("extra").checked&&r.idade_alvo>9));page=exPage=0;
 $("status").textContent=`${num(rows.length)} trajetórias no recorte · ${num(eligible.length)} elegíveis`;
 cards("diagnosis",[["Trajetórias cadastradas",num(rows.length)],["Sem permanentes",num(zero.length)],["Extrapolação com permanentes",num(extra.length)],["Elegíveis",num(eligible.length)]]);
 $("criterion-note").textContent=notes[c];
 const pred=sum(selected,"desistentes_previstos"),perm=sum(selected,"QT_PERMANENCIA");
 cards("selection",[["Trajetórias priorizadas",num(k)],["Permanentes na lista",num(perm)],["Desistentes previstos",num(pred,1)],["Risco ponderado",perm?pct(100*pred/perm):"—"]]);
 const comp=$("comparison");comp.replaceChildren();
 if(year===2024){
  const m=evaluate(rows);cards("metrics",metricsCards(m));bars(m);scatter(rows);
  const a=evaluate(selected),b=sum(sort(eligible,bases[c]).slice(0,k),"QT_DESISTENCIA_FUTURO"),total=sum(eligible,"QT_DESISTENCIA_FUTURO");
  comp.append(el("h3","Avaliação da lista priorizada"),el("p","Comparação previsto × observado nas mesmas trajetórias selecionadas pelo CatBoost."));
  let d=el("div");d.className="kpis";for(const [l,v] of metricsCards(a))kpi(d,l,v);comp.append(d,el("h3","Comparação operacional com o baseline"));
  d=el("div");d.className="kpis";for(const [l,v] of [["Observados na lista CatBoost",num(a.actual)],["Observados na lista baseline",num(b)],["Ganho de abrangência (pessoas)",num(a.actual-b)],["Abrangência CatBoost",total?pct(100*a.actual/total):"—"],["Abrangência baseline",total?pct(100*b/total):"—"]])kpi(d,l,v);
  comp.append(d,el("p","Mesmo universo elegível, critério e capacidade. As duas listas podem conter trajetórias diferentes. Abrangência não significa desistências evitadas."));
 }
 const last=selected.at(-1);$("threshold").textContent=last?"Limiar: "+(c==="risco"?pct(100*last[fields[c]]):c==="tada"?pct(last[fields[c]]):num(last[fields[c]],2))+". Empates pela ordem original das chaves.":"Nenhuma trajetória priorizada.";
 $("export").disabled=!k;
 analysisRows=rows;analysisPage=0;renderAnalysis();renderTables();
}
function table(id,headers,rows){let t=$(id),head=el("thead"),tr=el("tr");for(const h of headers)tr.append(el("th",h));head.append(tr);let body=el("tbody");for(const row of rows){let tr=el("tr");for(const v of row){let td=el("td");if(v instanceof Node)td.append(v);else td.textContent=v;tr.append(td)}body.append(tr)}t.replaceChildren(head,body)}
function pager(id,p,n,fn){let d=$(id),a=el("button","Anterior"),b=el("button","Próxima"),max=Math.max(1,Math.ceil(n/PAGE));a.disabled=p===0;b.disabled=p+1>=max;a.onclick=()=>fn(p-1);b.onclick=()=>fn(p+1);d.replaceChildren(a,el("span",`Página ${p+1} de ${max}`),b)}
function status(r){return r.QT_PERMANENCIA===0?"Sem permanentes":r.idade_alvo>9?"Extrapolação":"Elegível"}
function context(r){return [nameIES(r),nameCourse(r),r.NU_ANO_INGRESSO,label(r,"TP_MODALIDADE_ENSINO"),label(r,"CO_UF"),num(r.QT_PERMANENCIA)]}
function renderTables(){
 const hs=["Instituição","Curso","Coorte","Modalidade","UF","Permanentes"];
 const h=["Posição",...hs,"TADA prevista","Risco previsto","Desistentes previstos"];if(year===2024)h.push("TADA observada","Erro (p.p.)","Desistentes observados","Erro de contagem");h.push("Explicação");
 table("ranking",h,selected.slice(page*PAGE,(page+1)*PAGE).map((r,i)=>{let a=[page*PAGE+i+1,...context(r),pct(r.tada_prevista),pct(100*r.risco_previsto),num(r.desistentes_previstos,2)];if(year===2024)a.push(pct(r.TADA_FUTURA),num(r.tada_prevista-r.TADA_FUTURA,2),num(r.QT_DESISTENCIA_FUTURO),num(r.desistentes_previstos-r.QT_DESISTENCIA_FUTURO,2));let b=el("button","Explicar");b.onclick=()=>explain(r);return [...a,b]}));
 pager("pages",page,selected.length,p=>{page=p;renderTables()});
 table("excluded",[...hs,"Idade-alvo","Motivo"],excluded.slice(exPage*PAGE,(exPage+1)*PAGE).map(r=>[...context(r),r.idade_alvo,status(r)]));
 pager("excluded-page",exPage,excluded.length,p=>{exPage=p;renderTables()});
}
function groupKey(r,level){
 const ies=code(r.CO_IES),cine=code(r.CO_CINE_ROTULO)??"__NULL__",uf=code(r.CO_UF)??"__NULL__";
 if(level==="ies")return [ies];
 if(level==="course")return [ies,code(r.CO_CURSO)];
 if(level==="ies_cine")return [ies,cine];
 if(level==="cine")return [cine];
 if(level==="uf")return [uf];
 return [ies,code(r.CO_CURSO),code(r.NU_ANO_INGRESSO),code(r.ANO_ORIGEM)];
}
function groupLabel(r,level){
 if(level==="ies")return [nameIES(r)+" ["+code(r.CO_IES)+"]"];
 if(level==="course")return [nameIES(r),nameCourse(r)+" ["+code(r.CO_CURSO)+"]"];
 if(level==="ies_cine")return [nameIES(r),label(r,"CO_CINE_ROTULO")];
 if(level==="cine")return [label(r,"CO_CINE_ROTULO")];
 if(level==="uf")return [label(r,"CO_UF")];
 return [nameIES(r),nameCourse(r)+" ["+code(r.CO_CURSO)+"]",String(r.NU_ANO_INGRESSO)];
}
function aggregateRows(rows,level,retro){
 const groups=new Map();
 for(const r of rows){
  const key=JSON.stringify(groupKey(r,level));
  if(!groups.has(key))groups.set(key,{key,labels:groupLabel(r,level),n:0,ies:new Set(),courses:new Set(),ing:0,perm:0,pred:0,tadaNumer:0,actual:0,tadaObsNumer:0,abs:0,sse:0,obsN:0,obsWeight:0,obsCountN:0});
  const g=groups.get(key),N=r.QT_INGRESSANTE??0,P=r.QT_PERMANENCIA??0;
  g.n++;g.ies.add(code(r.CO_IES));g.courses.add(courseKey(r));g.ing+=N;g.perm+=P;g.pred+=r.desistentes_previstos??0;g.tadaNumer+=N*(r.tada_prevista??0);
  if(retro){
   if(Number.isFinite(r.QT_DESISTENCIA_FUTURO)){g.actual+=r.QT_DESISTENCIA_FUTURO;g.obsCountN++}
   if(Number.isFinite(r.TADA_FUTURA)){let e=r.tada_prevista-r.TADA_FUTURA;g.tadaObsNumer+=N*r.TADA_FUTURA;g.obsWeight+=N;g.abs+=Math.abs(e);g.sse+=e*e;g.obsN++}
  }
 }
 return [...groups.values()].map(g=>({...g,nIES:g.ies.size,nCourses:g.courses.size,tada:g.ing?g.tadaNumer/g.ing:null,risk:g.perm?100*g.pred/g.perm:null,
  actual:retro&&g.obsCountN===g.n?g.actual:null,
  tadaObs:retro&&g.obsN===g.n&&g.obsWeight?g.tadaObsNumer/g.obsWeight:null,
  riskObs:retro&&g.obsCountN===g.n&&g.perm?100*g.actual/g.perm:null,
  mae:retro&&g.obsN===g.n?g.abs/g.obsN:null,rmse:retro&&g.obsN===g.n?Math.sqrt(g.sse/g.obsN):null}));
}
const levelHeaders={ies:["Instituição"],course:["Instituição","Oferta de curso"],ies_cine:["Instituição","Formação CINE"],cine:["Formação CINE"],uf:["UF"],trajectory:["Instituição","Oferta de curso","Coorte"]};
function analysisScope(){
 const scope=$("analysis-scope").value;
 if(scope==="selected")return selected;
 if(scope==="eligible")return analysisRows.filter(r=>r.QT_PERMANENCIA>0&&($("extra").checked||r.idade_alvo<=9));
 return analysisRows;
}
function renderAnalysis(){
 if(loading)return;
 const level=$("aggregate").value,scope=$("analysis-scope").value,retro=year===2024;
 $("sort-actual").disabled=!retro;$("sort-mae").disabled=!retro;
 if(!retro&&["actual","mae"].includes($("analysis-sort").value))$("analysis-sort").value="pred";
 let order=$("analysis-sort").value,rows=analysisScope();
 analysisGroups=aggregateRows(rows,level,retro);
 const alpha=(a,b)=>a.labels.join(" ").localeCompare(b.labels.join(" "),"pt-BR",{numeric:true});
 analysisGroups.sort((a,b)=>order==="name"?alpha(a,b):((b[order]??-Infinity)-(a[order]??-Infinity))||alpha(a,b)||a.key.localeCompare(b.key));
 analysisPage=Math.min(analysisPage,Math.max(0,Math.ceil(analysisGroups.length/PAGE)-1));
 $("analysis-note").textContent=`${num(analysisGroups.length)} linhas agregadas · ${num(rows.length)} trajetórias · ${scope==="all"?"universo completo do recorte":scope==="eligible"?"elegíveis":"lista priorizada"}. A capacidade não altera a comparação quando selecionado o universo completo ou elegível.`;
 $("analysis-export").disabled=!analysisGroups.length;
 renderAnalysisTable();
}
function analysisHeaders(){
 return [...levelHeaders[$("aggregate").value],"Trajetórias","IES distintas","Ofertas distintas","Ingressantes","Permanentes","TADA prevista (%)","Risco previsto (%)","Desistentes previstos",...(year===2024?["TADA observada (%)","Risco observado (%)","Desistentes observados","Erro contagem","MAE (p.p.)","RMSE (p.p.)"]:[])];
}
function analysisValues(g,formatted){
 const f=(x,d=0)=>formatted?num(x,d):x;
 return [...g.labels,f(g.n),f(g.nIES),f(g.nCourses),f(g.ing),f(g.perm),f(g.tada,2),f(g.risk,2),f(g.pred,2),...(year===2024?[f(g.tadaObs,2),f(g.riskObs,2),f(g.actual),f(g.actual===null?null:g.pred-g.actual,2),f(g.mae,3),f(g.rmse,3)]:[])];
}
function renderAnalysisTable(){
 table("analysis-table",analysisHeaders(),analysisGroups.slice(analysisPage*PAGE,(analysisPage+1)*PAGE).map(g=>analysisValues(g,true)));
 pager("analysis-pages",analysisPage,analysisGroups.length,p=>{analysisPage=p;renderAnalysisTable()});
}
function exportAnalysis(){
 if(loading||!analysisGroups.length)return;
 const cell=v=>{let s=String(v??"");if(typeof v==="number")s=s.replace(".",",");else if(/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};
 const lines=[["ano_alvo","universo","chave_grupo",...analysisHeaders()].map(cell).join(";"),...analysisGroups.map(g=>[year,$("analysis-scope").value,g.key,...analysisValues(g,false)].map(cell).join(";"))];
 const url=URL.createObjectURL(new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"}));
 const a=el("a");a.href=url;a.download=`comparacao_${year}_${$("aggregate").value}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function explain(r){let token=++modalSeq,y=year,d=$("detail");d.replaceChildren(el("h2",nameIES(r)+" — "+nameCourse(r)),el("p",`Coorte ${r.NU_ANO_INGRESSO} · Ano-alvo ${y}`),el("p","Carregando SHAP..."));if(!$("modal").open)$("modal").showModal();try{let b=Math.floor(r.__order/meta.shap_chunk),path=`data/${y}/shap/${String(b).padStart(5,"0")}.json`;if(!shapCache.has(path))shapCache.set(path,await load(path));if(token!==modalSeq||!$("modal").open)return;let obj=shapCache.get(path),[base,ids,vals,other]=obj.linhas[r.__order-obj.inicio];d.lastChild.remove();d.append(el("p",`Permanentes: ${num(r.QT_PERMANENCIA)} · TADA prevista: ${pct(r.tada_prevista)} · Risco previsto: ${pct(100*r.risco_previsto)} · Desistentes previstos: ${num(r.desistentes_previstos,2)}`));if(y===2024)d.append(el("p",`TADA observada: ${pct(r.TADA_FUTURA)} · Desistentes observados: ${num(r.QT_DESISTENCIA_FUTURO)} · Erro TADA: ${num(r.tada_prevista-r.TADA_FUTURA,2)} p.p.`));d.append(el("h3","Contribuições SHAP ao risco bruto"),el("p","Referência do modelo: "+pct(100*base)));let parts=ids.map((id,i)=>[meta.feature_labels[meta.features[id]],vals[i]]);parts.push(["Demais variáveis",other]);let max=Math.max(1e-9,...parts.map(x=>Math.abs(x[1])));for(const [n,v] of parts){let row=el("div"),track=el("div"),bar=el("i");row.className="shap";track.className="track";let width=50*Math.abs(v)/max;bar.style.cssText=`width:${width}%;left:${v>=0?50:50-width}%;background:${v>=0?"#B56B3F":"#146D73"}`;track.append(bar);row.append(el("span",n),track,el("strong",(v>=0?"+":"")+num(100*v,2)+" p.p."));d.append(row)}d.append(el("p",`Risco bruto: ${pct(100*r.risco_bruto)} · Risco limitado: ${pct(100*r.risco_previsto)}. SHAP não identifica causas.`))}catch(e){if(token===modalSeq)d.append(el("p","Erro: "+e.message))}}
function exportCSV(){const cols=["CO_IES","CO_CURSO","NU_ANO_INGRESSO","ANO_ORIGEM","QT_PERMANENCIA","tada_prevista","risco_previsto","desistentes_previstos"];if(year===2024)cols.push("TADA_FUTURA","QT_DESISTENCIA_FUTURO");const cell=v=>{let s=String(v??"");if(typeof v==="number")s=s.replace(".",",");else if(/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};let lines=[["posicao","ano_alvo","nome_ies","nome_curso",...cols].map(cell).join(";"),...selected.map((r,i)=>[i+1,year,nameIES(r),nameCourse(r),...cols.map(c=>r[c])].map(cell).join(";"))];let url=URL.createObjectURL(new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"}));let a=el("a");a.href=url;a.download=`priorizacao_${year}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
async function init(){try{meta=await load("data/metadados.json");filterUI();document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>switchTab(b.dataset.tab));for(const id of ["criterion","cap","extra"])$(id).onchange=update;$("unit").onchange=()=>{$("cap").max=$("unit").value==="absolute"?1000000:100;$("cap").value=$("unit").value==="absolute"?10:5;update()};$("reset").onclick=reset;$("export").onclick=exportCSV;for(const id of ["aggregate","analysis-scope","analysis-sort"])$(id).onchange=()=>{analysisPage=0;renderAnalysis()};$("analysis-export").onclick=exportAnalysis;$("close").onclick=()=>{modalSeq++;$("modal").close()};table("models",["Modelo","MAE","DP","RMSE","R²","Treino (s)"],meta.ranking.map(m=>[m.nome_modelo,num(m.mae_medio,3),num(m.mae_dp,3),num(m.rmse_medio,3),num(m.r2_medio,3),num(m.tempo_treino_medio,1)]));for(const f of await load("data/figuras.json")){let fig=el("figure"),img=el("img");img.src="figuras/"+f.arquivo;img.alt=f.titulo;img.loading="lazy";img.tabIndex=0;const show=()=>{modalSeq++;let big=el("img");big.src=img.src;big.alt=f.titulo;$("detail").replaceChildren(el("h2",f.titulo),big);if(!$("modal").open)$("modal").showModal()};img.onclick=show;img.onkeydown=e=>{if(e.key==="Enter"||e.key===" ")show()};fig.append(el("h3",f.titulo),img);$(f.bloco+"-figs").append(fig)}await switchTab("2025")}catch(e){$("status").textContent="Erro: "+e.message}}
init();
