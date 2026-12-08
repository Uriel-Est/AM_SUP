# AM_SUP — 33_v4 (versão integral)

Execute o 33 pelo Positron, como arquivo inteiro. Ele usa os 11 parquets
Silver, os resultados aprovados do 32 em ~/reports/produto_mvp e as dez
figuras PNG do 31 em ~/reports/entrega_final/figuras/png. Ajuste REPO,
REPORTS ou SILVER no início do script se necessário. Não execute o 32.

## Comparação nacional
- Formação detalhada (CINE): classificação oficial recuperada da Silver.
- Nome do curso no Brasil: igualdade do nome após normalizar caixa,
  acentos e espaços; não agrupa nomes diferentes automaticamente.
- Instituição: opcional.
- Oferta específica (IES + curso): disponível após selecionar instituição.
- Digite no campo de pesquisa para reduzir as opções e selecione o item.
- Comparação entre instituições e cursos: escolha Instituição, Oferta,
  Instituição × formação CINE, Formação CINE, UF ou Trajetória.
- Universo: todas do recorte (padrão), elegíveis ou priorizadas.
  A capacidade só altera a comparação se escolher priorizadas.
- TADA ponderada pelos ingressantes, risco ponderado pelos permanentes;
  soma das contagens esperadas e observadas. Risco sem permanentes:
  indefinido. MAE/RMSE calculados por trajetória. Em 2025 não são exibidos
  desfechos observados. SHAP e ranking operacional permanecem individuais.

## Teste local
Se o servidor estiver aberto, Ctrl+F5 no navegador.
Caso contrário, PowerShell na raiz do repositório:
    python -m http.server 8000 --bind 127.0.0.1 --directory docs

Acesse http://localhost:8000.

1. Retrospectiva sem filtros: 190488 trajetórias, 117042 elegíveis,
   73446 zeros estruturais; MAE 1,979 p.p., RMSE 4,628 p.p., R² 0,323.
2. Capacidade 5%, contagem: 5853 priorizadas, 259568 desistentes observados
   na lista CatBoost e 253435 na lista baseline.
3. Limpe filtros. Selecione Administração pelo nome nacional ou CINE,
   instituição = Todos, agregação = Instituição. Verifique várias IES,
   se presentes no recorte. Teste também oferta específica e coorte.
4. Compare o CSV agregado com a tabela, altere capacidade e verifique
   invariância da comparação no universo completo; teste os três universos.
5. Monitoramento sem filtros: 85023 elegíveis; com extrapolação 91773.
6. Abra SHAP, exporte lista e comparação, verifique figuras e navegação.
7. Confirme docs/contrato_dados_e_vazamento.md preservado, se já existia.

Validação realizada na preparação do pacote: sintaxe Python e JavaScript
e teste sintético em Node das chaves nacionais, seis agregações,
denominadores, zeros estruturais e métricas retrospectivas. Execução com
as bases locais e teste funcional no navegador ainda pendentes.

## Publicação
Após validação, revisar git status e git diff --cached --diff-filter=D
--name-only; git add code/33_finalizar_produto.py app/ docs/; revisar
alterações e dar commit/push em desenvolvimento. GitHub Pages configurado
para desenvolvimento /docs atualizará o site. Não modificar uma tag de
entrega já publicada sem registrar a mudança.
