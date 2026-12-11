
# Observatório de Trajetórias Acadêmicas (OTA)

Projeto aplicado de Aprendizagem de Máquina Supervisionada  
Universidade Federal da Paraíba — CCSA — 2026.2

## Equipe C

- Vivian Germano da Silva
- Uriel Brasileiro Holanda

## Produto

[Acessar o Observatório](https://uriel-est.github.io/AM_SUP/)

O Observatório de Trajetórias Acadêmicas é uma ferramenta de
apoio ao planejamento da permanência estudantil no ensino
superior brasileiro.

O produto estima a desistência anual por instituição, curso
e coorte de ingresso, permitindo comparar trajetórias,
explorar cenários de capacidade operacional e estabelecer
prioridades de acompanhamento.

Não realiza classificações individuais de estudantes nem
estima relações causais ou efeitos de intervenções.

## Dados

Fonte: Indicadores de Trajetória da Educação Superior — Inep.

A aquisição e organização inicial das bases aproveitaram
a infraestrutura de dados do LEAP.

| Característica | Quantidade |
|---|---:|
| Coortes | 2010–2020 |
| Último ano observado | 2024 |
| Registros longitudinais | 2.731.155 |
| Trajetórias distintas | 323.297 |
| Pares anuais consecutivos | 2.407.858 |
| Pares expostos | 1.909.740 |
| Zeros estruturais | 498.118 |

As bases completas não são distribuídas pelo repositório.
As instruções de aquisição encontram-se em `data/README.md`.

## Formulação

A unidade de análise corresponde à combinação de instituição,
curso, coorte de ingresso e ano de referência.

O modelo estima o risco condicional de desistência entre
os estudantes ainda permanentes:

$$
q_{i,t+1}=\frac{D_{i,t+1}}{P_{i,t}}
$$

A previsão da desistência anual é reconstruída considerando
a exposição da trajetória:

$$
\widehat{\mathrm{TADA}}_{i,t+1}
=100\frac{P_{i,t}}{N_i}\widehat q_{i,t+1}
$$

A quantidade esperada de desistentes corresponde a:

$$
\widehat D_{i,t+1}=P_{i,t}\widehat q_{i,t+1}
$$

Trajetórias sem estudantes permanentes recebem previsão
determinística de zero novas desistências.

## Modelo selecionado

CatBoost Regressor — especificação M7.

- 163 variáveis explicativas;
- 250 iterações;
- profundidade 7;
- learning rate de 0,08;
- regularização L2 das folhas igual a 10;
- semente 42;
- ajuste sobre trajetórias com exposição positiva;
- perda quadrática aplicada ao risco condicional.

A seleção foi realizada mediante validação temporal
expansiva, com anos-alvo de 2020 a 2023.

O ano de 2024 constitui avaliação retrospectiva complementar,
não um teste externo independente.

## Resultados

### Validação temporal — 2020 a 2023

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline histórico | 3,564 | 7,657 | 0,308 |
| CatBoost M7 | 3,507 | 7,304 | 0,369 |

### Retrospectiva — 2024

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline histórico | 1,935 | 4,799 | 0,272 |
| CatBoost M7 | 1,979 | 4,628 | 0,323 |

MAE e RMSE expressos em pontos percentuais.

Foram observadas 486.989 desistências em 2024.
O CatBoost estimou aproximadamente 425.467,
representando subestimação agregada de 12,63%.

### Utilidade operacional

Com capacidade ilustrativa de acompanhamento de 5%
das trajetórias elegíveis e priorização por quantidade
esperada de desistentes:

| Indicador | Resultado |
|---|---:|
| Trajetórias priorizadas | 5.853 |
| Desistências abrangidas pelo baseline | 253.435 |
| Desistências abrangidas pelo CatBoost | 259.568 |
| Ganho de abrangência | 6.133 |
| Abrangência do CatBoost | 53,30% |

Esses resultados representam desistências observadas
nas trajetórias selecionadas retrospectivamente,
não desistências evitadas.

## Estrutura do repositório

    AM_SUP/
    ├── code/             Scripts Python
    ├── notebooks/        Auditorias e experimentos
    ├── app/              Código-fonte da interface
    ├── docs/             Aplicação publicada
    ├── reports/          Resultados e auditorias versionados
    ├── data/             Instruções de aquisição
    ├── requirements.txt
    └── README.md

O diretório `code/` corresponde à pasta de código-fonte
(src) do projeto.

## Ambiente computacional

Criar um ambiente Python isolado e instalar as
dependências registradas em `requirements.txt`.

    python -m venv .venv

No Windows:

    .venv\Scripts\activate
    python -m pip install -r requirements.txt

As versões registradas devem corresponder ao ambiente
utilizado nos experimentos.

## Reprodução do pipeline

Obter os dados públicos do Inep conforme as instruções
em `data/README.md`.

Os scripts utilizam diretórios locais de dados e resultados.
Conferir as variáveis de configuração no início de cada
arquivo antes da execução.

A ordem principal é:

| Etapa | Scripts |
|---|---|
| Aquisição e padronização | 01 e 02 |
| Auditorias | 03–08 |
| Engenharia longitudinal | 09 |
| Baselines históricos | 23 |
| Modelos lineares regularizados | 24 |
| Regressão binomial | 25 |
| Modelo híbrido corrigido | 26b |
| Árvore e CatBoost | 27 |
| Consolidação e auditoria final | 30 |
| Figuras finais | 31 |
| Previsões e explicabilidade | 32 |
| Construção do produto | 33 |

Os demais scripts preservam etapas exploratórias e
experimentos anteriores do desenvolvimento.

O script 26 foi substituído metodologicamente pelo 26b,
que corrige o tratamento do offset histórico.

A reprodução integral exige espaço de armazenamento,
memória e tempo computacional compatíveis com o volume
das bases.

## Executar o Observatório localmente

Na raiz do repositório:

    python -m http.server 8000 --bind 127.0.0.1 --directory docs

Acessar:

http://localhost:8000

A aplicação utiliza HTML, CSS, JavaScript e resultados
previamente calculados. Não é necessário treinar o
modelo para consultar a versão publicada.

## Funcionalidades

- Retrospectiva de 2024;
- Previsões para 2025, com informações até 2024;
- Panorama das trajetórias acadêmicas;
- Avaliação de desempenho;
- Comparações nacionais por formação CINE ou nome do curso;
- Agregação institucional e territorial;
- Filtros por curso, instituição e coorte;
- Cenários de priorização por capacidade;
- Explicações locais por SHAP;
- Exportação de resultados.

A capacidade operacional modifica a seleção de
trajetórias, sem alterar as previsões do modelo.

## Limitações

- Cobertura restrita às coortes de 2010–2020;
- Ausência de avaliação dos desfechos de 2025;
- Avaliação retrospectiva de 2024 previamente explorada;
- Subestimação agregada das desistências;
- Heterogeneidade dos erros entre grupos;
- Instabilidade das taxas em pequenas coortes;
- Extrapolação para idades fora do suporte histórico;
- Ausência de intervalos de previsão por trajetória;
- Ausência de validação institucional final;
- Ausência de identificação causal.

As explicações SHAP descrevem contribuições para
as previsões, não efeitos causais das variáveis.

A utilização do produto exige avaliação contextual
e supervisão humana.

## Contribuições

Vivian Germano da Silva: auditoria das bases,
experimentos iniciais, baselines, documentação
metodológica e organização do projeto.

Uriel Brasileiro Holanda: aquisição de dados,
engenharia longitudinal, modelagem final,
consolidação, relatórios e desenvolvimento
do Observatório.

O histórico de commits registra as contribuições
computacionais de ambos os integrantes.

## Transparência sobre inteligência artificial

O ChatGPT foi utilizado como ferramenta de apoio
à programação, revisão textual, estruturação
metodológica e documentação.

A equipe responde pela conferência dos resultados,
decisões metodológicas e conteúdo entregue.

---

Projeto acadêmico — Equipe C — UFPB/CCSA — 2026.2.