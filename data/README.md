
# Dados do Observatório de Trajetórias Acadêmicas

## Fonte

Instituto Nacional de Estudos e Pesquisas Educacionais
Anísio Teixeira — Inep.

[Indicadores de Trajetória da Educação Superior](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/indicadores-de-trajetoria-da-educacao-superior)

## Cobertura utilizada

- Coortes de ingresso: 2010 a 2020.
- Último ano de referência: 2024.
- Abrangência: instituições de ensino superior brasileiras.

## Aquisição e processamento

O script `code/01_bronze_fluxo_ensino_superior.py`
realiza a aquisição e organização dos arquivos originais.

O script `code/02_silver_fluxo_ensino_superior.py`
padroniza os arquivos e realiza a conversão para Parquet.

O script `code/09_construir_features_longitudinais.py`
constrói as variáveis explicativas, os alvos e
o contrato de integridade temporal.

Os diretórios de entrada e saída são definidos
nas configurações iniciais dos scripts.

## Organização lógica

    data/
    ├── bronze/
    │   └── fluxo_educacao_superior/
    ├── silver/
    │   └── fluxo_educacao_superior/
    └── gold/
        └── fluxo_educacao_superior/
            └── modelagem_longitudinal/
                ├── features_longitudinais.parquet
                ├── alvos_longitudinais.parquet
                └── 09_auditoria_vazamento.json

## Restrições

As bases completas não acompanham o pacote devido
ao seu volume.

Para reproduzir os resultados da entrega, deve-se
preservar a cobertura original de coortes e anos,
evitando incorporar automaticamente novas publicações.

Eventuais revisões dos dados disponibilizados pelo
Inep podem produzir diferenças em relação às bases
utilizadas nos experimentos originais.

Nenhum dado restrito do questionário institucional
integra esta distribuição.
