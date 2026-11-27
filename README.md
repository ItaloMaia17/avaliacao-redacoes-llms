# Avaliação automática de redações do ENEM com LLMs

Projeto de pesquisa que compara modelos de linguagem na avaliação automática de redações do ENEM. O experimento varia a técnica de prompting e o formato da avaliação, confronta as notas geradas com avaliações humanas e analisa a precisão e a consistência dos resultados.

## Visão geral

O pipeline utiliza o subconjunto `sourceAWithGraders` do dataset [`kamel-usp/aes_enem_dataset`](https://huggingface.co/datasets/kamel-usp/aes_enem_dataset). As avaliações humanas consideradas são `grader_a` e `grader_b`; outras referências são ignoradas.

As redações são agrupadas pela chave composta `id_prompt::id`, para evitar colisões entre temas. A amostra principal inclui redações em que a diferença entre os avaliadores não ultrapassa 100 pontos na nota total nem 80 pontos em qualquer competência. O projeto também salva o conjunto agrupado sem esse filtro para análises complementares.

O desenho experimental combina:

- **Técnicas:** `zero-shot`, `few-shot` e `cot` (Chain of Thought).
- **Estruturas:** `holistica` (nota global de 0 a 1000) e `estruturada` (notas nas cinco competências).
- **Modelos:** Llama 3.3 70B, MIMO v2.6 Flash, Gemma 4 31B, Qwen 3.8 27B, DeepSeek V4.1 Flash e GPT-OSS 120B.

## Estrutura do repositório

```text
.
├── competencies.py          # Competências e rubricas do ENEM
├── preprocessing.py         # Download, agrupamento, limpeza e filtragem do corpus
├── models.py                # Identificadores dos modelos usados via OpenRouter
├── prompts.py               # Construção dos prompts experimentais
├── few_shot.py              # Exemplos few-shot fixos e seleção da amostra
├── run_experiments.py       # Execução e salvamento das avaliações dos modelos
├── explore_corpus.py        # Estatísticas e gráficos exploratórios
├── explore_corpus.ipynb     # Exploração interativa do corpus
├── compute_metrics.ipynb    # Comparação de precisão e consistência
└── data/
    ├── processed_essays.jsonl
    ├── processed_essays_all.jsonl
    ├── results/             # Resultados dos experimentos em JSONL
    ├── tables/              # Tabelas CSV de métricas
    └── figures/             # Gráficos gerados
```

## Requisitos

- Python 3.10 ou superior.
- Uma chave de API do [OpenRouter](https://openrouter.ai/).
- Acesso à internet para baixar o dataset e consultar a API.

Crie e ative um ambiente virtual e instale as dependências:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install python-dotenv matplotlib pandas seaborn jupyter
```

O segundo comando instala dependências usadas pelo carregamento da chave `.env`, pelos gráficos e pelos notebooks.

Configure a chave da API como variável de ambiente:

```bash
# Linux/macOS
export OPENROUTER_API_KEY="sua-chave"

# Windows PowerShell
$env:OPENROUTER_API_KEY = "sua-chave"
```

Também é possível criar um arquivo `.env` na raiz do projeto:

```text
OPENROUTER_API_KEY=sua-chave
```

O arquivo `.env` é ignorado pelo Git; não publique sua chave.

## Como executar

Execute os comandos a partir da raiz do repositório.

### 1. Preparar o corpus

Baixe e processe o dataset:

```bash
python preprocessing.py
```

O comando gera:

- `data/processed_essays.jsonl`: amostra principal, filtrada pelo limite de discordância entre avaliadores.
- `data/processed_essays_all.jsonl`: redações agrupadas com os dois avaliadores, sem o filtro de tolerância.

Cada linha é um objeto JSON com a identificação da redação, o texto, a proposta, os textos motivadores e as anotações humanas.

### 2. Validar prompts sem chamar a API

```bash
python run_experiments.py --dry-run
```

### 3. Executar experimentos

Por padrão, o script executa todas as combinações de modelos, técnicas e estruturas na fase `precisao`, usando `data/processed_essays.jsonl` e salvando os resultados em `data/results/`.

> **Atenção:** a execução completa faz chamadas à API para todas as redações e pode gerar custos. Valide primeiro com `--dry-run` ou limite o teste com `--n`.

Exemplo de execução limitada:

```bash
python run_experiments.py \
  --models llama-3.3-70b mimo-v2.6-flash \
  --techniques zero-shot cot \
  --structures holistica \
  --n 10
```

No PowerShell, o mesmo comando pode ser escrito em uma linha:

```powershell
python run_experiments.py --models llama-3.3-70b mimo-v2.6-flash --techniques zero-shot cot --structures holistica --n 10
```

Para a análise de consistência, rode múltiplas execuções por redação:

```bash
python run_experiments.py --phase consistencia --repeats 5
```

O script grava uma linha JSON por execução nos arquivos `data/results/{tecnica}_{estrutura}.jsonl`. Ele retoma automaticamente, ignorando resultados concluídos com sucesso e mantendo falhas de parsing disponíveis para nova tentativa. Use `--no-resume` para recriar os arquivos de saída do zero.

Argumentos adicionais, como `--data`, `--out-dir`, `--temperature`, `--seed`, `--max-retries` e `--request-delay`, podem ser consultados com:

```bash
python run_experiments.py --help
```

### 4. Explorar o corpus e analisar resultados

Gere estatísticas e gráficos exploratórios:

```bash
python explore_corpus.py
```

Para escolher outro arquivo de entrada:

```bash
python explore_corpus.py --data data/processed_essays_all.jsonl
```

Abra `explore_corpus.ipynb` para a exploração interativa e `compute_metrics.ipynb` para calcular e visualizar as métricas dos resultados experimentais. Execute os notebooks com a raiz do repositório como diretório de trabalho.

## Métricas

O notebook `compute_metrics.ipynb` calcula:

- **QWK** (Quadratic Weighted Kappa) e **MAE** para comparar as previsões com a média das notas de `grader_a` e `grader_b`.
- **MSE** e **RMSE** como métricas complementares.
- **Desvio padrão** e **coeficiente de variação** entre execuções para avaliar consistência.
- **Intervalos de confiança por bootstrap** para as comparações de nota total.

As comparações de precisão usam amostras comuns para manter os modelos e as condições experimentais comparáveis. Os resultados e artefatos gerados são salvos em `data/tables/` e `data/figures/`.

## Formato dos resultados

Os arquivos de resultados são JSONL: cada linha contém uma avaliação e inclui campos como `essay_key`, `model`, `technique`, `structure`, `phase`, `parsed_output`, `parse_failed` e `failure_reason`. Em avaliações estruturadas, as notas são registradas por competência; em avaliações holísticas, a saída contém uma nota global.

## Citação e dados

O pré-processamento identifica como origem do corpus o dataset `kamel-usp/aes_enem_dataset` e o trabalho de Silveira, Barbosa e Mauá (2024). Consulte a página do dataset e a publicação associada para obter os metadados bibliográficos completos e citar a fonte corretamente.
