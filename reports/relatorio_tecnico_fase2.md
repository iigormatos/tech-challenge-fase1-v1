# Relatório Técnico — Fase 2 | Projeto 1: Otimização de Modelos de Diagnóstico de Câncer de Mama

**Curso:** Pós-Tech em Machine Learning / IA — FIAP
**Projeto:** Otimização por Algoritmos Genéticos + Interpretação Clínica via LLM
**Dataset:** Breast Cancer Wisconsin (`data/cancer-mama-diagnostico/data.csv` — 569 pacientes, 30 atributos)

**Integrantes:** Bianca Maciel (RM376200) · Eduardo O. Charrone (RM377641) ·
Guilherme Mendes Albuquerque (RM378723) · Igor Matos de Andrade (RM377344) ·
João Augusto Gonçalves de Aragão (RM377385)

> Escopo: exclusivamente o **Projeto 1** (diagnóstico de câncer de mama). Nenhuma referência ao Projeto 2 (rotas).

---

## 1. Sumário executivo

Este trabalho dá continuidade à Fase 1 (quatro modelos de classificação tabular com `GridSearchCV`) e entrega:

1. **Otimização de hiperparâmetros via Algoritmo Genético** implementado do zero (`src/ga/`), com fitness
   clínica penalizada por especificidade e sem vazamento de dados.
2. **3 experimentos** do AG com configurações distintas, comparados aos modelos originais da Fase 1 no
   conjunto de **teste** (com IC de Wilson 95% para o recall).
3. **Interpretação clínica via LLM** (padrão OpenAI-compatible, provedor Groq), com engenharia de prompt
   **zero-shot × few-shot**, verificação determinística de *grounding* e preparação para o Módulo 3.
4. **Escalabilidade automática** (Kubernetes HPA), **API FastAPI** e **observabilidade** (logs JSON +
   Prometheus).

**Resultado principal:** o AG **superou** o `GridSearchCV` da Fase 1 em qualidade do diagnóstico — por
exemplo, o **Random Forest otimizado** elevou o **F1 no teste de 0,955 → 0,985** e a **especificidade de
0,944 → 0,981**, mantendo **recall = 1,00**; o **KNN otimizado** eliminou os **2 falsos negativos** do KNN
original (recall 0,938 → 1,00).

---

## 2. Justificativa teórica e clínica dos 4 algoritmos

A base tem **569 pacientes, 30 atributos** derivados de três estatísticas por núcleo celular — **`mean`,
`se` e `worst`** — de 10 grandezas morfológicas, com forte **multicolinearidade** (`raio × perímetro`
r ≈ 0,998; `raio × área` r ≈ 0,987). Optamos por **quatro vieses indutivos distintos** para reduzir o risco
de um único conjunto de hipóteses esconder padrões e para comparar interpretabilidade × fronteiras
não-lineares:

| Modelo | Viés indutivo | Justificativa | Papel |
|---|---|---|---|
| **Regressão Logística** | Linear, paramétrico | Baseline interpretável (coeficientes auditáveis); regularização `C` lida com multicolinearidade. | Referência de interpretabilidade/sanidade. |
| **Random Forest** | Não-linear (bagging de árvores) | Captura interações e limiares; robusto a escala e multicolinearidade; SHAP estável (`TreeExplainer`). | Melhor desempenho + interpretabilidade global/local. |
| **SVM (RBF)** | Não-linear, margem máxima | Em `n` pequeno com 30 variáveis, generaliza bem; `class_weight="balanced"` compensa o 63/37. | Testa fronteira suave não-linear. |
| **KNN** | Baseado em instância | Baseline de similaridade local, sem treino; exige padronização e ajuste de `k`. | Contraponto "sem modelo". |

**Multicolinearidade e escala:** a leitura de importância é feita **por grupo de variáveis correlacionadas**.
O `Pipeline` padroniza só para LR/SVM/KNN; imputer e scaler são ajustados **somente no treino/fold**.

---

## 3. Modelagem do Algoritmo Genético

Implementação explícita em `src/ga/` (sem AutoML caixa-preta):

### 3.1 Codificação dos genes (`chromosome.py`)
- `EspecificacaoGene(nome, tipo_gene, limites_ou_escolhas, escala_log)` com tipos **float/int/categorical** e validação
  (`clip`) de limites.
- Espaços de busca por modelo (extrapolam conservadoramente as grades da Fase 1):
  - **LR:** `C ∈ [0.001, 100]` (log).
  - **RF:** `n_estimators ∈ [100,600]`, `max_depth ∈ [3,30]`, `min_samples_split ∈ [2,20]`,
    `min_samples_leaf ∈ [1,10]`, `max_features ∈ {sqrt, log2, None}`.
  - **SVM:** `C ∈ [0.01,100]` e `gamma ∈ [1e-4,10]` (log).
  - **KNN:** `n_neighbors ∈ [1,25]`, `weights ∈ {uniform, distance}`, `p ∈ {1,2}`.

### 3.2 Operadores (`operators.py`)
- **Seleção:** torneio (`tournament_k`) + **elitismo** (`elitism_count`).
- **Crossover:** uniforme com **BLX-alpha** (float/int) e troca de alelos (categorical).
- **Mutação:** gaussiana (log-gaussiana se `log_scale`), incremento/decremento inteiro e reamostragem
  categórica — sempre com `clip`. Exp 3 usa **mutação decrescente** (`0.25 → 0.05`).

### 3.3 Função fitness clínica (`fitness.py`)
Avaliada **apenas** com `StratifiedKFold` sobre `(X_train, y_train)` — sem tocar validação/teste:

```
fitness = mean_cv_recall
          - penalty_weight · max(0, 0.90 − mean_cv_specificity)
          - 0.01 · normalized_fit_time
```

O termo de especificidade evita o classificador degenerado "tudo maligno". Há **cache em memória** e
**cache em disco** (`.cache/ag/*.json`) por hash de (modelo, params, cv, seed), além de `n_jobs` opcional.
Para evitar contenção de threads, os estimadores rodam com `n_jobs=1` e o paralelismo fica em um único nível.

### 3.4 Os 3 experimentos (`optimizer.py`)
| Exp | Pop | Gerações | Crossover | Mutação | Torneio | Elitismo |
|---|---|---|---|---|---|---|
| 1 — Exploração Rápida | 12 | 10 | 0,75 | 0,15 | 2 | 1 |
| 2 — Balanceado | 24 | 20 | 0,80 | 0,10 | 3 | 2 |
| 3 — Alta Diversidade | 40 | 25 | 0,85 | 0,25→0,05 | 3 | 2 |

**Convergência** (Figura `reports/figures/ag_convergencia.png`): em todos os modelos o `best_fitness` é
monotônico não-decrescente (garantido pelo elitismo). O **Exp 3** tende a atingir a melhor fitness, por
explorar mais amplamente no início e refinar ao final.

**Melhor fitness por modelo/experimento (CV de treino):**

| Modelo | Exp 1 | Exp 2 | Exp 3 | Melhor |
|---|---|---|---|---|
| Regressão Logística | 0,9584 | 0,9586 | **0,9589** | Exp 3 |
| Random Forest | 0,9379 | 0,9373 | **0,9382** | Exp 3 |
| SVM (RBF) | 0,9567 | 0,9628 | **0,9644** | Exp 3 |
| KNN | 0,9245 | 0,9245 | 0,9245 | (empate) |

---

## 4. Comparativo: Modelos Originais (Fase 1) × Otimizados (Fase 2)

Ambos aplicam o **limiar calibrado na validação** (especificidade ≥ 90%) e reportam métricas no **teste**
(nunca visto pelo AG). Fonte: `reports/comparativo_fase1_vs_fase2.csv` e Figura
`reports/figures/comparativo_fase1_vs_fase2.png`.

| Modelo | Abordagem | Recall | IC Wilson 95% | Precision | F1 | Especificidade | ROC-AUC | FN |
|---|---|---|---|---|---|---|---|---|
| Regressão Logística | Original (GridSearchCV) | 1,000 | [0,89; 1,00] | 0,800 | 0,889 | 0,852 | 0,999 | 0 |
| Regressão Logística | **Otimizado (AG Exp 3)** | 1,000 | [0,89; 1,00] | **0,842** | **0,914** | **0,889** | 0,999 | 0 |
| Random Forest | Original (GridSearchCV) | 1,000 | [0,89; 1,00] | 0,914 | 0,955 | 0,944 | 1,000 | 0 |
| Random Forest | **Otimizado (AG Exp 3)** | 1,000 | [0,89; 1,00] | **0,970** | **0,985** | **0,981** | 0,999 | 0 |
| SVM (RBF) | Original (GridSearchCV) | 1,000 | [0,89; 1,00] | **0,821** | **0,901** | **0,870** | 1,000 | 0 |
| SVM (RBF) | Otimizado (AG Exp 3) | 1,000 | [0,89; 1,00] | 0,800 | 0,889 | 0,852 | 1,000 | 0 |
| KNN | Original (GridSearchCV) | 0,938 | [0,80; 0,98] | 1,000 | 0,968 | 1,000 | 0,997 | **2** |
| KNN | **Otimizado (AG Exp 1)** | **1,000** | [0,89; 1,00] | 0,970 | 0,985 | 0,981 | 0,999 | **0** |

**Leitura clínica:**
- **Random Forest otimizado** é o melhor equilíbrio global: recall 1,00 **com** a maior especificidade
  (0,981) e maior F1 (0,985) — menos alarmes falsos sem perder nenhum maligno.
- **KNN otimizado** eliminou os **2 falsos negativos** do original (o erro mais caro em triagem),
  elevando recall a 1,00 e F1 de 0,968 → 0,985.
- **LR e SVM** já saturam o recall em 1,00; o AG melhora a precision/especificidade da LR, mas no SVM há
  trade-off (o original é marginalmente melhor em F1). Isso evidencia que o AG **não é ganho garantido** em
  todo modelo — resultado honesto que reforça a comparação.
- O **IC de Wilson** deixa explícito que, com teste pequeno (~86 amostras, ~32 malignos), o topo do
  intervalo satura em 1,00; a comparação fina deve olhar precision/especificidade/F1.

---

## 5. Integração com LLM e engenharia de prompt

### 5.1 Abordagem
- Comunicação no padrão **OpenAI-compatible** via SDK `openai` (`src/llm/explainer.py`), configurável por
  `.env` (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_TEMPERATURE`). Provedores
  suportados sem alteração de código: **groq, gemini, ollama, openrouter, mock**.
- Nesta execução usamos **Groq** com `openai/gpt-oss-120b` (o `llama-3.3-70b-versatile` não estava
  disponível na conta; a troca foi apenas de `LLM_MODEL`, sem mudança de código).
- `LLMOutput` tipado com `explanation_text`, `provider`, `model`, `prompt_tokens`, `completion_tokens`,
  `latency_ms` — integrado à observabilidade e ao endpoint `/explain`.
- `LlmSimulada` determinístico para `pytest`/demos offline (interpola os dados reais do caso).

### 5.2 Contrato de entrada/saída (`schemas.py`)
`DadosTriagemPaciente` carrega `id_caso`, `nome_modelo`, `probabilidade_predita`,
`limiar_decisao`, `alerta_triagem`, `ic_wilson_recall`, `fatores_shap`
e o campo opcional **`observacoes_clinicas`** (alias retrocompatível `clinical_notes`) — preparação arquitetural explícita para a fusão com prontuários,
anamnese e laudos em texto livre no **Módulo 3**.

### 5.3 Engenharia de prompt (`prompts.py`)
- **`zero_shot_diagnostic_prompt`**: instrução direta de explicação clínica.
- **`few_shot_clinical_prompt`**: *system prompt* com diretrizes médicas (ferramenta de apoio à triagem;
  **vedado** afirmar diagnóstico histopatológico definitivo sem biópsia; **vedado** extrapolar números
  ausentes no payload), **2 exemplos calibrados** (alta suspeita e caso limítrofe) e resposta estruturada em
  **Síntese da Triagem**, **Fatores Biométricos Determinantes (SHAP)**, **Confiabilidade Estatística
  (Recall e IC de Wilson)** e **Conduta Clínica Sugerida**.

### 5.4 Avaliação de qualidade e grounding (`evaluator.py`)
- **8 casos representativos** do teste (TP, TN, FP e limítrofes próximos ao limiar).
- **Verificador determinístico de grounding**: confere probabilidade, limiar, top-3 SHAP e IC de Wilson
  contra o payload, sem contradição numérica.
- **Rubrica (1–5)**: Clareza Clínica, Fidelidade ao SHAP, Acionabilidade Médica e Segurança Assistencial.
- **Intervalo entre chamadas** configurável (`LLM_EVAL_DELAY_SECONDS`; 2,0s por padrão para cloud) para
  evitar HTTP 429.

**Resultados reais (Groq, `openai/gpt-oss-120b`, 8 casos):** fonte `reports/llm_avaliacao_comparativa.csv` e
Figura `reports/figures/llm_avaliacao_comparativa.png`.

| Estratégia | Grounding | Clareza | Fidelidade SHAP | Acionabilidade | Segurança | Média |
|---|---|---|---|---|---|---|
| zero_shot | 100% | 2,88 | 5,00 | 5,00 | 3,50 | 4,09 |
| **few_shot** | 100% | **5,00** | 5,00 | 4,88 | 2,88 | **4,44** |

**Interpretação:** o **few-shot** produziu respostas **muito mais estruturadas** (clareza 5,00 vs 2,88) e
com maior média geral (4,44 vs 4,09). Ambas as estratégias mantiveram **grounding de 100%** — ou seja, a
LLM **não inventou números** em nenhum dos 8 casos. A segurança assistencial do zero-shot foi pontuada
levemente maior por conter, em alguns casos, ressalvas mais explícitas; ainda assim, o few-shot entrega a
estrutura exigida pelo enunciado.

### 5.5 Preparação para o Módulo 3 (`observacoes_clinicas`)
Demonstração real em `reports/llm_exemplo_clinical_notes.md`: um caso com anamnese em texto livre
("Paciente de 54 anos, histórico familiar…, BI-RADS 4") foi fundido ao payload e a LLM gerou explicação com
**grounding válido**. Isso comprova a ponte arquitetural para dados textuais do Módulo 3.
*Observação:* os valores SHAP individuais aparecem em espaço padronizado (após `StandardScaler`), por isso
magnitudes grandes; na apresentação ao médico recomenda-se reescalá-los para o domínio original.

---

## 6. Arquitetura de escalabilidade, API e observabilidade

### 6.1 API FastAPI (`src/api/app.py`)
Endpoints documentados via OpenAPI (`/docs`): `GET /health`, `GET /metrics`, `POST /predict`
(predição + SHAP local) e `POST /explain` (predição + SHAP + explicação clínica via LLM, retornando
`provider`, `llm_model`, `grounding_valid`, latências e tokens).

### 6.2 Observabilidade (`src/monitoring/observability.py`)
- **Logging estruturado em JSON** com `request_id`, `timestamp`, `endpoint`, `model_name`,
  `inference_latency_ms`, `llm_latency_ms`, `prompt_tokens`, `completion_tokens`, `grounding_valid`.
- **Métricas Prometheus**: contadores de requisições/alertas/chamadas LLM e histogramas de latência de
  inferência ML e de geração LLM.

### 6.3 Escalabilidade automática (Kubernetes)
- `infra/k8s/deployment.yaml`: `requests`/`limits` de CPU/memória, *liveness* e *readiness* probes em
  `/health`, `replicas: 2`.
- `infra/k8s/hpa.yaml`: **HorizontalPodAutoscaler** `autoscaling/v2`, **2 → 10 réplicas**, escalando por
  **CPU (70%)** e **Memória (80%)**, com `behavior` de scale up/down estabilizado.
- `docker-compose.yml`: serviços `api` (8000), `jupyter` (8888) e `prometheus` (9090).

### 6.4 Diagramas (Mermaid)

```mermaid
flowchart LR
    C[Cliente / Médico] -->|POST /predict| API[FastAPI]
    C -->|POST /explain| API
    API --> SVC[ModelService<br/>RF otimizado + SHAP]
    SVC --> LLM[LLM OpenAI-compatible<br/>Groq/Gemini/Ollama/OpenRouter/Mock]
    API --> OBS[Observabilidade<br/>logs JSON + Prometheus]
    PROM[Prometheus] -->|scrape /metrics| API
    subgraph K8s[Kubernetes]
        HPA[HPA 2→10 réplicas] --> API
    end
```

```mermaid
flowchart TD
    A[data.csv] --> B[Split 70/15/15 estratificado]
    B -->|Treino| C[AG: StratifiedKFold 5<br/>fitness clínica]
    C --> D[Melhores hiperparâmetros]
    D -->|refit treino| E[Calibrar limiar na VALIDAÇÃO<br/>especificidade ≥ 0.90]
    E -->|avalia 1x| F[Métricas no TESTE<br/>Recall + IC Wilson]
    F --> G[SHAP local por caso]
    G --> H[LLM: zero-shot / few-shot]
    H --> I[Grounding + rubrica 1–5]
```

---

## 7. Desafios enfrentados e soluções

| Desafio | Solução |
|---|---|
| **Modelo Groq indisponível** (`llama-3.3-70b-versatile` → HTTP 404) | Listagem de modelos da conta e troca para `openai/gpt-oss-120b` via `LLM_MODEL` no `.env`, **sem alterar código** (padrão OpenAI-compatible). |
| **Custo de tempo do AG** (4 modelos × 3 experimentos × 5 folds) | **Cache em disco** (`.cache/ag/*.json`) por hash de configuração + `n_jobs=1` nos estimadores (evita contenção de threads); reexecuções ficaram quase instantâneas. |
| **Vazamento de dados** | AG usa **apenas** `(X_train, y_train)` na CV; limiar calibrado na validação; teste avaliado uma vez. Testes automatizados (`tests/test_fitness_no_leakage.py`) garantem isso. |
| **Classe desbalanceada (63/37) e erro caro = falso negativo** | `class_weight="balanced"`, métrica prioritária = recall, piso de especificidade ≥ 0,90 e **penalização na fitness** do AG. |
| **Grounding de LLM** | Verificador determinístico + prompt few-shot com regra "não extrapolar números"; 100% de grounding nos 8 casos. |
| **Reprodutibilidade multi-ambiente** (Colab/venv/Docker/Jupyter) | Setup com `_achar_raiz()` nos notebooks, `requirements.txt` com faixas `>=`, `Dockerfile` multi-modo (`APP_MODE`) e `PYTHONPATH=/app`. |

---

## 8. Como reproduzir

```bash
# venv local
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q                                   # suíte de testes (modo mock)
python scripts/build_artifacts.py --no-nb          # AG + comparação + LLM + figuras
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  notebooks/01_principal.ipynb notebooks/03_otimizacao_ag_e_llm.ipynb

# API / Docker
uvicorn src.api.app:app --port 8000                # docs em /docs
docker compose up --build                          # api + prometheus
docker compose up --build jupyter                  # JupyterLab :8888 (token: fiap)
```

**Artefatos gerados:** `reports/comparativo_fase1_vs_fase2.csv`, `reports/ag_historico.csv`,
`reports/llm_avaliacao_comparativa.csv`, `reports/llm_exemplo_clinical_notes.md` e as figuras
`reports/figures/{ag_convergencia,comparativo_fase1_vs_fase2,llm_avaliacao_comparativa}.png` (dpi=150).
