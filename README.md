# Detecção de Fraudes em Cartões de Crédito com Machine Learning

Projeto completo de Ciência de Dados e Machine Learning para identificar transações fraudulentas em cartões de crédito utilizando Python, com foco em **dados extremamente desbalanceados**, **prevenção de vazamento de dados (*data leakage*)**, **comparação rigorosa de modelos**, **ajuste de limiar orientado ao negócio** e **explicabilidade com SHAP**.

---

## 1. Objetivo

Construir e documentar um pipeline ponta a ponta — da análise exploratória à avaliação final em dados inéditos e explicabilidade — capaz de detectar transações fraudulentas equilibrando **captura de fraudes (Recall)** e **controle de falsos alertas (Precisão)**.

---

## 2. Contextualização do Problema

A detecção de fraudes em cartões de crédito apresenta desafios clássicos de Machine Learning aplicado a negócios:

- **Desbalanceamento extremo:** apenas `0,173%` das transações originais são fraudes (~1 fraude para cada 578 transações legítimas). Um classificador ingênuo que sempre prevê "normal" atinge **99,83% de acurácia** sem detectar nenhuma fraude.
- **Custo assimétrico dos erros:** deixar passar uma fraude (*Falso Negativo*) gera prejuízo financeiro direto; bloquear uma compra legítima (*Falso Positivo*) gera atrito com o cliente e custo operacional de análise.
- **Rigor metodológico contra *data leakage*:** qualquer padronização, seleção de hiperparâmetros, balanceamento ou escolha de limiar feita usando informações do conjunto de teste invalida a estimativa real de generalização.

---

## 3. Origem e Descrição da Base de Dados

- **Fonte:** carregada diretamente via URL no notebook (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem versionar o arquivo CSV no repositório.
- **Volume original:** `284.807` transações e `31` colunas (`0` valores ausentes).
- **Variáveis:**
  - `Time`: segundos decorridos entre a primeira transação e cada registro (~48 horas).
  - `Amount`: valor monetário da transação (forte assimetria à direita: mediana `22,00`, média `88,35`, máximo `25.691,16`).
  - `V1` a `V28`: componentes numéricas resultantes de transformação PCA para preservação da privacidade.
  - `Class`: variável-alvo (`0` = transação normal, `1` = fraude).
- **Tratamento metodológico de duplicatas:** foram removidas `1.081` linhas idênticas em todas as colunas (`0,380%`, sendo `1.062` normais e `19` fraudes) em uma cópia do DataFrame, resultando em **`283.726` registros** (`283.253` normais e `473` fraudes — `0,1667%`). Essa remoção é documentada como decisão metodológica para evitar repetição de observações entre treino e teste (e não prova de erro na origem).

![Distribuição das Classes](imagens/01_distribuicao_classes.png)

---

## 4. Tecnologias Utilizadas

- **Linguagem:** Python 3.13
- **Manipulação e Análise:** `pandas`, `numpy`
- **Visualização:** `matplotlib`, `seaborn`
- **Modelagem e Validação:** `scikit-learn`, `xgboost`, `imbalanced-learn`
- **Explicabilidade:** `shap`
- **Ambiente:** Jupyter Notebook

---

## 5. Estrutura do Projeto

```text
deteccao-fraudes-cartao-credito/
│
├── notebooks/
│   └── deteccao_fraudes_cartao_credito.ipynb
│
├── imagens/
│   ├── 01_distribuicao_classes.png
│   ├── 02_distribuicao_amount.png
│   ├── 03_comparacao_modelos_metricas.png
│   ├── 04_matrizes_confusao_baseline.png
│   ├── 05_curvas_roc_pr_baseline.png
│   ├── 06_impacto_limiar_decisao.png
│   ├── 07_comparacao_balanceamento.png
│   ├── 08_avaliacao_final_teste.png
│   ├── 09_shap_importancia_global.png
│   ├── 10_shap_summary_plot.png
│   └── 11_shap_waterfall_individual.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 6. Etapas de Desenvolvimento

1. **Exploração dos dados (EDA):** auditoria de dimensões, tipos, nulos, duplicatas e desbalanceamento severo.
2. **Preparação dos dados:** remoção de duplicatas em cópia, transformação `np.log1p` em `Amount` (reduzindo assimetria de `16,98` para `0,16`), padronização via `ColumnTransformer` + `Pipeline` e divisão estratificada (`80%` treino: `226.980` registros / `378` fraudes; `20%` teste intocado: `56.746` registros / `95` fraudes).
3. **Treinamento baseline (`StratifiedKFold`, 5 folds):** comparação justa de `LogisticRegression`, `RandomForestClassifier` (`class_weight='balanced'`) e `XGBClassifier` (`scale_pos_weight = 599,48`) sobre exatamente os mesmos folds.
4. **Avaliação comparativa (OOF):** matrizes de confusão, `classification_report`, curvas ROC e Precision-Recall (utilizando `average_precision_score` — **Average Precision / AP**).
5. **Otimização (`GridSearchCV`) e limiar de decisão:** ajuste de hiperparâmetros para XGBoost e Random Forest (`scoring='average_precision'`) e análise operacional de limiares sobre previsões out-of-fold, congelando o limiar em **`0.10`** antes de tocar o conjunto de teste.
6. **Tratamento do desbalanceamento:** comparação controlada via `imblearn.pipeline.Pipeline` nos mesmos 5 folds.
7. **Avaliação final e explicabilidade (SHAP):** ajuste do pipeline congelado em todo o treino, avaliação única no conjunto de teste e interpretação global e individual via `shap.TreeExplainer`.

![Distribuição de Amount](imagens/02_distribuicao_amount.png)

---

## 7. Comparação dos Modelos (Baseline — Previsões Out-of-Fold, Limiar `0.50`)

| Modelo | Acurácia | Precisão (1) | Recall (1) | F1-score (1) | ROC-AUC | Average Precision (AP) | VP | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Regressão Logística** | `0.9754` | `0.0584` | `0.9127` | `0.1098` | `0.9800` | `0.7354` | 345 | 33 | 5.560 |
| **Random Forest** | `0.9995` | `0.9205` | `0.7963` | `0.8539` | `0.9524` | `0.8350` | 301 | 77 | 26 |
| **XGBoost** | `0.9995` | `0.8864` | `0.8254` | `0.8548` | `0.9812` | `0.8460` | 312 | 66 | 40 |
| *Ingênuo (sempre 0)* | *0.9983* | *0.0000* | *0.0000* | *0.0000* | *0.5000* | *0.0017* | *0* | *378* | *0* |

![Curvas ROC e Precision-Recall Baseline](imagens/05_curvas_roc_pr_baseline.png)

### Otimização (`GridSearchCV`, 5 folds, `scoring='average_precision'`)
- **XGBoost Otimizado** (`max_depth=6`, `learning_rate=0.1`, **`scale_pos_weight=1`**): **AP (CV) = `0.8549`** | AP (OOF) = `0.8539` | ROC-AUC (OOF) = `0.9831`.
- **Random Forest Otimizado** (`max_depth=None`, `min_samples_leaf=1`): **AP (CV) = `0.8372`** | AP (OOF) = `0.8350` | ROC-AUC (OOF) = `0.9524`.

Um achado empírico relevante: no XGBoost, `scale_pos_weight=1` superou tanto `10` quanto a razão teórica `599,48` em Average Precision.

---

## 8. Tratamento do Desbalanceamento (`imblearn.pipeline.Pipeline`, XGBoost Otimizado)

Todos os samplers foram aplicados **exclusivamente nos dados de treinamento de cada fold**, após `np.log1p` e `StandardScaler`:

| Experimento | AP (CV média ± dp) | AP (OOF) | ROC-AUC (OOF) | Precisão (0.5) | Recall (0.5) | F1 (0.5) | VP | FN | FP | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Dados Originais** | **`0.8549 ± 0.0346`** | **`0.8539`** | **`0.9831`** | **`0.9434`** | `0.7937` | **`0.8621`** | 300 | 78 | **18** | 18,3 |
| **B — Random Undersampling** | `0.7511 ± 0.0741` | `0.7212` | `0.9809` | `0.0484` | `0.9074` | `0.0918` | 343 | 35 | 6.751 | 3,4 |
| **C — Random Oversampling** | `0.8503 ± 0.0290` | `0.8466` | `0.9791` | `0.8807` | `0.8201` | `0.8493` | 310 | 68 | 42 | 34,2 |
| **D — SMOTE** | `0.8384 ± 0.0344` | `0.8365` | `0.9781` | `0.6549` | `0.8333` | `0.7334` | 315 | 63 | 166 | 33,7 |

![Comparação das Estratégias de Balanceamento](imagens/07_comparacao_balanceamento.png)

- **Conclusão:** manter os **Dados Originais** combinados ao ajuste de limiar superou todas as técnicas de reamostragem em Average Precision, com menor complexidade e quase metade do tempo de execução de Oversampling/SMOTE.

---

## 9. Escolha do Modelo Final e Limiar Congelado

- **Modelo final:** `Pipeline` (`ColumnTransformer` com `np.log1p` + `StandardScaler` → `XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1)`), treinado em **Dados Originais**.
- **Limiar congelado:** **`0.10`** — escolhido **exclusivamente a partir dos dados de treinamento/OOF, antes da avaliação final no conjunto de teste**, por entregar o melhor compromisso operacional no OOF (`315 VP`, `63 FN`, `39 FP`, Precisão `88,98%`, Recall `83,33%`), evitando o ganho marginal pequeno e o aumento de falsos positivos observado no limiar `0.05` (`+4 VP` ao custo de `+14 FP`).

---

## 10. Métricas e Resultados Finais no Conjunto de Teste (Intocado)

Avaliação única sobre **`56.746` transações inéditas** (`56.651` normais e `95` fraudes) com limiar congelado em `0.10`:

| Métrica | Validação OOF (Limiar `0.10`) | Conjunto de Teste Final (Limiar `0.10`) |
|---|---:|---:|
| **Precisão (Fraude)** | `0.8898` | **`0.9048`** |
| **Recall (Fraude)** | `0.8333` | **`0.8000`** |
| **F1-score (Fraude)** | `0.8607` | **`0.8492`** |
| **Average Precision (AP)** | `0.8539` | **`0.8337`** |
| **ROC-AUC** | `0.9831` | **`0.9782`** |
| **Acurácia** | `0.9995` | **`0.9995`** |
| **Fraudes detectadas (VP)** | 315 / 378 | **76 / 95 (80,0%)** |
| **Fraudes perdidas (FN)** | 63 | **19** |
| **Falsos alertas (FP)** | 39 / 226.602 | **8 / 56.651 (0,014%)** |

![Avaliação Final no Conjunto de Teste](imagens/08_avaliacao_final_teste.png)

> **Nota sobre generalização:** a pequena queda de AP (`0.8539` → `0.8337`) e Recall (`83,33%` → `80,00%`) está dentro da variabilidade natural entre folds (`± 0.0346`) e é coerente com o leve otimismo esperado quando hiperparâmetros e OOF compartilham os mesmos folds. Em dados nunca vistos, o modelo manteve **90,48% de precisão** (apenas 8 falsos alertas em mais de 56 mil transações legítimas) enquanto detectou **80% das fraudes**.

---

## 11. Explicabilidade com SHAP

A interpretabilidade foi conduzida com `shap.TreeExplainer` sobre uma amostra estratificada de `5.000` transações do conjunto de teste e em previsões individuais:

- **Importância global (`|SHAP|` médio):** as 5 variáveis com maior impacto médio nas previsões foram **`V4` (`0,9949`)**, **`V14` (`0,6570`)**, **`V12` (`0,4910`)**, **`V10` (`0,4759`)** e **`V19` (`0,3127`)**, com `Time` (`0,2296`, 9º) e `Amount` (`0,174`, 14º) no Top 15.
- **Direção do impacto:** valores elevados de `V4` e valores fortemente negativos de `V14`, `V12` e `V10` deslocam as previsões do modelo em direção à classe `Fraude (1)`.
- **Análise individual (exemplo de Verdadeiro Positivo — Índice `42009`, `Amount = 112,33`, `proba = 1,0000`):** partindo do valor-base `E[f(X)] = -8,806`, as principais contribuições positivas foram `V14` (`+8,96`), `V10` (`+2,13`), `V4` (`+1,58`), `V17` (`+1,47`), `V12` (`+1,23`) e `Amount` (`+0,82`).
- **Ressalva metodológica:** os valores SHAP quantificam **associação e contribuição matemática dentro do modelo**, não relação causal no mundo real.

![SHAP Summary Plot](imagens/10_shap_summary_plot.png)
![SHAP Waterfall Individual](imagens/11_shap_waterfall_individual.png)

---

## 12. Principais Aprendizados

1. **Acurácia e ROC-AUC isolados mascaram falsos positivos** em bases altamente desbalanceadas; **Average Precision (AP)** e a análise explícita de **VP, FN e FP** são indispensáveis.
2. **Heurísticas teóricas precisam de validação empírica:** `scale_pos_weight=1` e **Dados Originais + ajuste de limiar** superaram `scale_pos_weight ≈ 599`, Undersampling, Oversampling e SMOTE.
3. **Disciplina de validação evita decisões ilusórias:** manter o pré-processamento e os samplers dentro de `Pipeline`/`ImbPipeline` e congelar hiperparâmetros + limiar antes de tocar `X_test` produziu uma avaliação final honesta e reproduzível.

---

## 13. O que Mudou em Relação à Abordagem Original da Expert

Em relação ao roteiro base proposto, foram introduzidas evoluções metodológicas e experimentais para aumentar o rigor estatístico e aproximar o pipeline de boas práticas de Ciência de Dados:

- **Remoção metodológica de duplicatas:** remoção de `1.081` registros idênticos em todas as colunas em uma cópia do DataFrame (`284.807` → `283.726`) para evitar repetição da mesma observação entre treino e teste.
- **Validação cruzada estratificada + previsões *out-of-fold* (OOF):** toda comparação de modelos, ajuste de hiperparâmetros e análise de limiar foi conduzida em `StratifiedKFold` (5 folds), mantendo o conjunto de teste (`20%`) completamente intocado até a avaliação final única.
- **Prevenção estrita de *data leakage*:** encapsulamento de `np.log1p` (em `Amount`) e `StandardScaler` dentro de `ColumnTransformer` + `Pipeline` / `imblearn.pipeline.Pipeline`, garantindo que cada fold ajuste suas estatísticas somente nos dados de treinamento.
- **`GridSearchCV` orientado por `average_precision`:** otimização de hiperparâmetros tanto no **XGBoost** quanto no **Random Forest** usando **Average Precision (AP)** em vez de *recall* isolado, evitando modelos com excesso de falsos positivos — o que revelou empiricamente que `scale_pos_weight=1` superou o peso teórico (`~599`).
- **Escolha e congelamento do limiar em `0.10`:** em vez de adotar `0.30` ou `0.50` arbitrariamente, o limiar foi analisado em previsões OOF e congelado em **`0.10`** com base no compromisso operacional entre fraudes detectadas e falsos alertas, antes de avaliar o conjunto de teste.
- **Experimento controlado de balanceamento:** comparação direta de **Dados Originais** vs. **Random Undersampling**, **Random Oversampling** e **SMOTE** sobre os mesmos 5 folds e o mesmo XGBoost otimizado, comprovando que os dados originais com ajuste de limiar entregaram o melhor equilíbrio geral.

---

## 14. Como Executar o Projeto

```bash
# 1. Clone o repositório
git clone https://github.com/fernandosvale/deteccao-fraudes-cartao-credito.git
cd deteccao-fraudes-cartao-credito

# 2. Crie e ative um ambiente virtual (opcional, recomendado)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Abra e execute o notebook
jupyter notebook notebooks/deteccao_fraudes_cartao_credito.ipynb
```

> O dataset é baixado automaticamente da URL oficial durante a execução do notebook (requer conexão com a internet).

---

## 15. Limitações e Possíveis Melhorias Futuras

### Limitações do Estudo
- **Anonimização por PCA (`V1`–`V28`):** impede traduzir diretamente as variáveis mais influentes em atributos interpretáveis de negócio (como país, categoria do estabelecimento ou canal de compra).
- **Desbalanceamento extremo (`0,1667%`):** o volume absoluto de fraudes é pequeno (`473` após limpeza, `95` no teste), o que gera variabilidade natural entre amostras e exige cautela ao generalizar pequenas diferenças de métricas.
- **Custo dos falsos negativos:** mesmo com `80,0%` de Recall no teste, **19 fraudes não foram detectadas**; dependendo do valor monetário envolvido, cada falso negativo pode representar prejuízo financeiro relevante.
- **Prontidão para produção:** este projeto tem caráter **experimental e demonstrativo** e **não está pronto para implantação direta em produção**. Para uso produtivo seriam necessários validação temporal (*out-of-time*), calibração formal de probabilidades, modelagem de custo financeiro por transação, testes de latência e monitoramento contínuo de *concept drift*.

### Possíveis Melhorias Futuras
- **Validação cruzada aninhada (*nested CV*):** elimina completamente qualquer leve otimismo na escolha conjunta de hiperparâmetros e limiar.
- **Calibração de probabilidades:** avaliar curvas de calibração (*Brier Score*, *Platt Scaling* ou regressão isotônica) caso as probabilidades sejam usadas diretamente no cálculo de perda esperada ($P(\text{fraude}) \times \text{Amount}$).
- **Função de custo financeiro explícita:** otimizar o limiar incorporando o valor monetário (`Amount`) das fraudes evitadas versus o custo fixo de revisão de cada falso alerta.
- **Monitoramento temporal (*concept drift*):** a base cobre apenas ~48 horas; em ambiente produtivo, seria essencial dividir treino/teste temporalmente (*out-of-time*) e monitorar a degradação do modelo ao longo do tempo.
- **Testes com outros algoritmos de *gradient boosting*:** comparar `LightGBM` e `CatBoost` sob o mesmo protocolo experimental.
