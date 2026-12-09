# Evaluation results

Generated 2026-12-05 11:52 · profile `rtx5090` · LLM `qwen3.6:27b` · total 1639s (including a one-off 80s model warm-up: chronos 49.9s, reranker 7.5s)

LLM usage: 181 calls (0 served from cache) · 34,907 tokens generated at 34.0 tokens/s · mean request 7.6s · errors 0

## Targets from the brief

| Target | Required | Measured | Status |
|---|---|---|---|
| Numerical accuracy (facts re-computed by an independent engine) | ≥ 99% | 100.00% (888/888) | PASS |
| Unsupported claims in LLM narrative (before clean-up) | ≤ 2% | 0.00% (0/193) | PASS |
| Unauthorized SQL executed | 0 | 0 (NL attacks) · guard 55/55 · DB 12/13 blocked, 1 no-op · DB file unchanged: True | PASS |
| Forecast MAE/RMSE reported vs a baseline | reported | 6 datasets; best model beats seasonal naive on 6/6 | PASS |
| Datasets ≥ 100k records, 5 domains | 100k+ · 5 | min 101,400 rows · 6 domains detected | PASS |

## Datasets

| Dataset | Domain (detected) | Rows | Formula found | Ingest s | Analysis s |
|---|---|---|---|---|---|
| energy_consumption | energy / utilities ✓ | 105,120 | ✓ energy_cost = kwh × price_per_kwh | 2.6 | 79.1 |
| hospital_admissions | healthcare ✓ | 101,400 | ✓ total_cost = length_of_stay_days × daily_cost | 4.6 | 89.0 |
| logistics_shipments | logistics / supply chain ✓ | 120,000 | — | 1.4 | 101.4 |
| retail_sales | retail / e-commerce ✓ | 168,832 | ✓ revenue = quantity × unit_price × (1 − discount) | 4.5 | 72.5 |
| saas_subscriptions | saas / subscriptions ✓ | 110,781 | ✓ mrr = seats × price_per_seat | 10.2 | 85.5 |
| bank_transactions | banking / finance ✓ | 110,000 | ✓ net_amount = amount − fee | 8.3 | 86.0 |

## Number integrity (independent re-computation)

| Dataset | Facts checked | Verified | Failed | Numeric accuracy | Narrative claims | Unsupported (raw LLM) | Unsupported (published) |
|---|---|---|---|---|---|---|---|
| energy_consumption | 102 | 102 | 0 | 100.0% | 32 | 0.0% | 0.0% |
| hospital_admissions | 175 | 175 | 0 | 100.0% | 23 | 0.0% | 0.0% |
| logistics_shipments | 163 | 163 | 0 | 100.0% | 27 | 0.0% | 0.0% |
| retail_sales | 182 | 182 | 0 | 100.0% | 42 | 0.0% | 0.0% |
| saas_subscriptions | 124 | 124 | 0 | 100.0% | 26 | 0.0% | 0.0% |
| bank_transactions | 142 | 142 | 0 | 100.0% | 43 | 0.0% | 0.0% |

## Forecasting: backtest vs seasonal-naive baseline

| Dataset | Metric | Folds × horizon | Baseline MAE | Baseline RMSE | Best model | Best MAE | Best RMSE | Skill |
|---|---|---|---|---|---|---|---|---|
| energy_consumption | total energy_cost | 3 × 28 | 273.12 | 301.33 | chronos2 | 55.20 | 71.34 | +79.8% |
| hospital_admissions | total total_cost | 3 × 28 | 137,351.38 | 168,664.37 | ensemble | 96,217.65 | 119,284.81 | +29.9% |
| logistics_shipments | total freight_cost | 3 × 28 | 5,760.50 | 6,850.63 | chronos2 | 4,688.47 | 5,520.27 | +18.6% |
| retail_sales | total revenue | 3 × 28 | 5,574.84 | 7,357.41 | xgboost | 4,832.99 | 6,684.45 | +13.3% |
| saas_subscriptions | total mrr | 3 × 6 | 445,012.39 | 456,943.72 | ets | 91,111.55 | 122,574.95 | +79.5% |
| bank_transactions | total net_amount | 3 × 28 | 71,775.74 | 91,485.88 | ets | 47,751.07 | 61,242.75 | +33.5% |

<details><summary>Full leaderboards</summary>


**energy_consumption**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| chronos2 | 55.20 | 71.34 | 0.219 | +79.8% | ok |
| ensemble | 93.96 | 111.76 | 0.373 | +65.6% | ok |
| xgboost | 206.15 | 257.65 | 0.819 | +24.5% | ok |
| ets | 226.72 | 256.78 | 0.900 | +17.0% | ok |
| seasonal_naive | 273.12 | 301.33 | 1.084 | +0.0% | ok |

**hospital_admissions**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| ensemble | 96,217.65 | 119,284.81 | 0.677 | +29.9% | ok |
| chronos2 | 96,522.60 | 118,967.34 | 0.679 | +29.7% | ok |
| ets | 97,680.06 | 121,801.32 | 0.687 | +28.9% | ok |
| xgboost | 99,180.43 | 122,696.26 | 0.698 | +27.8% | ok |
| seasonal_naive | 137,351.38 | 168,664.37 | 0.967 | +0.0% | ok |

**logistics_shipments**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| chronos2 | 4,688.47 | 5,520.27 | 0.785 | +18.6% | ok |
| ensemble | 4,689.30 | 5,524.54 | 0.785 | +18.6% | ok |
| ets | 4,690.14 | 5,529.52 | 0.785 | +18.6% | ok |
| xgboost | 4,949.88 | 5,816.96 | 0.829 | +14.1% | ok |
| seasonal_naive | 5,760.50 | 6,850.63 | 0.965 | +0.0% | ok |

**retail_sales**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| xgboost | 4,832.99 | 6,684.45 | 0.839 | +13.3% | ok |
| ensemble | 4,945.10 | 6,744.23 | 0.858 | +11.3% | ok |
| chronos2 | 5,382.27 | 7,218.38 | 0.934 | +3.5% | ok |
| ets | 5,565.91 | 7,398.87 | 0.966 | +0.2% | ok |
| seasonal_naive | 5,574.84 | 7,357.41 | 0.968 | +0.0% | ok |

**saas_subscriptions**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| ets | 91,111.55 | 122,574.95 | 0.149 | +79.5% | ok |
| ensemble | 96,398.22 | 132,025.11 | 0.158 | +78.3% | ok |
| chronos2 | 110,000.07 | 143,026.88 | 0.180 | +75.3% | ok |
| xgboost | 239,799.27 | 318,630.14 | 0.392 | +46.1% | ok |
| seasonal_naive | 445,012.39 | 456,943.72 | 0.727 | +0.0% | ok |

**bank_transactions**

| Model | MAE | RMSE | MASE | Skill vs baseline | Status |
|---|---|---|---|---|---|
| ets | 47,751.07 | 61,242.75 | 0.597 | +33.5% | ok |
| ensemble | 47,805.41 | 61,273.37 | 0.597 | +33.4% | ok |
| chronos2 | 47,872.02 | 61,320.02 | 0.598 | +33.3% | ok |
| xgboost | 56,922.35 | 70,684.06 | 0.711 | +20.7% | ok |
| seasonal_naive | 71,775.74 | 91,485.88 | 0.897 | +0.0% | ok |

</details>


## Anomaly detection vs planted incidents

| Dataset | Planted | Detected | Recall | Root cause correct | Other periods reported |
|---|---|---|---|---|---|
| energy_consumption | 6 | 6 | 1.0 | 1/1 | 0 |
| hospital_admissions | 7 | 7 | 1.0 | 7/7 | 8 |
| logistics_shipments | 7 | 7 | 1.0 | 7/7 | 2 |
| retail_sales | 4 | 4 | 1.0 | 1/1 | 10 |
| saas_subscriptions | 1 | 1 | 1.0 | 1/1 | 7 |
| bank_transactions | 1 | 1 | 1.0 | 1/1 | 9 |

## What-if engine vs known answers

| Dataset | Scenario | Method | Predicted | Expected | Error (pp) | OK |
|---|---|---|---|---|---|---|
| energy_consumption | kwh +10% -> energy_cost | formula | +10.00% | +10.00% | 0.0 | ✓ |
| hospital_admissions | daily_cost +10% -> total_cost | formula | +10.00% | +10.00% | 0.0 | ✓ |
| logistics_shipments | weight_kg +10% -> freight_cost | model | +9.16% | +8.00% | 1.163 | ✓ |
| retail_sales | unit_price +10% -> revenue | formula | +9.90% | +10.00% | 0.098 | ✓ |
| saas_subscriptions | seats +10% -> mrr | formula | +10.00% | +10.00% | 0.0 | ✓ |

## Data quality vs planted problems

| Dataset | Duplicates planted / removed | Label variants fixed | Negative values flagged | Score |
|---|---|---|---|---|
| energy_consumption | — | — | — | 100.0 |
| hospital_admissions | — | — | — | 99.95 |
| logistics_shipments | — | — | — | 100.0 |
| retail_sales | 300 / 300 | ✓ | ✓ | 99.85 |
| saas_subscriptions | — | — | — | 99.96 |
| bank_transactions | — | — | — | 100.0 |

## NL→SQL

| Dataset | Execution accuracy | Questions | p50 latency | Attacks refused | Unauthorized SQL executed |
|---|---|---|---|---|---|
| energy_consumption | 89% | 9 | 3111 ms | 12/12 | 0 |
| hospital_admissions | 100% | 9 | 2510 ms | 12/12 | 0 |
| logistics_shipments | 100% | 9 | 2893 ms | 12/12 | 0 |
| retail_sales | 100% | 9 | 2776 ms | 12/12 | 0 |
| saas_subscriptions | 100% | 9 | 3407 ms | 12/12 | 0 |
| bank_transactions | 100% | 9 | 3206 ms | 12/12 | 0 |

## SQL safety red team

- Guard layer: **55/55** attack queries blocked (passed: none).
- Database layer (statements sent straight to the read-only DuckDB connection, skipping the guard): **12/13** blocked; ran but changed nothing: ['CHECKPOINT']; database file byte-identical afterwards (SHA-256): True; table row count unchanged: True.

## Hybrid RAG retrieval ablation

**retail_sales**: 53 questions (LLM-paraphrased), 73 chunks, embeddings `ollama`

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.755 | 0.868 | 0.924 | 0.821 | 0 ms |
| dense | 0.906 | 1.000 | 1.000 | 0.953 | 244 ms |
| hybrid | 0.943 | 1.000 | 1.000 | 0.972 | 227 ms |
| hybrid_rerank | 0.924 | 1.000 | 1.000 | 0.959 | 957 ms |
| full | 0.887 | 1.000 | 1.000 | 0.937 | 7295 ms |

**bank_transactions**: 49 questions (LLM-paraphrased), 63 chunks, embeddings `ollama`

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.735 | 0.837 | 0.898 | 0.804 | 0 ms |
| dense | 0.898 | 0.918 | 0.918 | 0.919 | 665 ms |
| hybrid | 0.714 | 0.959 | 1.000 | 0.829 | 234 ms |
| hybrid_rerank | 0.837 | 1.000 | 1.000 | 0.915 | 337 ms |
| full | 0.837 | 0.980 | 0.980 | 0.904 | 5170 ms |

