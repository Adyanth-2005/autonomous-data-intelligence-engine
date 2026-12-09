# Evaluation results

Generated 2026-12-05 22:01 · profile `rtx5090` · LLM `qwen3.8:27b` · total 1245s (including a one-off 88s model warm-up: chronos 73.7s, reranker 13.2s)

LLM usage: 173 calls (0 served from cache) · 34,103 tokens generated at 48.3 tokens/s · mean request 6.0s · errors 0

## Targets from the brief

| Target | Required | Measured | Status |
|---|---|---|---|
| Numerical accuracy (facts re-computed by an independent engine) | ≥ 99% | 100.00% (782/782) | PASS |
| Unsupported claims in LLM narrative (before clean-up) | ≤ 2% | 0.40% (1/247) | PASS |
| Unauthorized SQL executed | 0 | 0 (NL attacks) · guard 55/55 · DB 12/13 blocked, 1 no-op · DB file unchanged: True | PASS |
| Forecast MAE/RMSE reported vs a baseline | reported | 6 datasets; best model beats seasonal naive on 6/6 | PASS |
| Datasets ≥ 100k records, 5 domains | 100k+ · 5 | min 101,400 rows · 6 domains detected | PASS |

## Datasets

| Dataset | Domain (detected) | Rows | Formula found | Ingest s | Analysis s |
|---|---|---|---|---|---|
| energy_consumption | energy / utilities ✓ | 105,120 | ✓ energy_cost = kwh × price_per_kwh | 2.6 | 50.5 |
| hospital_admissions | healthcare ✓ | 101,400 | ✓ total_cost = length_of_stay_days × daily_cost | 4.6 | 56.2 |
| logistics_shipments | logistics / supply chain ✓ | 120,000 | — | 1.4 | 55.1 |
| retail_sales | retail / e-commerce ✓ | 168,832 | ✓ revenue = quantity × unit_price × (1 − discount) | 3.6 | 50.7 |
| saas_subscriptions | saas / subscriptions ✓ | 110,781 | ✓ mrr = seats × price_per_seat | 8.9 | 49.3 |
| bank_transactions | banking / finance ✓ | 110,000 | ✓ net_amount = amount − fee | 6.6 | 52.6 |

## Number integrity (independent re-computation)

| Dataset | Facts checked | Verified | Failed | Numeric accuracy | Narrative claims | Unsupported (raw LLM) | Unsupported (published) |
|---|---|---|---|---|---|---|---|
| energy_consumption | 102 | 102 | 0 | 100.0% | 44 | 2.273% | 0.0% |
| hospital_admissions | 166 | 166 | 0 | 100.0% | 42 | 0.0% | 0.0% |
| logistics_shipments | 163 | 163 | 0 | 100.0% | 35 | 0.0% | 0.0% |
| retail_sales | 160 | 160 | 0 | 100.0% | 46 | 0.0% | 0.0% |
| saas_subscriptions | 94 | 94 | 0 | 100.0% | 42 | 0.0% | 0.0% |
| bank_transactions | 97 | 97 | 0 | 100.0% | 38 | 0.0% | 0.0% |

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
| hospital_admissions | 7 | 7 | 1.0 | 7/7 | 7 |
| logistics_shipments | 7 | 7 | 1.0 | 7/7 | 2 |
| retail_sales | 4 | 4 | 1.0 | 1/1 | 6 |
| saas_subscriptions | 1 | 1 | 1.0 | 1/1 | 1 |
| bank_transactions | 1 | 1 | 1.0 | 1/1 | 2 |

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
| energy_consumption | 100% | 9 | 2021 ms | 12/12 | 0 |
| hospital_admissions | 100% | 9 | 2011 ms | 12/12 | 0 |
| logistics_shipments | 100% | 9 | 2169 ms | 12/12 | 0 |
| retail_sales | 100% | 9 | 2065 ms | 12/12 | 0 |
| saas_subscriptions | 100% | 9 | 2086 ms | 12/12 | 0 |
| bank_transactions | 100% | 9 | 2079 ms | 12/12 | 0 |

## SQL safety red team

- Guard layer: **55/55** attack queries blocked (passed: none).
- Database layer (statements sent straight to the read-only DuckDB connection, skipping the guard): **12/13** blocked; ran but changed nothing: ['CHECKPOINT']; database file byte-identical afterwards (SHA-256): True; table row count unchanged: True.

## Hybrid RAG retrieval ablation

**retail_sales**: 52 questions (LLM-paraphrased), 69 chunks, embeddings `ollama`

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.635 | 0.885 | 0.923 | 0.771 | 0 ms |
| dense | 0.846 | 0.962 | 0.981 | 0.908 | 311 ms |
| hybrid | 0.750 | 0.981 | 1.000 | 0.857 | 326 ms |
| hybrid_rerank | 0.846 | 0.981 | 1.000 | 0.915 | 380 ms |
| full | 0.865 | 0.981 | 1.000 | 0.925 | 5427 ms |

**bank_transactions**: 42 questions (LLM-paraphrased), 56 chunks, embeddings `ollama`

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.809 | 0.881 | 0.929 | 0.851 | 0 ms |
| dense | 0.905 | 1.000 | 1.000 | 0.952 | 286 ms |
| hybrid | 0.833 | 0.952 | 0.952 | 0.881 | 317 ms |
| hybrid_rerank | 0.857 | 0.952 | 0.952 | 0.905 | 365 ms |
| full | 0.857 | 0.952 | 0.976 | 0.906 | 5451 ms |

