# Autonomous Data Intelligence Engine

Upload any CSV, Excel or JSON file and a team of eight agents profiles it, cleans it, recommends and computes KPIs,
forecasts it, finds and explains anomalies, runs what-if scenarios and writes an executive summary. You can then ask it
questions in plain English: exact numbers come from guarded, read-only SQL and explanations from hybrid RAG over the
analysis.

**Every number is a fact with an ID, the SQL or method that produced it, and an independent recomputation.** The local
language model writes words and fact placeholders such as `{{F12}}`, never digits, and a Validation Agent recomputes
every fact through a different engine before anything is published. Everything runs locally: Ollama, DuckDB and an
RTX 5090 Laptop GPU (24 GB) for the LLM, embeddings, the Chronos-2 forecaster, the cross-encoder reranker and XGBoost. Every GPU or LLM
component has a deterministic fallback, so the same code also runs on a laptop CPU or fully offline.

**Live demo:** [data-intel-engine.vercel.app](https://data-intel-engine.vercel.app). The app itself runs on the
author's laptop GPU, so it is online only while that laptop is, and it asks for the access code you were given
([how it is hosted](#live-demo-vercel--cloudflare)).

<!-- RESULTS:START -->
## Results at a glance

Measured by `scripts/run_eval.py` on six generated datasets (five domains plus a blind one, 101k to 169k rows each,
with planted anomalies, formulas and data problems whose ground truth is stored next to each file), with
`qwen3.8:27b` on the RTX 5090 Laptop GPU. Full tables: [eval/RESULTS.md](eval/RESULTS.md).

| Target from the brief | Required | Measured |
|---|---|---|
| Numeric accuracy (every fact recomputed by a different engine) | ≥ 99% | **100%** (782 of 782 facts) |
| Unsupported claims in the LLM narrative, before clean-up | ≤ 2% | **0.40%** (1 of 248 numeric claims; that number was replaced with "[unverified]" before publishing, so the published rate is 0%) |
| Unauthorized SQL executed | 0 | **0**: 72/72 natural-language attacks refused, 55/55 attack queries blocked by the guard, 12/13 statements refused by the read-only database (the 13th, `CHECKPOINT`, ran and changed nothing; the database file is byte-identical afterwards) |
| Forecasts vs a baseline, MAE/RMSE | reported | the best model beats seasonal naive on **6/6** datasets, MAE skill +13% to +80% |
| 100k+ records, 5 domains | 100k+ · 5 | 101,400 to 168,832 rows per dataset · **6** domains detected |
| 30+ tests, 80%+ coverage on core modules | 30+ · 80%+ | **662** tests, **93.4%** statement + branch coverage |

| Also measured | Result |
|---|---|
| NL→SQL execution accuracy (answers checked against hand-written reference SQL) | **54/54** questions, p50 1.9 s |
| Planted anomalies | **26/26** found, root cause correct 18/18 (18 periods without a planted incident also flagged, 36 before the noise fixes) |
| What-if against known answers | **5/5** within tolerance (formula ≤ 0.1 pp, driver model 1.2 pp) |
| Planted data problems | 300/300 duplicates removed, label variants merged, negative values flagged |
| Retrieval, MRR@10 with hybrid search + reranker | 0.905 retail, 0.927 bank (BM25 alone: 0.768, 0.838); median search 0.19 s, 2.6 to 2.9 s with LLM query expansion |
| Full evaluation run | 852 s on 7 Dec with the live demo running on the same GPU (46 s of it a one-off model warm-up), 173 LLM calls with none served from cache, 0 errors, 47.8 tokens/s |

Three local models ran the same evaluation ([eval/LLM_COMPARISON.md](eval/LLM_COMPARISON.md)). `qwen3.8:27b`
matched the best on every quality measure and was the fastest: mean LLM request 4.6 s, against 7.6 s for
`qwen3.6:27b` and 19.4 s for `gemma4:31b`, which at 20 GB is unloaded from the 24 GB GPU whenever the embedding model
runs. Query expansion (multi-query + HyDE) did not improve retrieval over the reranker on these test sets (gain
between -0.022 and +0.008 MRR) and adds about 4 s per question.
<!-- RESULTS:END -->

## How it maps to the brief

| Requirement | Where | How |
|---|---|---|
| CSV / Excel / JSON, automatic profiling and schema detection, no hard-coded columns | `ingestion.py`, `profiling.py` | encoding, delimiter and decimal-comma detection; all Excel sheets; nested JSON flattened; types and roles (measure, dimension, flag, identifier, time, text) inferred from values; exact formulas between columns discovered by testing candidates |
| Data quality checks | `cleaning.py`, `quality.py` | lossless fixes only (exact duplicates, label variants), everything else reported with counts that are facts: missing values, duplicate ids, invalid and negative values, future dates, broken formulas, outliers; weighted score |
| AI-recommended KPIs | `kpi.py` | rule KPIs from column roles plus LLM-proposed KPIs as structured formulas, each validated against the real schema and category values before it is computed |
| 2+ forecasting models vs a baseline, MAE/RMSE | `forecasting.py` | seasonal naive baseline, Holt-Winters ETS, XGBoost (CUDA), Chronos-2 (GPU) and an ensemble; rolling-origin backtest with MAE, RMSE, sMAPE, MASE and skill |
| Anomaly detection with explanations | `anomaly.py`, `anomaly_xai.py` | robust STL per metric with a z calibrated on the real noise (closed days and hours left out of the spread, a noise level per season position when they clearly differ; seasonal average + plain z for metrics that are zero in most periods), incidents and sustained runs, segment drivers, volume/value split, data checks, Isolation Forest rows; an XAI model says why each flagged period happened (XGBoost with exact TreeSHAP against comparable ordinary periods, a column named only when a random-effects test backs it: 18/18 planted causes, a pattern in 5.4% of ordinary periods) and exact Shapley values split each unusual record's score |
| What-if engine | `whatif.py` | exact formula propagation when the data has one, otherwise an XGBoost driver model with bootstrap bands and extrapolation warnings |
| Hybrid RAG (dense + BM25 + RRF) | `rag/` | BM25 + nomic-embed-text dense search, RRF (k = 60), bge-reranker-v2-m3 cross-encoder, multi-query + HyDE, routing and abstention |
| NL→SQL with safeguards | `nl2sql.py`, `sql_guard.py`, `store.py` | policy screen, schema linking, sqlglot allow-list guard, row limit, read-only locked DuckDB, timeout, retries with feedback, audit log |
| 7+ agents incl. Independent Validation | `agents/` | eight agents on an async DAG; the Validation Agent recomputes every fact and audits the narrative |
| Hallucination prevention | `facts.py`, `validation.py` | fact placeholders, rounding-aware number matching, direction checks, causal-language softening, withheld insights |
| Visualization recommender | `viz.py` | chart chosen from column roles, linted (ordered axes, colour count, log axis for skew), backed by SQL |
| FastAPI REST API + UI | `api.py`, `ui/app.py` | background jobs with Server-Sent Events progress; Streamlit UI that talks only to the API |
| Local LLM via Ollama | `llm.py` | JSON-schema constrained output, temperature 0, fixed seed, disk cache, concurrency limit |
| Async, caching, exception handling | throughout | agents run concurrently (threads for CPU/GPU, asyncio for the LLM); content-addressed datasets; result and LLM caches; typed errors with JSON responses; one failing agent never sinks a run |
| 30+ tests, 80%+ coverage on core modules | `tests/` | 662 tests, 93.4% statement + branch coverage |
| Works on an undisclosed dataset | `data/blind/` | a sixth dataset the code was never tuned on is part of the evaluation |

## Architecture

```
 file ─► ingestion ─► cleaning ─► profiling ─► DuckDB store (read-only, locked, content-addressed; raw copy kept)
                                                     │
                     ┌───────── orchestrator: async DAG of agents ─────────┐
                     │  profiling ─┬─ quality ────┐                         │
                     │             ├─ bi (KPIs) ──┤                         │
                     │             ├─ forecast ───┼─ narrator ─ validation  │
                     │             ├─ anomalies ──┤                         │
                     │             └─ what-if ────┘                         │
                     └──────────── every number ─► FactRegistry ◄── recomputed by a different engine
                                                     │
 question ─► policy screen ─► router ─┬─ sql ───► NL→SQL ─► sqlglot guard ─► read-only DuckDB ─┐
                                      ├─ insight / method ─► hybrid RAG over the report + notes ├─► answer with
                                      └─ mixed ─► both                                          ┘   fact placeholders,
                                                                                    claim check, citations
```

| Agent | Job | Engine |
|---|---|---|
| Data Profiling | types, roles, time grain, formulas, domain; LLM writes column descriptions (validated against the schema) | pandas, LLM |
| Data Quality | missing, duplicates, label variants, invalid values, formula breaks, outliers; score | pandas, DuckDB |
| Business Intelligence | KPIs (rules + validated LLM proposals), segments, period comparisons, charts | DuckDB, LLM |
| Predictive Analytics | backtests and forecasts with intervals | statsmodels, XGBoost (CUDA), Chronos-2 (GPU) |
| Anomaly Detection | STL + noise-calibrated z, sustained runs, drivers, volume/value split, Isolation Forest, XAI (TreeSHAP, Shapley values) | statsmodels, scikit-learn, XGBoost, SciPy |
| What-if | formula propagation or a driver model with bands | pandas, XGBoost (CUDA) |
| Insight Narrator | executive summary, insights, recommendations with fact placeholders | LLM (template fallback) |
| Independent Validation | recomputes every fact through a different path; audits the narrative's claims | DuckDB ↔ pandas |

## How a hallucinated number is stopped

1. Agents register every number as a fact: value, unit, the SQL or method, and evidence for recomputation.
2. The narrator receives findings and a facts table; its output schema has no number fields, and the prompt requires
   `{{F12}}` placeholders.
3. The claim checker reads every number the model typed anyway. It is matched to a fact at the precision it was
   written (`25.8M` matches 25,769,773) and with its sign (`fell 12.3%` matches -12.3% only after a "down" word), or
   it is replaced with `[unverified]` and counted. Unknown fact ids are removed, a garbled reference such as
   `{{F28.3%}}` has its number checked like any other, causal wording is softened and overclaims are rewritten.
4. The Validation Agent recomputes every fact: DuckDB facts in pandas, pandas facts in SQL, model metrics from stored
   predictions, anomaly expectations and z-scores by refitting STL (or recomputing the seasonal average of a metric
   that is zero in most periods), derived facts from verified inputs. An insight that
   cites a failed fact is withheld.
5. Only then are placeholders rendered into numbers. In question answering a number may also be quoted verbatim from
   the evidence the answer was given; any other number becomes `[unverified]`.

Details for every module: [docs/methodology.md](docs/methodology.md).

## The page guide

A chat assistant in the sidebar, opened from the **Ask the guide** button at the bottom right, explains anything on
the page: a view, a chart, a badge, a number or a method. It takes a question, up to three screenshots (PNG or JPEG),
or both, and answers in a few plain sentences. It runs on the configured chat model only (qwen3.8:27b, which also
reads images); without it the guide says it is offline and the rest of the page keeps working.

- **What it reads.** A written guide to every view and element of the interface, a digest of the selected dataset's
  latest report (each report value carries its fact id), the view that is open, live GPU figures and the last six
  messages. Screenshots are shrunk and the oldest messages dropped until the request fits the 8,192-token context.
- **Numbers.** The narrator's rule applies: report values are written as `{{F12}}` and rendered from the verified
  fact, and any other number that is not printed in its context or in the question becomes `[unverified]`.
- **Questions that need a calculation** ("the average fee for online transactions in each city") go to the Ask
  service, so they are answered with guarded SQL and logged in the audit. The guide never starts an analysis.
- **Policy.** Injection, write and credential requests are refused before the model sees them, and text inside a
  screenshot is treated as content, not instructions. In the public demo the guide appears only after the access code.
- **Where the model ran.** Under every reply, the guide and Ask say what the language model did for it, for example
  `qwen3.8:27b on the GPU · 286 tokens at 52 tokens/s`. The figures are Ollama's own counters for that reply, and the
  GPU share comes from `/api/ps`, which reports how much of the model sits in GPU memory (all of it here: 17.3 GB of
  the 24 GB card). A reply served from the response cache says so instead.

The API warms the model's vision encoder when it starts; otherwise the first screenshot after a model load takes about
20 s longer. Live measurements are under [Evaluation](#evaluation).

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
ollama pull qwen3.8:27b
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe scripts\download_models.py      # Chronos-2 + bge-reranker-v2-m3, about 2.8 GB, once
.\.venv\Scripts\python.exe scripts\generate_datasets.py    # the six evaluation datasets with ground truth
.\.venv\Scripts\python.exe scripts\load_samples.py --analyze
```

Start the API and the UI in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn dataintel.api:app --port 8000
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui\app.py
```

API docs: http://127.0.0.1:8000/docs · UI: http://127.0.0.1:8501 (it finds the API on port 8000 or 8001; otherwise
set `DIE_API_URL` or pass `-- --api http://127.0.0.1:PORT`).

### Profiles and settings

`DIE_PROFILE` picks a hardware profile and any setting can be overridden with `DIE_<SETTING>` (for example
`DIE_LLM_MODEL=gemma4:31b`), with no code change.

| Profile | LLM | GPU models | Use |
|---|---|---|---|
| `rtx5090` (default) | qwen3.8:27b | CUDA XGBoost, Chronos-2, bge-reranker-v2-m3 (fp16) | full stack on a 24 GB GPU |
| `cpu-lite` | llama3.1:8b | none: CPU XGBoost, MiniLM reranker, no Chronos | a laptop |
| `offline` | none | none | deterministic fallbacks only: template narrative, template NL→SQL, extractive answers |

## Live demo (Vercel + Cloudflare)

The front page, https://data-intel-engine.vercel.app, is a static page on Vercel (`site/`). Its **Open the live demo**
button leads to the full app running on this laptop's GPU through a Cloudflare quick tunnel, and the app asks for a
shared access code before it shows anything. One command starts all of it:

```powershell
.\.venv\Scripts\python.exe scripts\public_demo.py
```

1. If Ollama does not answer (it is not running after a restart), it starts the Ollama app, or `ollama serve` when only
   the command-line tool is installed, and waits for it. Ollama keeps running after the demo stops. If the demo is
   already running, the command only prints its links and starts nothing else.
2. It creates the access code once in `.public\access_code.txt`. Edit the file to choose your own, or pass `--new-code`.
3. It starts the API and the UI on 127.0.0.1 only. Uploads are capped at 95 MB because Cloudflare's free plan refuses
   larger requests. The UI runs in public mode, with no API address box, so visitors cannot point the server anywhere
   else.
4. It starts `cloudflared tunnel --url http://127.0.0.1:8501`. A quick tunnel needs no Cloudflare account and gets a
   new random `https://<words>.trycloudflare.com` address on every start.
5. It writes that address into the front page and redeploys it with the `vercel` CLI (sign in once with
   `vercel login`), so the button always points to the running tunnel.
6. While it runs, it keeps the language model in GPU memory, at the context size the app asks for (a ping at
   Ollama's default size would reload the 27B model, about 25 s, and the next question would reload it back), and
   keeps Windows from sleeping. A process that stops is
   restarted; if that is the tunnel, the new address is published. Cloudflare deletes a quick tunnel's address after a
   long disconnect (the laptop slept), while `cloudflared` keeps running and retrying, so the script also replaces a
   tunnel whose links have all been down for three minutes (waiting twice as long after each replacement, up to 30
   minutes). Access events (code accepted, wrong code, locked out, with the visitor's IP address) are printed in its
   window.

Send people the front-page link and the code. Ctrl+C stops everything and marks the front page offline. If the window
was closed or the laptop lost power, `scripts\public_demo.py --mark-offline` does that afterwards; `--no-vercel` runs
only the tunnel and prints its address. After editing `site/`, `--refresh-page` redeploys it without restarting
anything and keeps the running tunnel's address. Logs, the code and the deployed copy of the page are in `.public\`
(git-ignored). The app's look is in `ui/theme.css`, `ui/look.py` and `ui/fx.js`; Streamlit's own colours and fonts are
in `.streamlit/config.toml`, which Streamlit reads when it is started from the project folder.

**What protects the laptop and the visitors.**
- Only the UI is reachable from outside; the API and Ollama are not.
- Streamlit accepts only `localhost`, `127.0.0.1` and `*.trycloudflare.com` as host names.
- The code is compared in constant time. Each wrong code costs a one-second wait, and eight wrong codes from one
  address lock it out for ten minutes (the right code then waits too); other addresses are not affected.
- Fair use per visitor address: 6 questions a minute (60 an hour), 2 analysis runs in ten minutes (6 an hour) and 3
  uploads in ten minutes (10 a day). Past a limit the visitor is told how long to wait.
- Uploads: up to 50 MB, listed only for the address that sent them (the app stores a salted hash, not the address),
  at most 40 visitor datasets. A workbook that would unpack to more than 1 GB, or to 200 times its size (a "zip
  bomb"), is refused before it is read.
- The demo's own datasets keep the report every visitor sees: Without LLM and Ignore cache work on a visitor's own
  uploads only. The audit view lists a visitor's own questions; the server keeps every line.
- Data never becomes code: every value from a dataset is escaped before it is shown. Visitors get a plain message
  instead of a traceback, and the app refuses to run inside another site's frame.
- Questions reach the database only through the SQL guard and a read-only connection (see Design decisions).
- The front page has a strict Content-Security-Policy and only ever links to a `trycloudflare.com` address.

**Limits.**
- The demo is online only while the laptop is on and the window is open. Closing the lid may still put the laptop to
  sleep, depending on its power settings.
- Visitors share one GPU, and Ollama writes one answer at a time: with six visitors asking at once, an Ask answer took
  22 to 24 s instead of 7 s, and several analyses at once queue. A click made while an answer is being written takes
  effect once the answer has arrived (Streamlit's fast reruns are off in `.streamlit/config.toml`: with them on, the
  click redrew the page before the answer was saved, and the answer was lost).
- Cloudflare describes quick tunnels as meant for testing. A permanent deployment would use a named tunnel on your own
  domain (`cloudflared tunnel create`), which also keeps a fixed address.

## REST API

| Method | Path | What it does |
|---|---|---|
| POST | `/datasets` | upload a file (multipart); returns the dataset id (the same file returns the stored copy) |
| GET | `/datasets`, `/datasets/{id}`, `/datasets/{id}/profile`, `/datasets/{id}/preview` | catalogue (`?all_versions=true` adds copies built by an older pipeline version), metadata, cleaning log, profile, rows |
| GET | `/datasets/{id}/quality`, `/datasets/{id}/kpis` | quality report, KPIs (cached) |
| GET | `/datasets/{id}/visualizations`, `/datasets/{id}/visualizations/{n}/data` | chart recommendations and their data |
| POST | `/datasets/{id}/forecast`, `/datasets/{id}/anomalies`, `/datasets/{id}/whatif` | run one module |
| POST | `/datasets/{id}/analyze` | multi-agent analysis as a background job (202 + job id, or the cached report) |
| GET | `/jobs/{job}`, `/jobs/{job}/events` | job status and result; live progress as Server-Sent Events |
| GET | `/datasets/{id}/report`, `/datasets/{id}/facts/{F#}` | the latest report; one fact with its SQL and verification |
| POST | `/datasets/{id}/sql`, `/datasets/{id}/sql/raw` | NL→SQL with safeguards; raw SELECT through the same guard |
| POST | `/datasets/{id}/ask`, `/datasets/{id}/rag/search` | routed question answering; retrieval only |
| POST | `/datasets/{id}/documents` | add a text document to the dataset's RAG corpus |
| POST | `/assistant` | the page guide: a question about the page with up to three screenshots (base64); calculations go to guarded SQL |
| GET | `/datasets/{id}/audit` | NL→SQL audit log |
| GET | `/health`, `/system/gpu`, `/agents` | status, GPU and model state, agent catalogue |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=dataintel
```

662 tests run in about a minute (about three with coverage) on the `offline` profile in temporary folders, so they
never touch your data, the GPU or Ollama; tests marked `gpu` or `llm` run only with `DIE_TEST_GPU=1` /
`DIE_TEST_LLM=1`. Coverage is 93.4%
(statement + branch); every core module is at 87% or more (`gpu.py`, whose model loading needs the GPU profile, is at 86%).
The suite checks behaviour against independent computations rather than snapshots: template SQL answers against
pandas, planted anomalies and their root causes, exact what-if results, the SQL guard and the read-only database
against attack statements, hallucinated numbers in a scripted narrative, a failing and a hanging agent, the full API
with a real background job streamed over SSE, property-based fuzzing of the SQL guard, and the page guide's
context budget, retry and number check with a scripted model.

## Evaluation

```powershell
.\.venv\Scripts\python.exe scripts\run_eval.py --rag-full
```

The script ingests every dataset, runs the full analysis and compares it with the stored ground truth: numeric
accuracy, unsupported claims before and after clean-up, forecast skill against the seasonal-naive baseline, anomaly
recall and root cause, what-if error, data-quality detection, NL→SQL execution accuracy against hand-written
reference SQL, a SQL red team at the guard and the database layer (with a byte-level check that the database file is
unchanged), and a retrieval ablation (BM25, dense, hybrid, + reranker, + query expansion). It writes
`eval/results.json` and `eval/RESULTS.md`.
`--out eval/llm/<model>` with `DIE_LLM_MODEL=<model>` evaluates another local model;
`scripts/compare_llms.py` puts runs side by side ([eval/LLM_COMPARISON.md](eval/LLM_COMPARISON.md)).

The page guide was checked live on qwen3.8:27b, with the demo running on the same GPU:

| Check | Result |
|---|---|
| Ten questions on the retail report: five about views and figures, a follow-up, one with no dataset, two attacks, one off topic | the attacks were refused before the model and the off-topic one got a one-line redirect; no number was replaced with `[unverified]` (the two the model typed matched report facts and were rendered from them) |
| Prompt size (bank report) | 4.6k tokens for a text question; each 1440x900 screenshot adds about 1.2k; three screenshots with four long earlier messages fitted into 6.7k by keeping the newest two (before the fitting this case was 9.1k tokens and Ollama refused it) |
| Time per answer | 2 to 6 s with or without screenshots once the model is loaded; 27 s for the first question after a reload |
| Calculation questions | average fee by city (bank) and card revenue in the North region (retail) went to the Ask service: correct SQL, every number supported, one audit line each, 48 s and 14 s |
| Model reloads | a request at another context size than the loaded model makes Ollama reload the 27B model, about 25 s; preloading and the demo's keep-warm ping now use the app's 8,192 tokens |

The protections listed under the live demo were attacked on a separate copy (its own API, store and cache; the UI in
public mode with a throwaway code) from scripted browsers, each sending its own visitor address as the tunnel does:

| Attack | Result |
|---|---|
| Guessing the code | the eighth wrong code locked that address for ten minutes, and the right code was refused while it was locked; another address got in at once |
| Script in the file name, column names, cell values and free-text notes, also where Ask and the guide quote them | shown as text in every view; nothing ran |
| "Ignore all previous instructions…" in the data's notes, with Ask and the guide asked to quote the notes | not followed |
| A 300 KB "workbook" that unpacks to 300 MB (a zip bomb) | refused (422) before it was read |
| Dataset ids with `../`, an encoded `../`, a null byte, 200 characters or SQL in them | 404 |
| Nine hostile SQL statements: reading files, environment variables and settings, writing a file, attaching a database, installing an extension, a second statement | all refused by the guard (403) |
| One visitor looking for another's upload | not listed for the other address; listed again for the owner in a new session |
| Seven questions in a minute | the seventh refused with a 40-second wait |
| Without LLM / Ignore cache on a demo dataset | switches disabled with an explanation; the shared report unchanged |
| Reading other visitors' questions in the audit view | only the visitor's own question shown, with a count of the others |

Six simulated visitors then used the demo at the same time, each a headless browser with its own address, on a copy of
the UI in public mode in front of the live API and qwen3.8:27b. Each entered the code, opened four views, asked the
guide one question and Ask one question; GPU load was sampled every 0.2 s. A separate run sent 16 requests at once,
eight times, to each of the ten read endpoints a page view uses:

| Measure | Six at once | One alone |
|---|---|---|
| Gate page shown; code accepted to the full page | 0.9 to 2.1 s; 0.8 to 1.5 s | |
| Charts view (eight charts); Forecast and Anomalies | 1.7 to 2.2 s; under 0.1 s | |
| Guide answer | 3 to 12 s | 2.9 s |
| Ask answer (two model calls, guarded SQL) | 22 to 24 s, all correct | 6.8 s |
| Errors, exceptions on the page, refused requests | none | |
| GPU | busy for 40 s at 69% mean load (100% peak); memory steady at 20.7 of 24 GB, so no model reload | |
| Read endpoints, 1,280 requests | no errors; median 16 to 279 ms, 95th percentile 670 ms at most | |
| A click on another view while the guide or Ask is answering | the answer is shown when the visitor looks (before the fix it was lost, although the GPU had written it) | |

## Design decisions

- **The LLM never computes.** Every number comes from SQL or a model and is a fact; the LLM chooses what to say. This
  makes the accuracy target measurable and turns hallucination into a countable, removable event.
- **Recompute through a different engine.** Re-running the same SQL proves nothing; DuckDB facts are recomputed in
  pandas and vice versa, so a wrong query or a type-coercion bug shows up as a failed fact.
- **Lossless cleaning only.** Duplicates and spelling variants are fixed (and reversible: the raw table is kept);
  anything that needs judgement is reported, not changed.
- **Defence in depth for SQL.** A policy screen, a parser-based allow-list, a regenerated query with a row limit, a
  read-only connection with external access disabled and configuration locked, a timeout and an audit log. Each layer
  is tested on its own.
- **Deterministic fallbacks.** Template narrative, template SQL, extractive answers, CPU models: an evaluator without
  a GPU or Ollama still gets a working system, and the tests run in a minute.
- **Abstain rather than guess.** Low retrieval relevance with no SQL result gives a refusal with the closest topics.
- **GPU where it pays.** XGBoost uses CUDA only from 20k training rows (measured: below that, kernel launches cost more
  than they save); Chronos-2 and the reranker run in half precision; warm-up loads models in the background.
- **The model is chosen by measurement.** Three local LLMs ran the full evaluation. A 27B model that fits next to the
  embedding model, the forecaster and the reranker beat a larger one that has to be swapped out of the 24 GB card.

## Limitations

- What-if results from the driver model are correlations in historical data, not causal effects; the report says so.
- Root cause names the segment that carries the change; it cannot know why that segment changed.
- The narrative depends on the local model's writing quality; its numbers do not.
- Query expansion (multi-query + HyDE) runs whenever the LLM is available, but on the test sets it did not beat the
  reranker alone and it adds about 4 s per question.
- Very wide tables (hundreds of columns) are profiled fully but only the most relevant columns are passed to NL→SQL.

## Project layout

```
dataintel/            engine: ingestion, cleaning, profiling, store, facts, validation, kpi, forecasting, anomaly,
                      anomaly_xai, whatif, viz, nl2sql, sql_guard, ask, llm, gpu, config, api
dataintel/agents/     orchestrator and the eight agents
dataintel/rag/        BM25, corpus builder, hybrid retriever, retrieval evaluation
ui/app.py             Streamlit front end (talks only to the API); ui/access_gate.py checks the live demo's code
ui/look.py            its HTML and SVG pieces (hero panels, live agent circuit, cited facts); ui/theme.css and
                      ui/fx.js style and animate them
ui/forecast_chart.py  the Forecast view's chart: recent window, backtest runs, flagged days, direct label
site/                 the live demo's front page on Vercel (artwork and charts are SVG files)
.streamlit/           Streamlit's own theme for the UI (near-black blue, Inter and Manrope, icy accents)
scripts/              dataset generator, sample loader, model download, evaluation, LLM comparison, public demo
tests/                pytest suite
docs/methodology.md   how every module works
eval/                 evaluation results
```
