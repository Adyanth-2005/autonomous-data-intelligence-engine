## Verdict

`qwen3.8:27b` is the default model (`dataintel/config.py`). It matches the best model on every quality row and is the fastest on every speed row: NL→SQL p50 1.5 s, mean LLM request 4.6 s, all six analyses in 268 s and the whole evaluation in 983 s (qwen3.6: 1,639 s; gemma4: about 74 minutes).

## Reading the table

- **NL→SQL accuracy is a three-way tie.** qwen3.6's one miss was "Which building type has the most records?" on energy_consumption. All four building types have exactly 26,280 rows, so each of them is a correct answer. qwen3.6 wrote the same SQL as gemma4 (`SELECT building_type, COUNT(*) AS record_count FROM energy_consumption GROUP BY building_type ORDER BY record_count DESC LIMIT 1`), but `LIMIT 1` over a tie returns an arbitrary row, and the grader expected one particular label. The grader now accepts every tied winner (`top_labels` in `scripts/run_eval.py`, tested in `tests/test_eval_grader.py`). The fix only adds accepted answers, so nothing that passed before fails now. The table shows the numbers as measured; with the corrected grader qwen3.6 also scores 54/54 and the accuracy row separates no model.
- **gemma4:31b is slow on this card, not slow at generating.** It generates as fast as qwen3.8 (56 tokens/s), but at 20 GB it leaves no room on the 24 GB GPU for the embedding model, Chronos-2 and the reranker. Ollama unloads it to embed a question and loads it again for the next request, about 11 s each time (the Ollama server log shows the evictions). That is why its mean request takes 19.4 s and a RAG question 28 s.
- **Retrieval quality does not rank the models.** Each run's LLM paraphrases its own RAG test questions, so the question sets differ: even the hybrid + reranker score, which uses no LLM, moves between runs (retail 0.915 to 0.959). Within one run the questions are the same, so the gain from query expansion (multi-query + HyDE) is a fair measure. It is between -0.022 and +0.008 MRR for all three models, about one question either way out of ~50: query expansion does not improve retrieval over the reranker on these test sets, and it adds about 4 s per question.

## Not tested

- `gemma4:26b` (a mixture-of-experts model that would fit the card) was not evaluated.
- Qwen 4 (`qwen4`, Qwen4-35B-A3B) is a 37 GB download that needs about 48 GB of GPU memory.
- The MiniMax models are over 100B parameters, and MiniMax M4 runs only in the cloud.

`eval/llm/gemma4-31b_run1` is an earlier gemma4:31b run on older code (4 December), kept for reference and not used above.
