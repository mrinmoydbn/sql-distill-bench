# sql-distill-bench

Phase 1 prepares schema-disjoint Spider 1.0 splits for Text-to-SQL and measures execution accuracy on the supplied SQLite databases.

Phase 2 runs baseline inference with a shared SQLite prompt and records predictions, latency, token usage, and estimated API costs.

## Setup

From the repository root, use Python 3.10 or later in a virtual environment. On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1` after creating it. On macOS or Linux, run `source .venv/bin/activate`.

```sh
python -m venv .venv
```

After activating the environment, install the requirements and run the tests.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

## Prepare Spider

Download **Spider Dataset** from the Getting Started section, then save the ZIP as `data/raw/spider_data.zip` and extract it. [Official Spider 1.0 download page](https://yale-lily.github.io/spider)

The same archive layout is available from this [pinned Hugging Face mirror](https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip).

```sh
python -m zipfile -e data/raw/spider_data.zip data/raw
```

Pass the extracted directory that contains `train_spider.json`, `dev.json`, and `database/<db_id>/<db_id>.sqlite` to `--spider-dir`.

```sh
python -m data.prepare_dataset --spider-dir data/raw/spider_data --out-dir data/processed --seed 42 --test-size 400
python -m eval.eval_sql --gold data/processed/test.jsonl --verify-gold --limit 20
```

Training uses executable examples from `train_spider.json`. Validation and test sample 100 and 400 examples respectively from separate groups of development databases. `--test-size` accepts 300–500, and `--seed` controls database assignment and sampling. Preparation logs dropped gold queries, asserts that the splits share zero database IDs, and writes the splits only after checking feasibility. The output records contain exact SQLite table DDL and up to two deterministic sample rows per table. Sample arrays follow the table's column order. Relative `db_path` values are resolved from the directory containing the split JSONL.

## Run Phase 2 baselines

Set the API key in the environment for the provider you use. Replace the quoted model placeholders with model IDs available on your account or server. Choose an OpenAI model that accepts Chat Completions requests with `temperature` and `max_tokens`.

```sh
# OpenAI API with OPENAI_API_KEY
python -m eval.run_baseline --backend openai_compat --model "OPENAI_MODEL_ID" --input data/processed/test.jsonl --output results/openai.jsonl --resume --eval-out results/openai.json

# Local llama.cpp or vLLM with a Qwen model that supports the thinking switch
python -m eval.run_baseline --backend openai_compat --base-url http://localhost:8080/v1 --api-key-env EMPTY --model "SERVED_MODEL_ID" --disable-thinking --input data/processed/test.jsonl --output results/local.jsonl --resume --eval-out results/local.json

# Gemini Developer API with GEMINI_API_KEY
python -m eval.run_baseline --backend gemini --model "GEMINI_MODEL_ID" --input data/processed/test.jsonl --output results/gemini.jsonl --resume --eval-out results/gemini.json
```

API runs default to four concurrent requests. Loopback OpenAI-compatible endpoints and `--api-key-env EMPTY` default to one. Set `--concurrency` to override the default. `--limit N` selects the first N input rows for both generation and scoring. `--resume` reuses all saved IDs, including rows with terminal request errors. Use a separate output file for each model or configuration. Without `--resume`, rerunning replaces the output file.

Supply `--input-cost-per-1m` and `--output-cost-per-1m` in USD to include cost estimates in the printed summary and the optional `--eval-out` report. Estimates use the reported token counts and the rates you supply, including usage from resumed rows in the selected split. Omitted rates contribute zero when one rate is supplied. The projection divides estimated cost by the number of selected prediction rows and scales to one million queries. Usage from requests that report no token counts is unavailable. Per-row latency includes retries and backoff when present.

## Evaluate predictions

Write one JSON object per line with the split's `id` and a `pred_sql` string. The numeric fields `latency_ms` and `output_tokens` are optional.

```sh
python -m eval.eval_sql --gold data/processed/test.jsonl --predictions predictions.jsonl --run-name baseline
```

The report at `results/baseline.json` contains a summary and a log of failed examples. Accuracy, valid SQL rate, and timeout rate use the full gold split as their denominator. Missing predictions count as `empty_sql`. Duplicate or unknown IDs cause an input error. Valid SQL means the prediction executed successfully, including queries that returned the wrong result. Latency percentiles use linear interpolation over supplied latencies, and missing telemetry yields `null` when no values are supplied for that metric.

The evaluator uses read-only SQLite connections and a five-second deadline per query. It ignores column aliases and counts duplicate rows. Rows are compared in sequence when the gold SQL specifies a top-level `ORDER BY`, and as multisets otherwise. Floating-point values are rounded to four decimal places. `--verify-gold` checks the first 20 examples by default and exits with an error if any comparison fails.
