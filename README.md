# sql-distill-bench

Phase 1 prepares schema-disjoint Spider 1.0 splits for Text-to-SQL and measures execution accuracy on the supplied SQLite databases.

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

## Evaluate predictions

Write one JSON object per line with the split's `id` and a `pred_sql` string. The numeric fields `latency_ms` and `output_tokens` are optional.

```sh
python -m eval.eval_sql --gold data/processed/test.jsonl --predictions predictions.jsonl --run-name baseline
```

The report at `results/baseline.json` contains a summary and a log of failed examples. Accuracy, valid SQL rate, and timeout rate use the full gold split as their denominator. Missing predictions count as `empty_sql`. Duplicate or unknown IDs cause an input error. Valid SQL means the prediction executed successfully, including queries that returned the wrong result. Latency percentiles use linear interpolation over supplied latencies, and missing telemetry yields `null` when no values are supplied for that metric.

The evaluator uses read-only SQLite connections and a five-second deadline per query. It ignores column aliases and counts duplicate rows. Rows are compared in sequence when the gold SQL specifies a top-level `ORDER BY`, and as multisets otherwise. Floating-point values are rounded to four decimal places. `--verify-gold` checks the first 20 examples by default and exits with an error if any comparison fails.
