"""Explore SQL benchmark runs and try a local model.

Run from the repository with `streamlit run app/streamlit_app.py`.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import monotonic
from typing import cast

import altair as alt
from openai import APIConnectionError, APIError, DefaultHttpxClient, OpenAI
from openai.types.chat import ChatCompletionMessageParam
import pandas as pd
import streamlit as st


# Streamlit starts the file as a script with app/ on the import path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.compare_runs import BUCKETS, CATEGORIES, ERROR_COLORS, tag_complexity
from eval.eval_sql import authorize_read, classify_sqlite_error, connect_readonly, extract_sql, read_jsonl
from eval.prompts import build_messages


API_URL = "http://localhost:8080/v1"
SQL_TIMEOUT = 5
SHOW_ALL = "Show all"
SHOW_FIXED = "Show only flips where Model A failed & Model B passed"
SHOW_REGRESSIONS = "Show regressions"
ACCURACY = "Execution accuracy"
P50 = "p50 latency (ms)"
COST = "Projected cost / 1M (USD)"
MISSING_SQL = "-- No SQL returned"
COLORS = alt.Scale(domain=list(CATEGORIES), range=list(ERROR_COLORS))


@dataclass
class Run:
    name: str
    summary: dict
    failures: dict
    predictions: dict
    split: str = ""
    ids: frozenset[str] = frozenset()

    def category(self, example_id: str) -> str:
        if example_id in self.failures:
            return self.failures[example_id]["category"]
        return "correct" if example_id in self.predictions else "empty_sql"


def stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False)
def load_run(evaluation: Path, predictions: Path, versions: tuple) -> tuple[dict, dict, dict]:
    report = json.loads(evaluation.read_text(encoding="utf-8"))
    return report["summary"], {failure["id"]: failure for failure in report["failures"]}, read_jsonl(predictions)


@st.cache_data(show_spinner=False)
def load_gold(path: Path, version: tuple) -> dict:
    examples = read_jsonl(path)
    for row in examples.values():
        row["complexity"] = tag_complexity(row["gold_sql"])
    return examples


@st.cache_data(show_spinner=False)
def discover_runs(directory: Path, version: tuple | None) -> list[tuple[Path, Path]]:
    pairs = []
    for evaluation in sorted(directory.glob("*_eval.json")):
        predictions = evaluation.with_name(evaluation.name.removesuffix("_eval.json") + "_preds.jsonl")
        if predictions.is_file():
            pairs.append((evaluation, predictions))
    return pairs


@st.cache_data(show_spinner=False)
def discover_databases(directory: Path, version: tuple | None) -> dict[str, Path]:
    return {path.parent.name: path for path in sorted(directory.glob("*/*.sqlite"))
            if path.stem == path.parent.name and path.is_file()}


@st.cache_data(show_spinner=False)
def database_schema(path: Path, version: tuple) -> str:
    with closing(connect_readonly(path)) as connection:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name NOT GLOB 'sqlite_*' "
            "AND sql IS NOT NULL ORDER BY name"
        )
        return "\n\n".join(sql for sql, in rows)


def match_gold(run: Run, splits: dict[str, dict]) -> None:
    observed = run.predictions.keys() | run.failures.keys()
    total = run.summary["total_examples"]
    if not observed or len(observed) > total:
        return
    for split, examples in splits.items():
        if not observed <= examples.keys() or total > len(examples):
            continue
        # The baseline runner scores the first N gold rows when --limit is set.
        ids = observed if len(observed) == total else set(islice(examples, total))
        if observed <= ids:
            run.split, run.ids = split, frozenset(ids)
            return


def load_benchmark(root: Path) -> tuple[list[Run], dict[str, dict]]:
    splits = {}
    for split in ("test", "val", "train"):
        path = root / "data" / "processed" / f"{split}.jsonl"
        if path.is_file():
            try:
                splits[split] = load_gold(path, stamp(path))
            except (OSError, KeyError, TypeError, ValueError) as error:
                st.warning(f"Could not read {path.name}. {error}")

    runs = []
    directory = root / "results"
    version = stamp(directory) if directory.is_dir() else None
    for evaluation, predictions in discover_runs(directory, version):
        try:
            summary, failures, rows = load_run(evaluation, predictions, (stamp(evaluation), stamp(predictions)))
            run = Run(evaluation.name.removesuffix("_eval.json"), summary, failures, rows)
            match_gold(run, splits)
        except (OSError, KeyError, TypeError, ValueError) as error:
            st.warning(f"Could not read {evaluation.name}. {error}")
        else:
            runs.append(run)
    return runs, splits


def metrics_frame(runs: list[Run]) -> pd.DataFrame:
    p50s = [run.summary.get("p50_latency_ms") for run in runs]
    slowest = max((latency for latency in p50s if latency is not None), default=None)
    rows = []
    for run, p50 in zip(runs, p50s):
        summary = run.summary
        total = summary["total_examples"]
        errors = summary.get("error_breakdown", {})
        cost = summary.get("projected_cost_per_1m_queries")
        if cost is None and (total_cost := summary.get("total_cost")) is not None and run.predictions:
            cost = total_cost / len(run.predictions) * 1_000_000
        rows.append({
            "Run": run.name,
            ACCURACY: summary.get("execution_accuracy"),
            "Valid SQL rate": summary.get("valid_sql_rate"),
            "Evaluated queries": total,
            P50: p50,
            "p95 latency (ms)": summary.get("p95_latency_ms"),
            "Avg output tokens": summary.get("avg_output_tokens"),
            COST: cost,
            "Speedup": slowest / p50 if slowest and p50 and p50 > 0 else None,
            "correct": total - sum(errors.values()),
            **{category: errors.get(category, 0) for category in CATEGORIES[1:]},
        })
    return pd.DataFrame(rows)


def roi_calculator(metrics: pd.DataFrame) -> None:
    st.subheader("Monthly serving costs")
    volume_col, local_col = st.columns(2)
    with volume_col:
        volume = st.slider("Monthly query volume", 100_000, 50_000_000, 1_000_000, 100_000, format="%d")
    with local_col:
        local_cost = st.number_input("Local serving cost per month (USD)", min_value=0.0, value=100.0,
                                     step=10.0, help="Enter your estimated monthly hardware and operating costs.")
    priced = metrics.loc[metrics[COST].notna()].set_index("Run")[COST]
    if priced.empty:
        st.info("Select a run with a reported API cost to compare monthly spending.")
        return
    reference = st.selectbox("Cloud API price reference", priced.index, index=int(priced.argmin()))
    cloud_cost = volume / 1_000_000 * priced[reference]
    cloud, local, difference = st.columns(3)
    cloud.metric("Cloud API / month", f"${cloud_cost:,.2f}")
    local.metric("Local serving / month", f"${local_cost:,.2f}")
    difference.metric("Monthly savings with local", f"${cloud_cost - local_cost:,.2f}")


def overview(runs: list[Run]) -> None:
    if not runs:
        st.info("Select at least one run to see benchmark metrics.")
        return
    metrics = metrics_frame(runs)
    cards = st.columns(4)
    for card, label, key, maximum, format_spec in (
        (cards[0], "Best accuracy", ACCURACY, True, ".2%"),
        (cards[1], "Lowest p50 latency", P50, False, ",.2f"),
        (cards[2], "Lowest projected cost / 1M", COST, False, ",.2f"),
    ):
        available = metrics[key].dropna()
        if available.empty:
            card.metric(label, "N/A")
        else:
            index = available.idxmax() if maximum else available.idxmin()
            amount = format(available[index], format_spec)
            amount = f"${amount}" if key == COST else f"{amount} ms" if key == P50 else amount
            card.metric(label, amount)
            card.caption(metrics.loc[index, "Run"])
    cards[3].metric("Total evaluated queries", f"{metrics['Evaluated queries'].sum():,}",
                    help="Sum of query evaluations across the selected runs.")

    left, right = st.columns(2)
    with left:
        st.subheader("Accuracy vs. latency")
        timed = metrics.dropna(subset=[P50, ACCURACY])
        if timed.empty:
            st.info("No latency measurements available.")
        else:
            chart = alt.Chart(timed).mark_circle(size=110).encode(
                x=alt.X(P50, type="quantitative", scale=alt.Scale(zero=False)),
                y=alt.Y(ACCURACY, type="quantitative", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color="Run:N",
                tooltip=["Run:N", alt.Tooltip(ACCURACY, type="quantitative", format=".2%"),
                         alt.Tooltip(P50, type="quantitative", format=",.2f"),
                         alt.Tooltip(COST, type="quantitative", format="$,.2f")],
            ).interactive()
            st.altair_chart(chart, width="stretch")
    with right:
        st.subheader("Execution outcomes")
        outcomes = metrics.melt(id_vars="Run", value_vars=CATEGORIES, var_name="Outcome", value_name="Queries")
        outcomes["Stack order"] = outcomes["Outcome"].map({category: i for i, category in enumerate(CATEGORIES)})
        selected_outcome = alt.selection_point(fields=["Outcome"], bind="legend")
        chart = alt.Chart(outcomes).mark_bar().encode(
            x="Queries:Q", y="Run:N", color=alt.Color("Outcome:N", scale=COLORS),
            opacity=alt.condition(selected_outcome, alt.value(1), alt.value(0.25)),
            order="Stack order:Q", tooltip=["Run:N", "Outcome:N", "Queries:Q"],
        ).add_params(selected_outcome)
        st.altair_chart(chart, width="stretch")

    st.subheader("Run metrics")
    st.dataframe(metrics, hide_index=True, column_config={
        ACCURACY: st.column_config.NumberColumn(format="percent"),
        "Valid SQL rate": st.column_config.NumberColumn(format="percent"),
        COST: st.column_config.NumberColumn(format="dollar"),
    })
    roi_calculator(metrics)


def accuracy_breakdown(runs: list[Run], examples: dict) -> None:
    if not runs or not examples:
        st.info("Select a run matched to a processed Spider split to see accuracy breakdowns.")
        return
    # Use the same evaluated examples for all displayed models, including limited runs.
    shared = set.intersection(*(set(run.ids) for run in runs))
    if not shared:
        st.info("These runs have no shared evaluated queries.")
        return
    by_complexity, by_db = defaultdict(list), defaultdict(list)
    for key in shared:
        by_complexity[examples[key]["complexity"]].append(key)
        by_db[examples[key]["db_id"]].append(key)

    def rates(ids: list[str]) -> dict:
        return {run.name: sum(run.category(key) == "correct" for key in ids) / len(ids) if ids else None
                for run in runs}

    st.subheader("Accuracy by SQL complexity")
    complexity_rows = []
    for bucket in BUCKETS:
        ids = by_complexity[bucket]
        complexity_rows.extend({"Complexity": bucket, "Run": run, "Queries": len(ids), ACCURACY: accuracy}
                               for run, accuracy in rates(ids).items())
    chart = alt.Chart(pd.DataFrame(complexity_rows)).mark_bar().encode(
        x=alt.X("Complexity:N", sort=list(BUCKETS), axis=alt.Axis(labelAngle=-20)),
        xOffset="Run:N", color="Run:N",
        y=alt.Y(ACCURACY, type="quantitative", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["Complexity:N", "Run:N", "Queries:Q", alt.Tooltip(ACCURACY, type="quantitative", format=".2%")],
    )
    st.altair_chart(chart, width="stretch")

    st.subheader("Accuracy gap by database")
    database_rows = []
    for db_id, ids in by_db.items():
        by_run = rates(ids)
        gap = (max(by_run.values()) - min(by_run.values())) * 100
        database_rows.append({"Database": db_id, "Queries": len(ids), "Gap (pp)": gap, **by_run})
    st.dataframe(pd.DataFrame(database_rows).sort_values(["Gap (pp)", "Database"], ascending=[False, True]),
                 hide_index=True, column_config={
                     run.name: st.column_config.NumberColumn(format="percent") for run in runs
                 })


def show_prediction(run: Run, key: str, label: str) -> None:
    prediction = run.predictions.get(key, {})
    failure = run.failures.get(key, {})
    st.subheader(f"{label} · {run.name}")
    st.code(prediction.get("pred_sql") or failure.get("pred_sql") or MISSING_SQL, language="sql")
    latency = prediction.get("latency_ms")
    latency_label = "N/A" if latency is None else f"{latency:,.2f} ms"
    st.caption(f"{run.category(key)} · Latency {latency_label}")
    for message in dict.fromkeys(filter(None, (prediction.get("error"), failure.get("message")))):
        st.error(message)


def query_debugger(runs: list[Run], examples: dict) -> None:
    if len(runs) < 2 or not examples:
        st.info("Select at least two runs from the same Spider split to compare queries.")
        return
    models = {run.name: run for run in runs}
    left, right = st.columns(2)
    model_a = left.selectbox("Model A", list(models))
    model_b = right.selectbox("Model B", [name for name in models if name != model_a])
    before, after = models[model_a], models[model_b]
    shared = before.ids & after.ids

    db_col, sql_col, outcome_col = st.columns(3)
    database = db_col.selectbox("Database", ["All", *sorted({examples[key]["db_id"] for key in shared})])
    complexity = sql_col.selectbox("SQL complexity", ["All", *BUCKETS])
    outcome = outcome_col.selectbox("Error category", ["All", *CATEGORIES],
                                    help="Matches the category in either selected model.")
    mode = st.radio("Paired diff mode", [SHOW_ALL, SHOW_FIXED, SHOW_REGRESSIONS], horizontal=True)
    matching = []
    for key, row in examples.items():
        if key not in shared or (database != "All" and row["db_id"] != database):
            continue
        if complexity != "All" and row["complexity"] != complexity:
            continue
        a, b = before.category(key), after.category(key)
        if outcome != "All" and outcome not in (a, b):
            continue
        if mode == SHOW_FIXED and (a == "correct" or b != "correct"):
            continue
        if mode == SHOW_REGRESSIONS and (a != "correct" or b == "correct"):
            continue
        matching.append(key)
    if not matching:
        st.info("No paired queries match these filters.")
        return
    st.caption(f"{len(matching):,} matching queries")
    key = st.selectbox("Query", matching,
                       format_func=lambda example_id: f"{example_id} · {examples[example_id]['question']}")
    row = examples[key]
    st.subheader("Question")
    st.text(row["question"])
    with st.expander(f"Schema · {row['db_id']}"):
        schema = row["schema_ddl"]
        st.code(schema[:8_000], language="sql")
        if len(schema) > 8_000:
            st.caption("Showing the first 8,000 characters of the schema.")
    st.subheader("Gold SQL")
    st.code(row["gold_sql"], language="sql")
    left, right = st.columns(2)
    with left:
        show_prediction(before, key, "Model A")
    with right:
        show_prediction(after, key, "Model B")


def generate_sql(schema: str, question: str) -> str:
    messages = cast(list[ChatCompletionMessageParam], build_messages({"schema_ddl": schema, "question": question}))
    with DefaultHttpxClient(trust_env=False, follow_redirects=False) as http_client:
        with OpenAI(base_url=API_URL, api_key="EMPTY", max_retries=0, http_client=http_client) as client:
            models = client.with_options(timeout=3.0).models.list().data
            if not models:
                raise ValueError("The local server has no model loaded.")
            result = client.with_options(timeout=45.0).chat.completions.create(
                model=models[0].id, messages=messages, temperature=0.0, max_tokens=256,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
    return extract_sql(result.choices[0].message.content or "") if result.choices else ""


def query_dataframe(path: Path, sql: str) -> pd.DataFrame:
    deadline = monotonic() + SQL_TIMEOUT
    with closing(connect_readonly(path)) as connection:
        connection.set_authorizer(authorize_read)
        connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1_000)
        try:
            cursor = connection.execute(sql)
            if cursor.description is None:
                raise sqlite3.OperationalError("Expected a row-producing query.")
            names = [column[0] for column in cursor.description]
            rows = cursor.fetchall()
        except sqlite3.OperationalError as error:
            if classify_sqlite_error(error) == "timeout":
                raise TimeoutError(f"SQLite exceeded {SQL_TIMEOUT} seconds.") from error
            raise
    if monotonic() >= deadline:
        raise TimeoutError(f"SQLite exceeded {SQL_TIMEOUT} seconds.")
    # Arrow requires unique column names, including when SQL selects the same column twice.
    used: set[str] = set()
    for index, name in enumerate(names):
        unique, suffix = name, 2
        while unique in used:
            unique = f"{name} ({suffix})"
            suffix += 1
        names[index] = unique
        used.add(unique)
    return pd.DataFrame.from_records(rows, columns=names)


def playground(root: Path) -> None:
    st.subheader("Live local inference")
    st.caption(f"OpenAI-compatible endpoint {API_URL} · Read-only SQLite · {SQL_TIMEOUT}s query timeout")
    directory = root / "data" / "raw" / "spider_data" / "database"
    version = stamp(directory) if directory.is_dir() else None
    databases = discover_databases(directory, version)
    if not databases:
        st.info("No local Spider SQLite databases found. Extract the Spider dataset under data/raw/spider_data.")
        return
    with st.form("playground"):
        database = st.selectbox("Spider database", list(databases))
        question = st.text_area("Natural-language question", placeholder="Which items have the lowest price?")
        submitted = st.form_submit_button("Generate and run SQL")
    if not submitted:
        return
    if not question.strip():
        st.warning("Enter a question to generate SQL.")
        return
    path = databases[database]
    try:
        with st.spinner("Generating SQL locally…"):
            sql = generate_sql(database_schema(path, stamp(path)), question.strip())
    except APIConnectionError:
        st.warning("The local inference server did not respond. Start it on localhost:8080 and try again.")
        return
    except (APIError, OSError, sqlite3.Error, ValueError) as error:
        st.error(f"Could not generate SQL. {error}")
        return
    st.code(sql or MISSING_SQL, language="sql")
    if not sql:
        st.warning("The local model returned no SQL statement.")
        return
    try:
        frame = query_dataframe(path, sql)
    except (sqlite3.Error, TimeoutError) as error:
        st.error(f"SQLite could not execute the generated query. {error}")
    else:
        st.dataframe(frame, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="SQL Distill Bench", layout="wide")
    st.title("SQL Distill Bench")
    root = Path(os.environ.get("SQL_DISTILL_BENCH_ROOT", str(REPO_ROOT))).resolve()
    runs, splits = load_benchmark(root)
    cohorts = sorted({run.split for run in runs}, key=lambda split: (split != "test", not split, split))
    split = ""
    selected = []
    if cohorts:
        split = st.sidebar.selectbox("Evaluation split", cohorts, format_func=lambda name: name or "Unmatched runs")
        names = [run.name for run in runs if run.split == split]
        chosen = st.sidebar.multiselect("Runs", names, default=names, key=f"runs_{split}")
        selected = [run for run in runs if run.name in chosen]
    else:
        st.info("No benchmark runs found. Add matching *_eval.json and *_preds.jsonl files under results/.")

    tabs = st.tabs(["Overview & Trade-Offs", "SQL Complexity & Per-DB Breakdown",
                    "Side-by-Side Query Debugger", "Live Local Inference Playground"])
    with tabs[0]:
        overview(selected)
    with tabs[1]:
        accuracy_breakdown(selected, splits.get(split, {}))
    with tabs[2]:
        query_debugger(selected, splits.get(split, {}))
    with tabs[3]:
        playground(root)


if __name__ == "__main__":
    main()
