from __future__ import annotations

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_run(root: Path, name: str, failures: dict[str, str], latency: int, cost: float | None) -> None:
    results = root / "results"
    results.mkdir(exist_ok=True)
    errors = Counter(failures.values())
    correct = 3 - len(failures)
    summary = {
        "total_examples": 3, "execution_accuracy": correct / 3,
        "valid_sql_rate": (correct + errors["wrong_result"]) / 3,
        "error_breakdown": dict(errors), "p50_latency_ms": latency, "p95_latency_ms": latency,
        "avg_output_tokens": 8, "projected_cost_per_1m_queries": cost,
    }
    (results / f"{name}_eval.json").write_text(json.dumps({
        "summary": summary,
        "failures": [{"id": key, "category": category, "message": f"Details for {key}"}
                     for key, category in failures.items()],
    }), encoding="utf-8")
    write_jsonl(results / f"{name}_preds.jsonl", [
        {"id": key, "pred_sql": f"SELECT {number} FROM items", "latency_ms": latency, "output_tokens": 8}
        for number, key in enumerate(("a", "b", "c"), start=1)
    ])


@pytest.fixture
def benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SQL_DISTILL_BENCH_ROOT", str(tmp_path))
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    write_jsonl(processed / "test.jsonl", [
        {"id": key, "db_id": database, "question": f"Question {key}", "gold_sql": sql,
         "schema_ddl": "CREATE TABLE items (name TEXT);"}
        for key, database, sql in (
            ("a", "shop", "SELECT name FROM items"),
            ("b", "museum", "SELECT name FROM items ORDER BY name"),
            ("c", "shop", "SELECT name FROM items GROUP BY name"),
        )
    ])
    write_run(tmp_path, "cloud", {"a": "schema_error", "c": "wrong_result"}, 100, 20.0)
    write_run(tmp_path, "local", {"b": "syntax_error", "c": "wrong_result"}, 50, None)
    database = tmp_path / "data" / "raw" / "spider_data" / "database" / "shop" / "shop.sqlite"
    database.parent.mkdir(parents=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.executescript("CREATE TABLE items (name TEXT); INSERT INTO items VALUES ('apple');")
    return tmp_path


def test_overview_discovers_runs_and_updates_roi(benchmark: Path) -> None:
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview & Trade-Offs", "SQL Complexity & Per-DB Breakdown",
        "Side-by-Side Query Debugger", "Live Local Inference Playground",
    ]
    cards = {metric.label: metric.value for metric in app.metric}
    assert cards["Best accuracy"] == "33.33%"
    assert cards["Lowest p50 latency"] == "50.00 ms"
    assert cards["Lowest projected cost / 1M"] == "$20.00"
    assert cards["Total evaluated queries"] == "6"
    assert cards["Cloud API / month"] == "$20.00"
    assert app.dataframe[0].value["Run"].tolist() == ["cloud", "local"]
    assert app.dataframe[1].value["Database"].tolist() == ["museum", "shop"]
    assert app.dataframe[1].value["Gap (pp)"].tolist() == [100.0, 50.0]
    assert len(app.get("vega_lite_chart")) == 3

    app.slider[0].set_value(10_000_000).run()
    assert not app.exception
    cards = {metric.label: metric.value for metric in app.metric}
    assert cards["Cloud API / month"] == "$200.00"
    assert cards["Monthly savings with local"] == "$100.00"

    write_run(benchmark, "new_run", {}, 40, None)
    app.run()
    assert not app.exception
    assert app.sidebar.multiselect[0].options == ["cloud", "local", "new_run"]


def test_debugger_filters_flips_and_regressions(benchmark: Path) -> None:
    app = AppTest.from_file(APP, default_timeout=20).run()
    debugger = app.tabs[2]
    debugger.radio[0].set_value("Show only flips where Model A failed & Model B passed").run()
    assert not app.exception
    debugger = app.tabs[2]
    assert [field.value for field in debugger.text] == ["Question a"]
    assert [code.value for code in debugger.code] == [
        "CREATE TABLE items (name TEXT);", "SELECT name FROM items",
        "SELECT 1 FROM items", "SELECT 1 FROM items",
    ]
    assert debugger.error[0].value == "Details for a"
    assert any("50.00 ms" in caption.value for caption in debugger.caption)

    debugger.radio[0].set_value("Show regressions").run()
    assert not app.exception
    debugger = app.tabs[2]
    assert [field.value for field in debugger.text] == ["Question b"]
    next(widget for widget in debugger.selectbox if widget.label == "Error category").select("schema_error").run()
    assert app.tabs[2].info[0].value == "No paired queries match these filters."


def test_playground_offline_and_read_only(benchmark: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.__enter__.return_value = client
    client.with_options.return_value = client
    client.models.list.side_effect = openai.APIConnectionError(
        request=SimpleNamespace(method="GET", url="http://localhost:8080/v1/models", headers={})
    )
    constructor = MagicMock(return_value=client)
    monkeypatch.setattr(openai, "OpenAI", constructor)

    app = AppTest.from_file(APP, default_timeout=20).run()
    assert constructor.call_count == 0
    app.tabs[3].text_area[0].set_value("What items are in stock?")
    app.tabs[3].button[0].click().run()
    assert not app.exception
    assert "local inference server did not respond" in app.tabs[3].warning[0].value

    client.models.list.side_effect = None
    client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="local-model")])
    message = SimpleNamespace(content="```sql\nSELECT name FROM items\n```")
    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    app.tabs[3].button[0].click().run()
    assert not app.exception
    assert app.tabs[3].dataframe[0].value.to_dict("records") == [{"name": "apple"}]
    assert constructor.call_args.kwargs["base_url"] == "http://localhost:8080/v1"
    assert client.chat.completions.create.call_args.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }

    message.content = "UPDATE items SET name = 'pear' RETURNING name"
    app.tabs[3].button[0].click().run()
    assert not app.exception
    assert "not authorized" in app.tabs[3].error[0].value
    database = benchmark / "data/raw/spider_data/database/shop/shop.sqlite"
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT name FROM items").fetchone() == ("apple",)
