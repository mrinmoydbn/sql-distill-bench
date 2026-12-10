from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import monotonic

import pytest

from data.prepare_dataset import Record, make_splits, schema_context
from eval.eval_sql import (
    ErrorCategory,
    QueryError,
    evaluate_file,
    evaluate_prediction,
    execute_sql,
    extract_sql,
    has_top_level_order_by,
)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "sample #1 %.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, amount REAL);
            INSERT INTO items VALUES (1, 'beta', 3.333333), (2, 'alpha', NULL), (3, 'beta', 3);
            """
        )
    return path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Here you go.\n```sql\nSELECT 1;\n```\nThis is the answer.", "SELECT 1;"),
        ("  \r\n```SQL\r\nselect 1\r\n```\r\n", "select 1"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("```text\nExample\n```\n```SQL\nSELECT 1\n```", "SELECT 1"),
        ("Sure, the SQL is: SELECT 1; It returns a row.", "SELECT 1;"),
        ("Here is the SQL. SELECT 1", "SELECT 1"),
        ("Use `SELECT 1` to return a row.", "SELECT 1"),
        ("Here: ```sql SELECT 1```", "SELECT 1"),
        ("Here is the query.\nSELECT 1\nExplanation: This returns one row.", "SELECT 1"),
        ("SELECT 1\nThis returns one row.", "SELECT 1"),
        ("SELECT 'it''s;a;string'; trailing prose", "SELECT 'it''s;a;string';"),
        (r"SELECT 'C:\'; here's some prose", r"SELECT 'C:\';"),
        ("SELECT 'A\n```sql\nSELECT 2\n```\nB'", "SELECT 'A\n```sql\nSELECT 2\n```\nB'"),
        ("> SELECT 1", "SELECT 1"),
        ('SELECT "a;b", [c;d], `e;f` /* ; */; prose', 'SELECT "a;b", [c;d], `e;f` /* ; */;'),
        ("SELECT 'line\nExplanation: literal text' AS v", "SELECT 'line\nExplanation: literal text' AS v"),
        ("-- SELECT 9;\nSELECT 1 -- trailing comment", "SELECT 1"),
        ("SELECT\n  1\n-- keep this comment\nUNION ALL\nSELECT 2", "SELECT\n  1\n-- keep this comment\nUNION ALL\nSELECT 2"),
        ("I could not answer this question.", ""),
        ("```sql\n-- nothing\n```", ""),
    ],
)
def test_extract_sql(raw: str, expected: str) -> None:
    assert extract_sql(raw) == expected


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE items",
        "INSERT INTO items VALUES (4, 'new', 4)",
        "CREATE TEMP TABLE scratch AS SELECT * FROM items",
        "PRAGMA user_version = 17",
        "ATTACH DATABASE ':memory:' AS extra",
    ],
)
def test_database_is_read_only(database: Path, sql: str) -> None:
    before = database.read_bytes()
    with pytest.raises(QueryError) as failure:
        execute_sql(database, sql)
    assert failure.value.category == "runtime_error"
    assert database.read_bytes() == before
    assert execute_sql(database, "SELECT count(*) FROM items") == [(3,)]


def test_unordered_rows_match(database: Path) -> None:
    evaluate_prediction(database, "SELECT id FROM items", "SELECT id FROM items ORDER BY id DESC")


def test_multiset_counts_duplicate_rows(database: Path) -> None:
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(database, "SELECT name FROM items WHERE name = 'beta'", "SELECT 'beta'")
    assert failure.value.category == "wrong_result"


def test_ordered_rows_must_match_in_order(database: Path) -> None:
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(
            database, "SELECT id FROM items ORDER BY id", "SELECT id FROM items ORDER BY id DESC"
        )
    assert failure.value.category == "wrong_result"


@pytest.mark.parametrize(
    ("sql", "ordered"),
    [
        ("SELECT 1 ORDER\nBY 1", True),
        ("SELECT 1 ORDER /* ignored */ BY 1", True),
        ("SELECT 1 -- ORDER BY 1", False),
        ("SELECT 'ORDER BY'", False),
        ("SELECT * FROM (SELECT id FROM items ORDER BY id)", False),
        ("WITH c AS (SELECT id FROM items ORDER BY id) SELECT * FROM c", False),
        ("SELECT row_number() OVER (ORDER BY id) FROM items", False),
        ("SELECT 1 UNION ALL SELECT 2 ORDER BY 1", True),
        ("SELECT 1 ORDER BY (SELECT 1)", True),
    ],
)
def test_has_top_level_order_by(sql: str, ordered: bool) -> None:
    assert has_top_level_order_by(sql) == ordered


def test_column_aliases_do_not_matter(database: Path) -> None:
    evaluate_prediction(database, "SELECT count(*) AS cnt FROM items", "SELECT count(*) FROM items")


def test_numeric_rounding_and_null(database: Path) -> None:
    prediction = "SELECT 3.3333 UNION ALL SELECT NULL UNION ALL SELECT 3"
    evaluate_prediction(
        database,
        "SELECT amount FROM items",
        "SELECT NULL UNION ALL SELECT 3.3333 UNION ALL SELECT 3",
    )
    evaluate_prediction(database, "SELECT amount FROM items ORDER BY id", prediction)


def test_numeric_strings_are_distinct(database: Path) -> None:
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(database, "SELECT 3", "SELECT '3'")
    assert failure.value.category == "wrong_result"


def test_sqlite_text_with_invalid_utf8(database: Path) -> None:
    evaluate_prediction(database, "SELECT CAST(x'80' AS TEXT)", "SELECT CAST(x'80' AS TEXT)")
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(database, "SELECT CAST(x'80' AS TEXT)", "SELECT x'80'")
    assert failure.value.category == "wrong_result"


def test_recursive_query_times_out(database: Path) -> None:
    start = monotonic()
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(
            database,
            "SELECT 1",
            "WITH RECURSIVE c(x) AS (VALUES(0) UNION ALL SELECT x + 1 FROM c) SELECT sum(x) FROM c",
            timeout=0.025,
        )
    assert failure.value.category == "timeout"
    assert monotonic() - start < 2


@pytest.mark.parametrize(
    ("sql", "category"),
    [
        ("", "empty_sql"),
        ("SELECT FROM items", "syntax_error"),
        ("SELECT missing FROM items", "schema_error"),
        ("SELECT * FROM missing", "schema_error"),
        ("SELECT abs(-9223372036854775808)", "runtime_error"),
        ("SELECT 2", "wrong_result"),
    ],
)
def test_error_classification(database: Path, sql: str, category: ErrorCategory) -> None:
    with pytest.raises(QueryError) as failure:
        evaluate_prediction(database, "SELECT 1", sql)
    assert failure.value.category == category


def test_file_evaluation_joins_by_id_and_reports_metrics(database: Path) -> None:
    gold = database.with_name("gold.jsonl")
    gold.write_text(
        "".join(
            json.dumps({"id": key, "db_path": database.name, "gold_sql": "SELECT 1"}) + "\n"
            for key in ("right", "wrong", "missing")
        ),
        encoding="utf-8",
    )
    predictions = database.with_name("predictions.jsonl")
    predictions.write_text(
        '{"id":"wrong","pred_sql":"SELECT 0","latency_ms":200,"output_tokens":6}\n'
        '{"id":"right","pred_sql":"SELECT 1","latency_ms":100,"output_tokens":4}\n',
        encoding="utf-8",
    )
    report = evaluate_file(gold, predictions)
    assert report["summary"] == {
        "total_examples": 3,
        "execution_accuracy": 1 / 3,
        "valid_sql_rate": 2 / 3,
        "timeout_rate": 0,
        "error_breakdown": {
            "empty_sql": 1, "syntax_error": 0, "schema_error": 0,
            "timeout": 0, "runtime_error": 0, "wrong_result": 1,
        },
        "p50_latency_ms": 150,
        "p95_latency_ms": 195,
        "avg_output_tokens": 5,
    }
    assert report["failures"] == [
        {
            "id": "wrong", "db_id": None, "category": "wrong_result",
            "message": "Query results differ", "gold_sql": "SELECT 1", "pred_sql": "SELECT 0",
        },
        {
            "id": "missing", "db_id": None, "category": "empty_sql",
            "message": "Missing prediction", "gold_sql": "SELECT 1", "pred_sql": "",
        },
    ]
    assert evaluate_file(gold, None, verify_limit=2)["failures"] == []


def test_schema_context_preserves_ddl_and_samples(database: Path) -> None:
    assert schema_context(database).splitlines() == [
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, amount REAL)",
        '-- sample row: [1, "beta", 3.333333]',
        '-- sample row: [2, "alpha", null]',
    ]


def test_splits_reserve_whole_databases_for_both_held_out_sets() -> None:
    def records(db_id: str, size: int) -> list[Record]:
        return [
            {
                "id": f"{db_id}:{index}", "db_id": db_id, "db_path": f"{db_id}.sqlite",
                "schema_ddl": "", "question": "", "gold_sql": "SELECT 1",
            }
            for index in range(size)
        ]

    train = records("train", 1)
    dev = records("train", 5) + records("small", 100) + records("large", 400)
    first = make_splits(train, dev, seed=42, test_size=400)
    assert first == make_splits(train, dev, seed=42, test_size=400)
    assert len(first["train"]) == 1
    assert len(first["val"]) == 100
    assert len(first["test"]) == 400
    assert {row["db_id"] for row in first["train"]} == {"train"}
    assert {row["db_id"] for row in first["val"]} == {"small"}
    assert {row["db_id"] for row in first["test"]} == {"large"}
