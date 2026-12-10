from __future__ import annotations

import json
from pathlib import Path

import matplotlib
from PIL import Image
import pytest

from eval.compare_runs import exact_mcnemar, main, paired_comparison, parse_run, tag_complexity


@pytest.mark.parametrize(("sql", "bucket"), [
    ("SELECT count(DISTINCT id) FROM t", "simple_select"),
    ("SELECT 'SELECT LIMIT', [join], \"ORDER BY\", `union` FROM t -- GROUP BY id", "simple_select"),
    ("SELECT * FROM t left join u USING (id) ORDER BY id", "join"),
    ("SELECT id FROM t JOIN u USING (id) GROUP /* x */ BY id HAVING count(*) > 1", "group_by_having"),
    ("SELECT count(*) FROM t HAVING count(*) > 1", "group_by_having"),
    ("SELECT * FROM t WHERE id IN (SELECT id FROM u) ORDER BY id", "nested_or_set_op"),
    ("SELECT id FROM t EXCEPT SELECT id FROM u", "nested_or_set_op"),
    ("WITH chosen AS (SELECT id FROM t) SELECT * FROM chosen", "nested_or_set_op"),
    ("SELECT id FROM t ORDER\n BY id DESC", "order_limit"),
    ("SELECT id FROM t LIMIT 1", "order_limit"),
])
def test_complexity_tagging(sql: str, bucket: str) -> None:
    assert tag_complexity(sql) == bucket


def test_paired_flips_follow_ids() -> None:
    before = {"a": "correct", "b": "wrong_result", "c": "schema_error", "d": "correct"}
    after = {"d": "correct", "c": "timeout", "b": "correct", "a": "syntax_error"}
    pair = paired_comparison("before", before, "after", after)
    assert pair == {
        "from_run": "before", "to_run": "after", "fixed": 1, "regressed": 1,
        "both_failed": 1, "both_passed": 1, "mcnemar_p_value": 1.0,
        "ids": {"fixed": ["b"], "regressed": ["a"], "both_failed": ["c"]},
    }
    with pytest.raises(ValueError, match="same gold IDs"):
        paired_comparison("before", before, "after", {"a": "correct"})


@pytest.mark.parametrize(("fixed", "regressed", "p_value"), [
    (0, 0, 1.0), (2, 2, 1.0), (0, 5, 0.0625), (5, 0, 0.0625),
    (1, 5, 0.21875), (5, 1, 0.21875),
])
def test_exact_mcnemar(fixed: int, regressed: int, p_value: float) -> None:
    assert exact_mcnemar(fixed, regressed) == p_value


def test_windows_run_paths() -> None:
    run = parse_run(r"model=C:\SQL Bench\eval.json:D:\results\preds.jsonl")
    assert run.name == "model"
    assert run.evaluation == Path(r"C:\SQL Bench\eval.json")
    assert run.predictions == Path(r"D:\results\preds.jsonl")


def test_cli_writes_comparison_markdown_and_figures(tmp_path: Path) -> None:
    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    gold = tmp_path / "gold.jsonl"
    write_jsonl(gold, [
        {"id": "a", "db_id": "one", "gold_sql": "SELECT id FROM t"},
        {"id": "b", "db_id": "one", "gold_sql": "SELECT id FROM t JOIN u USING (id)"},
        {"id": "c", "db_id": "two", "gold_sql": "SELECT id FROM t LIMIT 1"},
    ])

    def run(name, failures, latencies, cost):
        evaluation = tmp_path / f"{name}.json"
        predictions = tmp_path / f"{name}.jsonl"
        evaluation.write_text(json.dumps({
            "summary": {"total_examples": 3, **cost},
            "failures": [{"id": key, "category": category} for key, category in failures.items()],
        }), encoding="utf-8")
        write_jsonl(predictions, [
            {"id": key, "pred_sql": "SELECT 1", "latency_ms": latency, "output_tokens": 2 * index}
            for index, (key, latency) in enumerate(latencies.items(), 1)
        ])
        return f"{name}={evaluation}:{predictions}"

    baseline = run("baseline", {"b": "schema_error", "c": "wrong_result"},
                   {"c": 200, "a": 100, "b": None}, {"projected_cost_per_1m_queries": 12.34})
    candidate = run("candidate", {"c": "empty_sql"}, {"b": 40, "a": 60}, {})
    third = run("third", {"a": "syntax_error"}, {"a": None, "b": None, "c": None}, {"total_cost": 0.00003})
    output = tmp_path / "reports"
    main(["--gold", str(gold), "--run", baseline, candidate, "--run", third, "--out-dir", str(output)])

    report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert report["slowest_baseline"] == "baseline"
    first, second, untimed = report["runs"]
    assert first["execution_accuracy"] == pytest.approx(1 / 3)
    assert first["valid_sql_rate"] == pytest.approx(2 / 3)
    assert first["error_breakdown"] == {"correct": 1, "wrong_result": 1, "schema_error": 1,
                                       "syntax_error": 0, "runtime_error": 0, "timeout": 0, "empty_sql": 0}
    assert first["p50_latency_ms"] == 150
    assert first["p95_latency_ms"] == 195
    assert first["avg_output_tokens"] == 4
    assert first["projected_cost_per_1m_queries"] == 12.34
    assert second["projected_cost_per_1m_queries"] is None
    assert second["speedup_vs_slowest"] == 3
    assert untimed["speedup_vs_slowest"] is None
    assert untimed["projected_cost_per_1m_queries"] == pytest.approx(10)
    assert first["by_complexity"]["group_by_having"]["execution_accuracy"] is None
    assert first["by_complexity"]["join"] == {"total": 1, "correct": 0, "execution_accuracy": 0.0}
    assert second["by_db_id"]["one"] == {"total": 2, "correct": 2, "execution_accuracy": 1.0}
    first_pair, second_pair = report["paired_comparisons"]
    assert first_pair["ids"] == {"fixed": ["b"], "regressed": [], "both_failed": ["c"]}
    assert second_pair["ids"] == {"fixed": ["c"], "regressed": ["a"], "both_failed": []}

    markdown = (output / "summary_table.md").read_text(encoding="utf-8")
    assert "| baseline | 33.33% | 66.67% | 1 | 0 | 1 | 150.00 | 195.00 | 4.00 | $12.34 | 1.00× |" in markdown
    assert "| group_by_having | 0 | N/A | N/A | N/A |" in markdown
    assert "| one | 2 | 50.00% | 100.00% | 50.00% |" in markdown
    assert "| baseline | candidate | 1 | 0 | 1 | 1 | 1 |" in markdown
    assert matplotlib.get_backend().lower() == "agg"
    figures = output / "figures"
    assert {path.name for path in figures.iterdir()} == {
        "pareto_accuracy_latency.png", "error_breakdown.png", "accuracy_by_complexity.png",
    }
    for path in figures.iterdir():
        with Image.open(path) as chart:
            assert chart.format == "PNG"
            assert chart.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            assert chart.width > 1_000 and chart.height > 1_000
            chart.verify()
