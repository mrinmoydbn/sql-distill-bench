"""Compare evaluation runs on a shared gold split and generate reports.

Install the plotting dependency with pip install -r eval/requirements-compare.txt.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

if __package__:
    from . import eval_sql
else:
    import eval_sql


BUCKETS = ("simple_select", "join", "group_by_having", "nested_or_set_op", "order_limit")
CATEGORIES = (
    "correct", "wrong_result", "schema_error", "syntax_error", "runtime_error", "timeout", "empty_sql"
)
ERROR_COLORS = ("#287D68", "#E6A447", "#B9534F", "#7756A0", "#437AAB", "#AA7862", "#777E87")


@dataclass(frozen=True)
class RunInput:
    name: str
    evaluation: Path
    predictions: Path


class Accuracy(TypedDict):
    total: int
    correct: int
    execution_accuracy: float | None


class RunReport(TypedDict):
    name: str
    total_examples: int
    execution_accuracy: float
    valid_sql_rate: float
    error_breakdown: dict[str, int]
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    avg_output_tokens: float | None
    projected_cost_per_1m_queries: float | None
    speedup_vs_slowest: float | None
    by_complexity: dict[str, Accuracy]
    by_db_id: dict[str, Accuracy]


class PairedReport(TypedDict):
    from_run: str
    to_run: str
    fixed: int
    regressed: int
    both_failed: int
    both_passed: int
    mcnemar_p_value: float
    ids: dict[str, list[str]]


class Comparison(TypedDict):
    slowest_baseline: str | None
    runs: list[RunReport]
    paired_comparisons: list[PairedReport]


def tag_complexity(sql: str) -> str:
    """Assign one bucket, prioritizing nesting, grouping, joins, then ordering."""
    tokens = [token.upper() for _, token in eval_sql.significant_tokens(sql)]
    clauses = set(zip(tokens, tokens[1:]))
    if (tokens[:1] == ["WITH"] or tokens.count("SELECT") > 1
            or {"UNION", "INTERSECT", "EXCEPT"}.intersection(tokens)):
        return "nested_or_set_op"
    if ("GROUP", "BY") in clauses or "HAVING" in tokens:
        return "group_by_having"
    if "JOIN" in tokens:
        return "join"
    if ("ORDER", "BY") in clauses or "LIMIT" in tokens:
        return "order_limit"
    return "simple_select"


def exact_mcnemar(fixed: int, regressed: int) -> float:
    """Double the smaller binomial tail under the equal-probability null."""
    if min(fixed, regressed) < 0:
        raise ValueError("McNemar counts must be non-negative")
    discordant = fixed + regressed
    tail = sum(math.comb(discordant, k) for k in range(min(fixed, regressed) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def paired_comparison(
    from_run: str, before: Mapping[str, str], to_run: str, after: Mapping[str, str]
) -> PairedReport:
    if before.keys() != after.keys():
        raise ValueError("Paired outcomes must cover the same gold IDs")
    ids: dict[str, list[str]] = {"fixed": [], "regressed": [], "both_failed": []}
    both_passed = 0
    for key, category in before.items():
        if category == "correct":
            if after[key] == "correct":
                both_passed += 1
            else:
                ids["regressed"].append(key)
        else:
            outcome = "fixed" if after[key] == "correct" else "both_failed"
            ids[outcome].append(key)
    fixed, regressed = len(ids["fixed"]), len(ids["regressed"])
    return {
        "from_run": from_run,
        "to_run": to_run,
        "fixed": fixed,
        "regressed": regressed,
        "both_failed": len(ids["both_failed"]),
        "both_passed": both_passed,
        "mcnemar_p_value": exact_mcnemar(fixed, regressed),
        "ids": ids,
    }


def score_groups(groups: Mapping[str, Sequence[str]], outcomes: Mapping[str, str]) -> dict[str, Accuracy]:
    scores: dict[str, Accuracy] = {}
    for group, ids in groups.items():
        correct = sum(outcomes[key] == "correct" for key in ids)
        scores[group] = {
            "total": len(ids),
            "correct": correct,
            "execution_accuracy": correct / len(ids) if ids else None,
        }
    return scores


def summarize_run(
    run: RunInput, by_complexity: dict[str, list[str]], by_db_id: dict[str, list[str]]
) -> tuple[RunReport, dict[str, str]]:
    outcomes = dict.fromkeys((key for ids in by_db_id.values() for key in ids), "correct")
    predictions = eval_sql.read_jsonl(run.predictions)
    unknown = predictions.keys() - outcomes.keys()
    if unknown:
        raise ValueError(f"{run.predictions}: unknown prediction ID {min(unknown)!r}")

    report = json.loads(run.evaluation.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("summary"), dict):
        raise ValueError(f"{run.evaluation}: expected an evaluation summary")
    summary = report["summary"]
    if summary.get("total_examples") != len(outcomes):
        raise ValueError(f"{run.evaluation}: total_examples does not match the gold split")
    failures = report.get("failures")
    if not isinstance(failures, list):
        raise ValueError(f"{run.evaluation}: expected a failures list")
    for failure in failures:
        if not isinstance(failure, dict):
            raise ValueError(f"{run.evaluation}: expected a failure object")
        key = eval_sql.require_string(failure, "id")
        category = eval_sql.require_string(failure, "category")
        if key not in outcomes or outcomes[key] != "correct" or category not in eval_sql.ERROR_CATEGORIES:
            raise ValueError(f"{run.evaluation}: unknown ID, duplicate ID, or invalid category for {key!r}")
        outcomes[key] = category
    for key in outcomes.keys() - predictions.keys():
        if outcomes[key] != "empty_sql":
            raise ValueError(f"{run.name}: missing prediction {key!r} has no empty_sql outcome")

    latencies = sorted(value for row in predictions.values()
                       if (value := eval_sql.optional_metric(row, "latency_ms")) is not None)
    tokens = [value for row in predictions.values()
              if (value := eval_sql.optional_metric(row, "output_tokens")) is not None]
    cost = eval_sql.optional_metric(summary, "projected_cost_per_1m_queries")
    if cost is None:
        total_cost = eval_sql.optional_metric(summary, "total_cost")
        if total_cost is not None and predictions:
            cost = total_cost / len(predictions) * 1_000_000

    counts = Counter(outcomes.values())
    total = len(outcomes)
    return {
        "name": run.name,
        "total_examples": total,
        "execution_accuracy": counts["correct"] / total,
        "valid_sql_rate": (counts["correct"] + counts["wrong_result"]) / total,
        "error_breakdown": {category: counts[category] for category in CATEGORIES},
        "p50_latency_ms": eval_sql.percentile(latencies, 0.50),
        "p95_latency_ms": eval_sql.percentile(latencies, 0.95),
        "avg_output_tokens": math.fsum(tokens) / len(tokens) if tokens else None,
        "projected_cost_per_1m_queries": cost,
        "speedup_vs_slowest": None,
        "by_complexity": score_groups(by_complexity, outcomes),
        "by_db_id": score_groups(by_db_id, outcomes),
    }, outcomes


def compare_runs(gold_path: Path, inputs: Sequence[RunInput]) -> Comparison:
    if not inputs or len({run.name for run in inputs}) != len(inputs):
        raise ValueError("Supply one or more runs with unique names")
    gold = eval_sql.read_jsonl(gold_path)
    if not gold:
        raise ValueError("The gold split is empty")
    by_complexity: dict[str, list[str]] = {bucket: [] for bucket in BUCKETS}
    by_db_id: dict[str, list[str]] = defaultdict(list)
    for key, row in gold.items():
        by_complexity[tag_complexity(eval_sql.require_string(row, "gold_sql"))].append(key)
        by_db_id[eval_sql.require_string(row, "db_id")].append(key)
    by_db_id = dict(sorted(by_db_id.items()))

    runs, outcomes = zip(*(summarize_run(run, by_complexity, by_db_id) for run in inputs))
    timed_runs = [(latency, run["name"]) for run in runs
                  if (latency := run["p50_latency_ms"]) is not None and latency > 0]
    slowest_name = None
    if timed_runs:
        slowest_latency, slowest_name = max(timed_runs, key=lambda item: item[0])
        for run in runs:
            latency = run["p50_latency_ms"]
            if latency is not None and latency > 0:
                run["speedup_vs_slowest"] = slowest_latency / latency
    pairs = [paired_comparison(a["name"], before, b["name"], after)
             for a, before, b, after in zip(runs, outcomes, runs[1:], outcomes[1:])]
    return {"slowest_baseline": slowest_name, "runs": list(runs), "paired_comparisons": pairs}


def display(value: float | None, spec: str, prefix: str = "", suffix: str = "") -> str:
    return "N/A" if value is None else f"{prefix}{value:{spec}}{suffix}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(cell.replace("|", r"\|") for cell in line) + " |" for line in lines)


def render_markdown(comparison: Comparison) -> str:
    runs = comparison["runs"]
    overall = []
    for run in runs:
        counts = run["error_breakdown"]
        overall.append([
            run["name"], display(run["execution_accuracy"], ".2%"), display(run["valid_sql_rate"], ".2%"),
            *(str(counts[key]) for key in ("schema_error", "syntax_error", "wrong_result")),
            display(run["p50_latency_ms"], ",.2f"), display(run["p95_latency_ms"], ",.2f"),
            display(run["avg_output_tokens"], ",.2f"),
            display(run["projected_cost_per_1m_queries"], ",.2f", "$"),
            display(run["speedup_vs_slowest"], ".2f", suffix="×"),
        ])
    sections = [
        "# Benchmark comparison",
        "## Overall metrics",
        markdown_table([
            "Run", "Execution accuracy", "Valid SQL rate", "Schema errors", "Syntax errors", "Wrong results",
            "p50 latency (ms)", "p95 latency (ms)", "Avg output tokens", "Cost per 1M queries (USD)", "Speedup",
        ], overall),
        f"Speedup uses the highest positive p50 latency as the reference ({comparison['slowest_baseline'] or 'N/A'}). "
        "N/A indicates unavailable data.",
    ]

    for heading, groups in (("SQL complexity", "by_complexity"), ("Database", "by_db_id")):
        rows = []
        for group, score in runs[0][groups].items():
            rates = [display(run[groups][group]["execution_accuracy"], ".2%") for run in runs]
            rows.append([group, str(score["total"]), *rates])
        sections.extend([f"## Execution accuracy by {heading}",
                         markdown_table([heading, "Examples", *(run["name"] for run in runs)], rows)])

    sections.append("## Paired comparisons")
    pairs = comparison["paired_comparisons"]
    if pairs:
        sections.append(markdown_table(
            ["From", "To", "Fixed", "Regressed", "Both failed", "Both passed", "Exact McNemar p-value"],
            [[pair["from_run"], pair["to_run"], str(pair["fixed"]), str(pair["regressed"]),
              str(pair["both_failed"]), str(pair["both_passed"]), f"{pair['mcnemar_p_value']:.6g}"] for pair in pairs],
        ))
    else:
        sections.append("Paired comparisons require at least two runs.")
    return "\n\n".join(sections) + "\n"


def write_figures(runs: Sequence[RunReport], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10").colors

    def save(fig, ax, filename: str, title: str) -> None:
        ax.set_title(title, loc="left", pad=14, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E0E5EB", linewidth=0.8)
        ax.set_axisbelow(True)
        try:
            fig.tight_layout()
            fig.savefig(figures_dir / filename, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for index, run in enumerate(runs):
        latency = run["p50_latency_ms"]
        if latency is None:
            continue
        accuracy = run["execution_accuracy"]
        ax.scatter(latency, accuracy, color=colors[index % len(colors)], s=65, zorder=3)
        cost = display(run["projected_cost_per_1m_queries"], ",.2f", "$")
        ax.annotate(f"{run['name']}\n{cost} / 1M queries", (latency, accuracy),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)
    if all(run["p50_latency_ms"] is None for run in runs):
        ax.text(0.5, 0.5, "No latency measurements", transform=ax.transAxes, ha="center")
    ax.margins(x=0.24)
    ax.set(xlabel="p50 latency (ms)", ylabel="Execution accuracy", ylim=(0, 1.15))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "pareto_accuracy_latency.png", "Execution accuracy vs. latency")

    names = [run["name"] for run in runs]
    positions = range(len(runs))
    fig, ax = plt.subplots(figsize=(max(8, len(runs) * 1.3), 4.8))
    bottom = [0] * len(runs)
    for category, color in zip(CATEGORIES, ERROR_COLORS):
        counts = [run["error_breakdown"][category] for run in runs]
        ax.bar(positions, counts, bottom=bottom, color=color, label=category.replace("_", " "), width=0.65)
        bottom = [base + count for base, count in zip(bottom, counts)]
    ax.set_xticks(positions, names)
    ax.set_ylabel("Examples")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, ax, "error_breakdown.png", "Evaluation outcomes by run")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / len(runs)
    for index, run in enumerate(runs):
        offset = (index - (len(runs) - 1) / 2) * width
        rates = [run["by_complexity"][bucket]["execution_accuracy"] for bucket in BUCKETS]
        ax.bar([position + offset for position in range(len(BUCKETS))],
               [math.nan if rate is None else rate for rate in rates], width=width,
               color=colors[index % len(colors)], label=run["name"])
    labels = [f"{bucket.replace('_', ' ')}\n(n={runs[0]['by_complexity'][bucket]['total']})" for bucket in BUCKETS]
    ax.set_xticks(range(len(BUCKETS)), labels)
    ax.set(ylabel="Execution accuracy", ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, ax, "accuracy_by_complexity.png", "Execution accuracy by SQL complexity")


def parse_run(value: str) -> RunInput:
    name, equals, paths = value.partition("=")
    # Skip the colon in the first path's drive prefix on Windows.
    separator = paths.find(":", 2 if re.match(r"^[A-Za-z]:", paths) else 0)
    if not equals or not name.strip() or separator <= 0 or separator == len(paths) - 1:
        raise argparse.ArgumentTypeError("expected name=eval_json_path:preds_jsonl_path")
    return RunInput(name.strip(), Path(paths[:separator]), Path(paths[separator + 1:]))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="Gold split JSONL")
    parser.add_argument("--run", type=parse_run, action="extend", nargs="+", required=True,
                        metavar="NAME=EVAL_JSON:PREDS_JSONL")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    try:
        comparison = compare_runs(args.gold, args.run)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "summary_table.md").write_text(render_markdown(comparison), encoding="utf-8")
        (args.out_dir / "comparison.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_figures(comparison["runs"], args.out_dir / "figures")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
