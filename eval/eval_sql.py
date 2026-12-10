"""Evaluate SQLite execution accuracy for ID-keyed Text-to-SQL predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
from time import monotonic
from typing import Literal, TypeAlias, TypedDict

SQLiteValue: TypeAlias = int | float | str | bytes | None
Row: TypeAlias = tuple[SQLiteValue, ...]
ErrorCategory: TypeAlias = Literal[
    "empty_sql", "syntax_error", "schema_error", "timeout", "runtime_error", "wrong_result"
]
ERROR_CATEGORIES: tuple[ErrorCategory, ...] = (
    "empty_sql", "syntax_error", "schema_error", "timeout", "runtime_error", "wrong_result"
)
DEFAULT_TIMEOUT = 5.0
CODE_FENCE = re.compile(
    r"^[ \t]*(?P<marker>\x60{3,})[ \t]*(?P<tag>[\w+-]*)[ \t]*\r?\n"
    r"(?P<body>.*?)^[ \t]*(?P=marker)\x60*[ \t]*\r?$",
    re.I | re.M | re.S,
)
INLINE_CODE = re.compile(
    r"(?<!\x60)(?P<marker>\x60+)(?!\x60)(?:(?:sql|sqlite)[ \t]+)?"
    r"(?P<body>[^\r\n]*?)(?P=marker)(?!\x60)",
    re.I,
)
SQL_START = re.compile(
    r"(?:^[ \t]*(?:>[ \t]*)?|:[ \t]*|[.!?][ \t]+)(?P<query>[ \t]*"
    r"(?:SELECT|WITH|VALUES|EXPLAIN|INSERT|UPDATE|DELETE|REPLACE|DROP|CREATE|ALTER|"
    r"PRAGMA|ATTACH|DETACH|VACUUM|BEGIN|COMMIT|ROLLBACK)\b)",
    re.I | re.M,
)
# SQLite escapes a quote by doubling it. Backslashes are ordinary characters.
# Keep quoted values and identifiers whole so their punctuation never acts as SQL.
SQL_TOKEN = re.compile(
    r"""(?P<trivia>\s+|--[^\n]*|/\*.*?(?:\*/|\Z))"""
    r"""|'(?:[^']|'')*(?:'|\Z)|"(?:[^"]|"")*(?:"|\Z)"""
    r"""|\x60(?:[^\x60]|\x60\x60)*(?:\x60|\Z)|\[[^\]]*(?:\]|\Z)|[\w$]+|.""",
    re.S,
)
EXPLANATION = re.compile(
    r"(?:explanation|rationale|note|result)\s*:|"
    r"(?:this|the|that)\s+(?:sql\s+)?(?:query|statement|command)\b|"
    r"(?:this|it)\s+(?:returns|selects|retrieves|counts|lists|finds|shows)\b|"
    r"\*{2}(?:explanation|rationale|note|result)\b|#{1,6}\s",
    re.I,
)
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}


class Summary(TypedDict):
    total_examples: int
    execution_accuracy: float
    valid_sql_rate: float
    timeout_rate: float
    error_breakdown: dict[ErrorCategory, int]
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    avg_output_tokens: float | None


class Failure(TypedDict):
    id: str
    db_id: object
    category: ErrorCategory
    message: str
    gold_sql: str
    pred_sql: str


class Report(TypedDict):
    summary: Summary
    failures: list[Failure]


class QueryError(Exception):
    def __init__(self, category: ErrorCategory, message: str) -> None:
        super().__init__(message)
        self.category = category


def significant_tokens(sql: str) -> Iterator[tuple[int, str]]:
    """Yield offsets and text, excluding whitespace and SQL comments."""
    for token in SQL_TOKEN.finditer(sql):
        if token["trivia"] is None:
            yield token.start(), token[0]


def extract_sql(raw: str) -> str:
    """Extract the first statement from a fence or a plain-text answer."""
    sql = raw.strip()
    first_token = next(significant_tokens(sql), None)
    if first_token is None:
        return ""
    sql = sql[first_token[0]:]
    start = SQL_START.match(sql)
    if start is not None:
        sql = sql[start.start("query"):].lstrip()
    else:
        fences = list(CODE_FENCE.finditer(raw))
        fence = next((item for item in fences if item["tag"].lower() in {"sql", "sqlite"}), None)
        if fence is None:
            fence = next((item for item in fences if not item["tag"]), None)
        start = SQL_START.search(sql)
        if fence is not None:
            sql = fence["body"].strip()
        elif start is not None:
            sql = sql[start.start("query"):].lstrip()
        else:
            sql = next(
                (span["body"].strip() for span in INLINE_CODE.finditer(raw)
                 if SQL_START.match(span["body"].strip())),
                "",
            )

    end = 0
    depth = 0
    for offset, value in significant_tokens(sql):
        if value == ";":
            return sql[:offset + 1].strip() if end else ""
        if end and depth == 0 and "\n" in sql[end:offset] and EXPLANATION.match(sql, offset):
            break
        depth += (value == "(") - (value == ")")
        end = offset + len(value)
    return sql[:end].strip()


def has_top_level_order_by(sql: str) -> bool:
    depth = 0
    previous = ""
    for _, value in significant_tokens(sql):
        if depth == 0:
            keyword = value.upper()
            if previous == "ORDER" and keyword == "BY":
                return True
            previous = keyword
        depth += (value == "(") - (value == ")")
    return False


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open an existing file, encoding URI-significant filename characters."""
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=0)
    # Some Spider TEXT values contain invalid UTF-8. Preserve their byte
    # distinctions while keeping SQLite TEXT and BLOB values separate.
    connection.text_factory = lambda data: data.decode("utf-8", errors="surrogateescape")
    return connection


def authorize_read(
    action: int, arg1: str | None, arg2: str | None, database: str | None, source: str | None
) -> int:
    # mode=ro protects the main file. The authorizer also blocks ATTACH, TEMP
    # writes, PRAGMAs and other statements that can have side effects.
    if action in READ_ACTIONS or (action == sqlite3.SQLITE_FUNCTION and arg2 != "load_extension"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def classify_sqlite_error(error: sqlite3.Error) -> ErrorCategory:
    message = str(error).lower()
    if message == "interrupted":
        return "timeout"
    if message.startswith(("no such table:", "no such column:", "ambiguous column name:")):
        return "schema_error"
    if (
        "syntax error" in message
        or "unrecognized token" in message
        or "clause should come after" in message
        or message in {"incomplete input", "query contains a null character"}
        or "one statement at a time" in message
    ):
        return "syntax_error"
    return "runtime_error"


def execute_sql(db_path: Path, sql: str, *, timeout: float = DEFAULT_TIMEOUT) -> list[Row]:
    if not sql.strip():
        raise QueryError("empty_sql", "No SQL statement")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    deadline = monotonic() + timeout

    def expired() -> int:
        return int(monotonic() >= deadline)

    try:
        with closing(connect_readonly(db_path)) as connection:
            connection.set_authorizer(authorize_read)
            connection.set_progress_handler(expired, 1000)
            cursor = connection.execute(sql)
            if cursor.description is None:
                raise QueryError("empty_sql", "No row-producing SQL statement")
            rows: list[Row] = cursor.fetchall()
            if expired():
                raise QueryError("timeout", f"SQLite exceeded {timeout:g} seconds")
            return rows
    except sqlite3.Error as error:
        raise QueryError(classify_sqlite_error(error), str(error)) from error
    except (UnicodeError, ValueError, OverflowError) as error:
        raise QueryError("runtime_error", str(error)) from error


def results_match(gold: Sequence[Row], predicted: Sequence[Row], *, ordered: bool) -> bool:
    def normalize(rows: Sequence[Row]) -> Iterator[Row]:
        for row in rows:
            yield tuple(round(value, 4) if isinstance(value, float) else value for value in row)

    if len(gold) != len(predicted):
        return False
    if ordered:
        return all(a == b for a, b in zip(normalize(gold), normalize(predicted), strict=True))
    return Counter(normalize(gold)) == Counter(normalize(predicted))


def evaluate_prediction(
    db_path: Path, gold_sql: str, pred_sql: str, *, timeout: float = DEFAULT_TIMEOUT
) -> None:
    """Return on a match, or raise QueryError for a failed prediction."""
    try:
        gold = execute_sql(db_path, gold_sql)
    except QueryError as error:
        raise ValueError(f"Gold SQL failed on {db_path}: {error.category}: {error}") from error
    predicted = execute_sql(db_path, extract_sql(pred_sql), timeout=timeout)
    if not results_match(gold, predicted, ordered=has_top_level_order_by(gold_sql)):
        raise QueryError("wrong_result", "Query results differ")


def read_jsonl(path: Path) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected an object")
                record_id = require_string(record, "id")
                if record_id in records:
                    raise ValueError(f"Duplicate ID {record_id!r}")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            records[record_id] = record
    return records


def require_string(record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Expected a string field {key!r}")
    return value


def optional_metric(record: dict[str, object], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected a number for {key!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Expected a finite non-negative number for {key!r}")
    return float(value)


def percentile(sorted_values: Sequence[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * fraction
    lower, upper = sorted_values[math.floor(index)], sorted_values[math.ceil(index)]
    return lower + (upper - lower) * (index % 1)


def evaluate_file(gold_path: Path, predictions_path: Path | None, *, verify_limit: int = 20) -> Report:
    gold = read_jsonl(gold_path)
    if not gold:
        raise ValueError("The gold split is empty")
    if predictions_path is None:
        if verify_limit < 1:
            raise ValueError("Gold verification requires at least one example")
        gold = dict(list(gold.items())[:verify_limit])
        predictions = {key: {"pred_sql": row.get("gold_sql")} for key, row in gold.items()}
    else:
        predictions = read_jsonl(predictions_path)
        unknown = predictions.keys() - gold.keys()
        if unknown:
            raise ValueError(f"Prediction ID {min(unknown)!r} is missing from the gold split")

    failures: list[Failure] = []
    counts: Counter[ErrorCategory] = Counter()
    latencies: list[float] = []
    output_tokens: list[float] = []
    for key, row in gold.items():
        prediction = predictions.get(key, {"pred_sql": ""})
        try:
            gold_sql = require_string(row, "gold_sql")
            pred_sql = require_string(prediction, "pred_sql")
            db_path = gold_path.parent / require_string(row, "db_path")
            latency = optional_metric(prediction, "latency_ms")
            token_count = optional_metric(prediction, "output_tokens")
            if latency is not None:
                latencies.append(latency)
            if token_count is not None:
                output_tokens.append(token_count)
            evaluate_prediction(db_path, gold_sql, pred_sql)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        except QueryError as error:
            counts[error.category] += 1
            failures.append({
                "id": key,
                "db_id": row.get("db_id"),
                "category": error.category,
                "message": "Missing prediction" if key not in predictions else str(error),
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
            })

    total = len(gold)
    correct = total - len(failures)
    latencies.sort()
    return {
        "summary": {
            "total_examples": total,
            "execution_accuracy": correct / total,
            "valid_sql_rate": (correct + counts["wrong_result"]) / total,
            "timeout_rate": counts["timeout"] / total,
            "error_breakdown": {category: counts[category] for category in ERROR_CATEGORIES},
            "p50_latency_ms": percentile(latencies, 0.50),
            "p95_latency_ms": percentile(latencies, 0.95),
            "avg_output_tokens": math.fsum(output_tokens) / len(output_tokens) if output_tokens else None,
        },
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="Gold split JSONL")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path, help="Predictions JSONL")
    mode.add_argument("--verify-gold", action="store_true", help="Compare the gold SQL against itself")
    parser.add_argument("--limit", type=int, default=20, help="Maximum examples for --verify-gold")
    parser.add_argument("--run-name", default="eval")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("--run-name must be a filename stem")
    try:
        report = evaluate_file(args.gold, args.predictions, verify_limit=args.limit)
        if args.verify_gold:
            if report["failures"]:
                raise ValueError(f"Gold verification fell below 100%: {report['failures']}")
        else:
            args.results_dir.mkdir(parents=True, exist_ok=True)
            output = args.results_dir / f"{args.run_name}.json"
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
