"""Exercise the baseline CLI with mocked SDK clients and a real SQLite evaluator."""

from collections.abc import Iterator
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from eval import run_baseline
from eval.eval_sql import evaluate_file, read_jsonl
from eval.prompts import build_messages, format_training_example


@pytest.fixture
def split(tmp_path: Path) -> Path:
    db = tmp_path / "fixture.sqlite"
    ddl = "CREATE TABLE items (value INTEGER);"
    with closing(sqlite3.connect(db)) as connection:
        connection.executescript(f"{ddl} INSERT INTO items VALUES (7), (11);")
    rows = [
        {
            "id": record_id,
            "db_id": "fixture",
            "db_path": db.name,
            "schema_ddl": ddl,
            "question": "What is the sum of the values?",
            "gold_sql": "SELECT SUM(value) FROM items;",
        }
        for record_id in ("first", "second")
    ]
    path = tmp_path / "split.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def openai_mock(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Mock, Mock]]:
    client = MagicMock()
    request = client.chat.completions.create
    request.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="```sql\nSELECT SUM(value) FROM items;\n```"))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )
    factory = Mock(return_value=client)
    monkeypatch.setattr(run_baseline, "OpenAI", factory)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    yield factory, request


def local_args(split: Path, output: Path) -> list[str]:
    return [
        "--backend", "openai_compat", "--model", "qwen", "--input", str(split),
        "--output", str(output), "--base-url", "http://localhost:8080/v1", "--api-key-env", "EMPTY",
    ]


def test_training_reuses_inference_turns(split: Path) -> None:
    record = read_jsonl(split)["first"]
    inference = build_messages(record)
    training = format_training_example(record)["messages"]
    assert [message["role"] for message in inference] == ["system", "user"]
    assert json.dumps(training[:2]).encode("utf-8") == json.dumps(inference).encode("utf-8")
    assert str(record["schema_ddl"]) in inference[1]["content"]
    assert str(record["question"]) in inference[1]["content"]
    assert training[2] == {"role": "assistant", "content": f"```sql\n{record['gold_sql']}\n```"}


def test_resume_skips_existing_ids_and_repairs_incomplete_row(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock]
) -> None:
    factory, request = openai_mock
    output = tmp_path / "predictions.jsonl"
    existing_row = '{"id":"first","pred_sql":"SELECT SUM(value) FROM items;"}\n'
    output.write_text(existing_row + '{"id":"sec', encoding="utf-8")

    args = local_args(split, output)
    run_baseline.main([*args, "--resume"])
    assert output.read_text(encoding="utf-8").splitlines()[0] == existing_row.rstrip()
    assert list(read_jsonl(output)) == ["first", "second"]
    request.assert_called_once()

    run_baseline.main([*args, "--resume"])
    factory.assert_called_once()
    request.assert_called_once()
    assert list(read_jsonl(output)) == ["first", "second"]


def test_resume_retries_failed_rows_and_flushes_before_advancing_progress(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "predictions.jsonl"
    success = {"id": "second", "pred_sql": "SELECT SUM(value) FROM items;", "error": None}
    failed = {"id": "first", "pred_sql": "", "error": "TimeoutError"}
    output.write_text(json.dumps(failed) + "\n" + json.dumps(success) + "\n", encoding="utf-8")
    progress = MagicMock()
    bar = Mock(return_value=progress)
    monkeypatch.setattr(run_baseline, "tqdm", bar)

    def check_flushed_prediction() -> None:
        rows = read_jsonl(output)
        assert rows["second"] == success
        assert rows["first"]["error"] is None

    update = progress.__enter__.return_value.update
    update.side_effect = check_flushed_prediction
    args = [*local_args(split, output), "--resume"]
    run_baseline.main(args)

    bar.assert_called_once_with(total=2, initial=1, desc="Predictions", unit="row")
    update.assert_called_once_with()
    openai_mock[1].assert_called_once()

    run_baseline.main(args)
    assert bar.call_args.kwargs["initial"] == 2
    openai_mock[1].assert_called_once()


def test_request_options_and_dotenv_startup(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory, request = openai_mock
    output = tmp_path / "predictions.jsonl"
    clock = 0.0

    def advance_clock(seconds: float) -> None:
        nonlocal clock
        clock += seconds

    load_env = Mock()
    pause = Mock(side_effect=advance_clock)
    monkeypatch.setattr(run_baseline, "load_dotenv", load_env)
    monkeypatch.setattr(run_baseline, "perf_counter", lambda: clock)
    monkeypatch.setattr(run_baseline, "sleep", pause)
    run_baseline.main([
        *local_args(split, output), "--timeout", "12.5", "--max-tokens", "1024", "--request-delay", "0.5",
    ])

    load_env.assert_called_once_with()
    assert factory.call_args.kwargs["timeout"] == 12.5
    assert [attempt.kwargs["max_tokens"] for attempt in request.call_args_list] == [1024, 1024]
    pause.assert_called_once_with(0.5)


def test_disable_thinking_forwards_only_the_chat_template_option(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock]
) -> None:
    factory, request = openai_mock
    output = tmp_path / "predictions.jsonl"
    run_baseline.main([*local_args(split, output), "--disable-thinking", "--limit", "1"])
    factory.assert_called_once_with(
        api_key="EMPTY", base_url="http://localhost:8080/v1", max_retries=0, timeout=60.0
    )
    request.assert_called_once_with(
        model="qwen", messages=build_messages(read_jsonl(split)["first"]),
        temperature=0.0, max_tokens=256, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


@pytest.mark.parametrize("limit", [None, 1])
def test_predictions_score_and_project_cost(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock], limit: int | None
) -> None:
    output = tmp_path / "predictions.jsonl"
    report_path = tmp_path / "reports" / "baseline.json"
    args = [
        *local_args(split, output), "--concurrency", "2", "--input-cost-per-1m", "2",
        "--output-cost-per-1m", "10", "--eval-out", str(report_path),
    ]
    if limit is not None:
        args.extend(("--limit", str(limit)))
    run_baseline.main(args)

    predictions = read_jsonl(output)
    count = limit or 2
    assert len(predictions) == count
    for record in predictions.values():
        assert record["model"] == "qwen"
        assert record["raw_output"] == "```sql\nSELECT SUM(value) FROM items;\n```"
        assert record["pred_sql"] == "SELECT SUM(value) FROM items;"
        assert isinstance(record["latency_ms"], float) and record["latency_ms"] >= 0
        assert record["input_tokens"] == 100
        assert record["output_tokens"] == 20
        assert record["error"] is None
    if limit is None:
        assert evaluate_file(split, output)["failures"] == []

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["failures"] == []
    assert report["summary"]["total_examples"] == count
    assert report["summary"]["execution_accuracy"] == 1.0
    assert report["summary"]["total_cost"] == pytest.approx(count * 0.0004)
    assert report["summary"]["projected_cost_per_1m_queries"] == pytest.approx(400.0)
    assert openai_mock[1].call_args.kwargs["extra_body"] is None


@pytest.mark.parametrize("model", ["gemini-test", "gemini-3.8-flash", "models/gemini-4-pro"])
def test_gemini_maps_prompt_options_and_billable_usage(
    split: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    output = tmp_path / "predictions.jsonl"
    client = MagicMock()
    request = client.models.generate_content
    request.return_value = run_baseline.types.GenerateContentResponse(
        candidates=[run_baseline.types.Candidate(content=run_baseline.types.Content(
            role="model", parts=[run_baseline.types.Part(text="SELECT SUM(value) FROM items;")]
        ))],
        usage_metadata=run_baseline.types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5
        ),
    )
    factory = Mock(return_value=client)
    monkeypatch.setattr(run_baseline.genai, "Client", factory)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    args = [
        "--backend", "gemini", "--model", model, "--input", str(split),
        "--output", str(output), "--limit", "1",
    ]
    supports_temperature = model == "gemini-test"
    if not supports_temperature:
        args.extend(("--thinking-level", "LOW", "--timeout", "12.5", "--max-tokens", "1024"))
    run_baseline.main(args)
    kwargs = request.call_args.kwargs
    system, user = build_messages(read_jsonl(split)["first"])
    assert factory.call_args.kwargs["api_key"] == "test-key"
    http_options = factory.call_args.kwargs["http_options"]
    assert http_options.retry_options.attempts == 1
    assert http_options.timeout == (60_000 if supports_temperature else 12_500)
    assert kwargs["model"] == model
    assert kwargs["contents"] == user["content"]
    assert kwargs["config"].system_instruction == system["content"]
    config = kwargs["config"].model_dump(exclude_unset=True)
    if supports_temperature:
        assert config["max_output_tokens"] == 256
        assert config["temperature"] == 0.0
        assert "thinking_config" not in config
    else:
        assert config["max_output_tokens"] == 1024
        assert "temperature" not in config
        assert config["thinking_config"] == {"thinking_level": "LOW"}
    record = read_jsonl(output)["first"]
    assert record["input_tokens"] == 100
    assert record["output_tokens"] == 25


def test_request_failure_records_error_after_three_retries(
    split: Path, tmp_path: Path, openai_mock: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "predictions.jsonl"
    _, request = openai_mock
    request.side_effect = TimeoutError("private request details")
    backoff = Mock()
    monkeypatch.setattr(run_baseline, "sleep", backoff)
    run_baseline.main([*local_args(split, output), "--limit", "1"])
    assert request.call_count == 4
    assert backoff.call_args_list == [call(1), call(2), call(4)]
    prediction = read_jsonl(output)["first"]
    assert prediction["error"] == "TimeoutError"
    assert prediction["pred_sql"] == ""
    assert prediction["input_tokens"] is None
