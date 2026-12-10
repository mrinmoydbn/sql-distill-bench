"""Generate Text-to-SQL baseline predictions and optionally score them."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from ipaddress import ip_address
from itertools import islice
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter, sleep
from typing import Literal, TypedDict, cast
from urllib.parse import urlsplit

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from tqdm import tqdm

from eval.eval_sql import Report, evaluate_file, extract_sql, optional_metric, read_jsonl, require_string
from eval.prompts import build_messages

RETRIES = 3


@dataclass(frozen=True)
class Options:
    backend: Literal["openai_compat", "gemini"]
    model: str
    input: Path
    output: Path
    base_url: str | None
    api_key_env: str
    disable_thinking: bool
    limit: int | None
    concurrency: int
    resume: bool
    input_cost_per_1m: float | None
    output_cost_per_1m: float | None
    eval_out: Path | None
    timeout: float = 60.0
    request_delay: float = 0.0
    max_tokens: int = 256
    thinking_level: str | None = None


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None
    output_tokens: int | None


class Prediction(TypedDict):
    id: str
    model: str
    raw_output: str
    pred_sql: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    error: str | None


def api_key(env: str) -> str:
    value = os.getenv(env)
    if not value:
        raise ValueError(f"Set the {env} environment variable before running this backend")
    return value


@contextmanager
def backend_request(options: Options) -> Iterator[Callable[[list[dict[str, str]]], Completion]]:
    """Share one SDK client per run and leave retries to the runner."""
    if options.backend == "openai_compat":
        key = "EMPTY" if options.api_key_env == "EMPTY" else api_key(options.api_key_env)
        client = OpenAI(api_key=key, base_url=options.base_url, max_retries=0, timeout=options.timeout)
        thinking = (
            {"chat_template_kwargs": {"enable_thinking": False}} if options.disable_thinking else None
        )

        def openai_request(messages: list[dict[str, str]]) -> Completion:
            response = client.chat.completions.create(
                model=options.model,
                messages=cast(list[ChatCompletionMessageParam], messages),
                temperature=0.0,
                max_tokens=options.max_tokens,
                extra_body=thinking,
            )
            text = response.choices[0].message.content if response.choices else None
            usage = response.usage
            return Completion(
                text or "",
                usage.prompt_tokens if usage is not None else None,
                usage.completion_tokens if usage is not None else None,
            )

        with client:
            yield openai_request
    else:
        gemini = genai.Client(
            api_key=api_key("GEMINI_API_KEY"),
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=int(options.timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )

        def gemini_request(messages: list[dict[str, str]]) -> Completion:
            system, user = messages
            config = types.GenerateContentConfig(
                system_instruction=system["content"], max_output_tokens=options.max_tokens
            )
            if not options.model.removeprefix("models/").startswith(("gemini-3.8-", "gemini-4-")):
                config.temperature = 0.0
            if options.thinking_level is not None:
                config.thinking_config = types.ThinkingConfig(thinking_level=options.thinking_level)
            response = gemini.models.generate_content(
                model=options.model,
                contents=user["content"],
                config=config,
            )
            usage = response.usage_metadata
            if usage is None:
                return Completion(response.text or "", None, None)
            output_tokens = usage.candidates_token_count
            if usage.thoughts_token_count is not None:
                output_tokens = (output_tokens or 0) + usage.thoughts_token_count
            return Completion(response.text or "", usage.prompt_token_count, output_tokens)

        with gemini:
            yield gemini_request


def pace_requests(
    request: Callable[[list[dict[str, str]]], Completion], delay: float
) -> Callable[[list[dict[str, str]]], Completion]:
    """Space request starts across workers, including retry attempts."""
    if not delay:
        return request

    lock = Lock()
    next_start = perf_counter()

    def paced_request(messages: list[dict[str, str]]) -> Completion:
        nonlocal next_start
        with lock:
            wait = next_start - perf_counter()
            if wait > 0:
                sleep(wait)
            next_start = perf_counter() + delay
        return request(messages)

    return paced_request


def predict(
    record_id: str,
    messages: list[dict[str, str]],
    model: str,
    request: Callable[[list[dict[str, str]]], Completion],
) -> Prediction:
    start = perf_counter()
    completion = Completion("", None, None)
    error_text = None
    for attempt in range(RETRIES + 1):
        try:
            completion = request(messages)
        except Exception as error:
            if attempt < RETRIES:
                sleep(2**attempt)
                continue
            # SDK error bodies can contain credentials or request data.
            status = getattr(error, "status_code", getattr(error, "code", None))
            error_text = type(error).__name__
            if isinstance(status, int):
                error_text += f" (HTTP {status})"
        break

    return {
        "id": record_id,
        "model": model,
        "raw_output": completion.text,
        "pred_sql": extract_sql(completion.text),
        "latency_ms": (perf_counter() - start) * 1000,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "error": error_text,
    }


def repair_output_tail(path: Path) -> None:
    """Recover an interrupted final write or delimit a complete final line."""
    with path.open("r+b") as output:
        contents = output.read()
        if not contents or contents.endswith(b"\n"):
            return
        prefix, separator, tail = contents.rpartition(b"\n")
        try:
            json.loads(tail.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            output.truncate(len(prefix) + len(separator))
        else:
            output.write(b"\n")


def remove_failed_predictions(
    path: Path, existing: dict[str, dict[str, object]], retry_ids: set[str]
) -> None:
    # Remove stale failures atomically so appended retries keep IDs unique.
    with TemporaryDirectory(dir=path.parent) as directory:
        replacement = Path(directory) / path.name
        with replacement.open("w", encoding="utf-8") as output:
            for key, row in existing.items():
                if key not in retry_ids:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        replacement.replace(path)


def summarize(
    predictions: Sequence[dict[str, object]], options: Options
) -> dict[str, int | float | None]:
    input_tokens = math.fsum(optional_metric(row, "input_tokens") or 0 for row in predictions)
    output_tokens = math.fsum(optional_metric(row, "output_tokens") or 0 for row in predictions)
    priced = options.input_cost_per_1m is not None or options.output_cost_per_1m is not None
    scaled_cost = (
        input_tokens * (options.input_cost_per_1m or 0)
        + output_tokens * (options.output_cost_per_1m or 0)
    )
    return {
        "prediction_count": len(predictions),
        "request_error_count": sum(row.get("error") is not None for row in predictions),
        "total_input_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "total_cost": scaled_cost / 1_000_000 if priced else None,
        "projected_cost_per_1m_queries": scaled_cost / len(predictions) if priced and predictions else None,
    }


def evaluate_selection(
    options: Options,
    gold: dict[str, dict[str, object]],
    selected_ids: list[str],
    predictions: list[dict[str, object]],
) -> Report:
    if len(selected_ids) == len(gold):
        return evaluate_file(options.input, options.output)

    # The evaluator scores every gold row, so give it a matching limited split.
    with TemporaryDirectory() as directory:
        gold_path = Path(directory) / "gold.jsonl"
        predictions_path = Path(directory) / "predictions.jsonl"
        with gold_path.open("w", encoding="utf-8") as gold_file:
            for record_id in selected_ids:
                row = gold[record_id]
                db_path = options.input.parent / require_string(row, "db_path")
                gold_file.write(json.dumps({**row, "db_path": str(db_path.resolve())}) + "\n")
        with predictions_path.open("w", encoding="utf-8") as prediction_file:
            for prediction in predictions:
                prediction_file.write(json.dumps(prediction) + "\n")
        return evaluate_file(gold_path, predictions_path)


def run(options: Options) -> None:
    paths = [options.input, options.output]
    if options.eval_out is not None:
        paths.append(options.eval_out)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("--input, --output, and --eval-out must be different paths")

    gold = read_jsonl(options.input)
    if not gold:
        raise ValueError("The input split is empty")
    selected_ids = list(islice(gold, options.limit))
    existing: dict[str, dict[str, object]] = {}
    if options.resume and options.output.exists():
        repair_output_tail(options.output)
        existing = read_jsonl(options.output)
        unknown = existing.keys() - gold.keys()
        if unknown:
            raise ValueError(f"Existing prediction ID {min(unknown)!r} is missing from the input split")

    retry_ids = {key for key in selected_ids if key in existing and existing[key].get("error") is not None}
    pending = [
        (key, build_messages(gold[key])) for key in selected_ids if key not in existing or key in retry_ids
    ]
    with tqdm(
        total=len(selected_ids), initial=len(selected_ids) - len(pending), desc="Predictions", unit="row"
    ) as progress:
        if pending:
            with backend_request(options) as request:
                request = pace_requests(request, options.request_delay)
                options.output.parent.mkdir(parents=True, exist_ok=True)
                if retry_ids:
                    remove_failed_predictions(options.output, existing, retry_ids)
                mode = "a" if options.resume else "w"
                with options.output.open(mode, encoding="utf-8") as output:
                    executor = ThreadPoolExecutor(max_workers=options.concurrency)
                    try:
                        futures = [
                            executor.submit(predict, key, messages, options.model, request)
                            for key, messages in pending
                        ]
                        for future in as_completed(futures):
                            output.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
                            output.flush()
                            progress.update()
                    finally:
                        executor.shutdown(cancel_futures=True)

    saved = read_jsonl(options.output)
    predictions = [saved[key] for key in selected_ids]
    telemetry = summarize(predictions, options)
    if options.eval_out is not None:
        report = evaluate_selection(options, gold, selected_ids, predictions)
        summary = {**report["summary"], **telemetry}
        options.eval_out.parent.mkdir(parents=True, exist_ok=True)
        options.eval_out.write_text(
            json.dumps({**report, "summary": summary}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    else:
        summary = telemetry
    print(json.dumps(summary, indent=2, allow_nan=False))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def request_timeout(value: str) -> float:
    parsed = float(value)
    if parsed < 0.001 or not math.isfinite(parsed * 1000):
        raise argparse.ArgumentTypeError("Expected a finite timeout of at least 0.001 seconds")
    return parsed


def request_delay(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("Expected a finite non-negative delay")
    return parsed


def token_price(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("Expected a finite non-negative rate")
    return parsed


def is_local(base_url: str | None, key_env: str) -> bool:
    if key_env == "EMPTY":
        return True
    host = urlsplit(base_url or "").hostname
    if host == "localhost":
        return True
    if host is None:
        return False
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("openai_compat", "gemini"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="Override the OpenAI-compatible API URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Key variable name or EMPTY")
    parser.add_argument("--disable-thinking", action="store_true", help="Send the Qwen chat template option")
    parser.add_argument("--thinking-level", help="Gemini thinking level (e.g. MINIMAL, LOW, MEDIUM, HIGH)")
    parser.add_argument("--input", type=Path, required=True, help="Gold split JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Predictions JSONL")
    parser.add_argument("--limit", type=positive_int, help="Use the first N input rows")
    parser.add_argument("--concurrency", type=positive_int, help="Default is 4 for APIs or 1 for local servers")
    parser.add_argument("--resume", action="store_true", help="Skip saved successes and retry saved errors")
    parser.add_argument("--timeout", type=request_timeout, default=60.0, help="Request timeout in seconds (default: 60)")
    parser.add_argument(
        "--request-delay", type=request_delay, default=0.0,
        help="Minimum seconds between request starts (default: 0)",
    )
    parser.add_argument("--max-tokens", type=positive_int, default=256, help="Maximum output tokens (default: 256)")
    parser.add_argument("--input-cost-per-1m", type=token_price, help="USD per million input tokens")
    parser.add_argument("--output-cost-per-1m", type=token_price, help="USD per million output tokens")
    parser.add_argument("--eval-out", type=Path, help="Write a combined evaluation and cost report")
    args = parser.parse_args(argv)

    if args.backend == "gemini" and (
        args.base_url is not None or args.disable_thinking or args.api_key_env != "OPENAI_API_KEY"
    ):
        parser.error("--base-url, --disable-thinking, and --api-key-env are for openai_compat")
    if args.backend != "gemini" and args.thinking_level is not None:
        parser.error("--thinking-level is for gemini")
    try:
        local = args.backend == "openai_compat" and is_local(
            args.base_url or os.getenv("OPENAI_BASE_URL"), args.api_key_env
        )
        args.concurrency = args.concurrency or (1 if local else 4)
        run(Options(**vars(args)))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
