"""Build conversational SFT splits with `python -m train.prepare_sft_data`."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
from typing import TypedDict

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.eval_sql import read_jsonl, require_string
from eval.prompts import build_messages


DEFAULT_MAX_CHARS = 8_192
TOKEN_ESTIMATE = re.compile(r"\w+|[^\w\s]")


class SFTRecord(TypedDict):
    id: str
    db_id: str
    messages: list[dict[str, str]]


def build_sft_record(record: dict[str, object]) -> SFTRecord:
    return {
        "id": require_string(record, "id"),
        "db_id": require_string(record, "db_id"),
        "messages": [
            *build_messages(record),
            {"role": "assistant", "content": require_string(record, "gold_sql")},
        ],
    }


def print_length_stats(
    filename: str,
    records: list[SFTRecord],
    max_chars: int,
    count_tokens: Callable[[str], int] | None,
) -> None:
    char_lengths = []
    token_lengths = []
    over_limit = []
    for record in records:
        contents = [message["content"] for message in record["messages"]]
        chars = sum(map(len, contents))
        char_lengths.append(chars)
        if count_tokens is None:
            token_lengths.append(sum(len(TOKEN_ESTIMATE.findall(content)) for content in contents))
        else:
            token_lengths.append(sum(map(count_tokens, contents)))
        if chars > max_chars:
            over_limit.append((chars, record["id"]))

    print(f"{filename} ({len(records):,} rows)")
    token_label = "estimated tokens" if count_tokens is None else "tokens"
    for label, lengths in (("characters", char_lengths), (token_label, token_lengths)):
        print(f"  {label}: min={min(lengths):,} median={median(lengths):,.1f} "
              f"mean={mean(lengths):,.1f} max={max(lengths):,}")
    if over_limit:
        longest, record_id = max(over_limit)
        print(f"WARNING: {filename} has {len(over_limit):,} examples above --max-chars "
              f"({max_chars:,}); longest is {record_id} ({longest:,} characters).", file=sys.stderr)


def prepare_sft_data(
    data_dir: Path,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    count_tokens: Callable[[str], int] | None = None,
) -> None:
    """Write both SFT files after checking all three database splits."""
    if max_chars < 1:
        raise ValueError("--max-chars must be positive")

    splits = {
        f"sft_{name}.jsonl": [
            build_sft_record(record) for record in read_jsonl(data_dir / f"{name}.jsonl").values()
        ]
        for name in ("train", "val")
    }
    for filename, records in splits.items():
        if not records:
            raise ValueError(f"{filename} would be empty")

    db_ids = {filename: {record["db_id"] for record in records} for filename, records in splits.items()}
    db_ids["test.jsonl"] = {
        require_string(record, "db_id") for record in read_jsonl(data_dir / "test.jsonl").values()
    }
    for (left, left_ids), (right, right_ids) in combinations(db_ids.items(), 2):
        overlap = left_ids & right_ids
        if overlap:
            raise AssertionError(f"db_id overlap between {left} and {right}: {', '.join(sorted(overlap))}")

    print("Zero db_id overlap across train, validation, and test.")
    print("Lengths cover all message contents before chat templating.")
    if count_tokens is None:
        print("Token estimates count words and punctuation. Use --tokenizer-json for model token counts.")
    for filename, records in splits.items():
        with (data_dir / filename).open("w", encoding="utf-8", newline="\n") as destination:
            for record in records:
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
        print_length_stats(filename, records, max_chars, count_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                        help="Warn above this many message-content characters (default: %(default)s).")
    parser.add_argument("--tokenizer-json", type=Path,
                        help="Use a local Hugging Face tokenizer.json for token counts (requires tokenizers).")
    args = parser.parse_args()
    if args.max_chars < 1:
        parser.error("--max-chars must be positive")
    count_tokens = None
    if args.tokenizer_json is not None:
        try:
            from tokenizers import Tokenizer
        except ImportError:
            parser.error("--tokenizer-json requires the tokenizers package. Install it with pip install tokenizers.")
        tokenizer = Tokenizer.from_file(str(args.tokenizer_json))

        def model_token_count(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

        count_tokens = model_token_count

    prepare_sft_data(args.data_dir, max_chars=args.max_chars, count_tokens=count_tokens)


if __name__ == "__main__":
    main()
