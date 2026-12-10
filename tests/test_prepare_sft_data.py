"""Exercise the Phase 3 split conversion with small Spider-style inputs."""

from itertools import combinations
import json
from pathlib import Path

import pytest

from eval.eval_sql import read_jsonl
from eval.prompts import build_messages
from train.prepare_sft_data import prepare_sft_data


def write_split(data_dir: Path, split: str, db_id: str) -> dict[str, str]:
    record = {
        "id": f"{split}:1",
        "db_id": db_id,
        "schema_ddl": 'CREATE TABLE "cafés" (city TEXT);\n-- sample row: ["Kolkata"]',
        "question": "Which cities have cafés?",
        "gold_sql": 'SELECT city\nFROM "cafés";',
    }
    (data_dir / f"{split}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    return record


def test_prompt_parity_and_conversational_schema(tmp_path: Path) -> None:
    train = write_split(tmp_path, "train", "train_db")
    val = write_split(tmp_path, "val", "val_db")
    write_split(tmp_path, "test", "test_db")

    prepare_sft_data(tmp_path)

    for split, source in (("train", train), ("val", val)):
        output, = read_jsonl(tmp_path / f"sft_{split}.jsonl").values()
        assert set(output) == {"id", "db_id", "messages"}
        assert output["id"] == source["id"]
        assert output["db_id"] == source["db_id"]
        messages = output["messages"]
        assert isinstance(messages, list)
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        for message in messages:
            assert set(message) == {"role", "content"}
            assert isinstance(message["content"], str)
        assert [message["content"].encode("utf-8") for message in messages[:2]] == [
            message["content"].encode("utf-8") for message in build_messages(source)
        ]
        assert messages[-1]["content"] == source["gold_sql"]


def test_written_splits_are_database_disjoint(tmp_path: Path) -> None:
    for split in ("train", "val", "test"):
        write_split(tmp_path, split, f"{split}_db")

    prepare_sft_data(tmp_path)

    db_ids = [
        {row["db_id"] for row in read_jsonl(tmp_path / filename).values()}
        for filename in ("sft_train.jsonl", "sft_val.jsonl", "test.jsonl")
    ]
    assert all(left.isdisjoint(right) for left, right in combinations(db_ids, 2))


@pytest.mark.parametrize(("left", "right"), [("train", "val"), ("train", "test"), ("val", "test")])
def test_rejects_db_leakage_before_writing(tmp_path: Path, left: str, right: str) -> None:
    for split in ("train", "val", "test"):
        write_split(tmp_path, split, "shared_db" if split in (left, right) else "other_db")

    with pytest.raises(AssertionError, match=rf"{left}\.jsonl and (?:sft_)?{right}\.jsonl: shared_db"):
        prepare_sft_data(tmp_path)

    assert not list(tmp_path.glob("sft_*.jsonl"))


def test_reports_lengths_and_warns_without_dropping_rows(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    for split in ("train", "val", "test"):
        write_split(tmp_path, split, f"{split}_db")

    prepare_sft_data(tmp_path, max_chars=1)

    captured = capsys.readouterr()
    assert "characters: min=" in captured.out
    assert "estimated tokens: min=" in captured.out
    assert "WARNING: sft_train.jsonl has 1 examples above --max-chars (1)" in captured.err
    assert "train:1" in read_jsonl(tmp_path / "sft_train.jsonl")
