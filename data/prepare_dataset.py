"""Build schema-disjoint, execution-verified JSONL splits from local Spider 1.0."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sqlite3
from typing import TypedDict

from eval.eval_sql import QueryError, SQLiteValue, connect_readonly, execute_sql, require_string

LOG = logging.getLogger(__name__)
VAL_SIZE = 100
DEFAULT_TEST_SIZE = 400


class RequiredRecord(TypedDict):
    id: str
    db_id: str
    db_path: str
    schema_ddl: str
    question: str
    gold_sql: str


class Record(RequiredRecord, total=False):
    difficulty: str


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sample_value(value: SQLiteValue) -> object:
    if isinstance(value, bytes):
        return {"blob_hex": value.hex()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def schema_context(db_path: Path) -> str:
    sections: list[str] = []
    with closing(connect_readonly(db_path)) as connection:
        tables = connection.execute(
            """
            SELECT name, sql FROM sqlite_master
            WHERE type = 'table' AND name NOT GLOB 'sqlite_*' AND sql IS NOT NULL
            ORDER BY name COLLATE BINARY
            """
        ).fetchall()
        for name, ddl in tables:
            table = quote_identifier(name)
            cursor = connection.execute(f"SELECT * FROM {table} LIMIT 0")
            columns = [quote_identifier(column[0]) for column in cursor.description]
            ordering = ", ".join(f"{column} COLLATE BINARY, typeof({column})" for column in columns)
            rows = connection.execute(f"SELECT * FROM {table} ORDER BY {ordering} LIMIT 2")
            lines = [
                "-- sample row: " + json.dumps([sample_value(value) for value in row])
                for row in rows
            ]
            sections.append("\n".join([ddl, *lines]))
    return "\n\n".join(sections)


def portable_db_path(db_path: Path, out_dir: Path) -> str:
    try:
        return Path(os.path.relpath(db_path, out_dir)).as_posix()
    except ValueError:
        # Windows cannot express a relative path across drives.
        return db_path.as_posix()


def verify_source(
    spider_dir: Path, filename: str, out_dir: Path, schemas: dict[str, str | None]
) -> list[Record]:
    path = spider_dir / filename
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError(f"{path}: expected an array")
    records: list[Record] = []
    for index, item in enumerate(source):
        record_id = f"{path.stem}:{index:06d}"
        if not isinstance(item, dict):
            raise ValueError(f"{record_id}: expected an object")
        db_id = require_string(item, "db_id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
            raise ValueError(f"{record_id}: invalid db_id {db_id!r}")
        db_path = spider_dir / "database" / db_id / f"{db_id}.sqlite"
        gold_sql = require_string(item, "query")
        try:
            execute_sql(db_path, gold_sql)
        except QueryError as error:
            LOG.warning("Dropping %s (%s): %s: %s", record_id, db_id, error.category, error)
            continue

        if db_id not in schemas:
            try:
                schemas[db_id] = schema_context(db_path)
            except (sqlite3.Error, UnicodeError) as error:
                LOG.warning("Cannot extract schema for %s: %s", db_id, error)
                schemas[db_id] = None
        ddl = schemas[db_id]
        if ddl is None:
            LOG.warning("Dropping %s (%s): schema unavailable", record_id, db_id)
            continue

        record: Record = {
            "id": record_id,
            "db_id": db_id,
            "db_path": portable_db_path(db_path, out_dir),
            "schema_ddl": ddl,
            "question": require_string(item, "question"),
            "gold_sql": gold_sql,
        }
        if isinstance(difficulty := item.get("difficulty"), str):
            record["difficulty"] = difficulty
        records.append(record)
    LOG.info("Verified %d/%d examples in %s", len(records), len(source), filename)
    return records


def make_splits(
    train: list[Record], dev: list[Record], *, seed: int, test_size: int
) -> dict[str, list[Record]]:
    if not train:
        raise ValueError("No executable training examples")
    if not 300 <= test_size <= 500:
        raise ValueError("Test size must be between 300 and 500")

    train_ids = {record["db_id"] for record in train}
    dev_by_db: dict[str, list[Record]] = defaultdict(list)
    for record in dev:
        if record["db_id"] not in train_ids:
            dev_by_db[record["db_id"]].append(record)

    randomizer = random.Random(seed)
    db_ids = sorted(dev_by_db)
    randomizer.shuffle(db_ids)
    max_val_pool = sum(map(len, dev_by_db.values())) - test_size
    if max_val_pool < VAL_SIZE:
        raise ValueError("Not enough executable examples in development-only databases")

    # Find a set of whole databases that can supply validation while reserving
    # enough examples for test. Prefer the smallest feasible validation pool.
    pools: dict[int, tuple[str, ...]] = {0: ()}
    for db_id in db_ids:
        for size, pool in list(pools.items()):
            if size >= VAL_SIZE:
                continue
            combined = size + len(dev_by_db[db_id])
            if combined <= max_val_pool and combined not in pools:
                pools[combined] = (*pool, db_id)
    val_pool_size = min((size for size in pools if size >= VAL_SIZE), default=None)
    if val_pool_size is None:
        raise ValueError("Development databases cannot supply both requested split sizes")
    val_ids = set(pools[val_pool_size])
    val_pool = [record for db_id in db_ids if db_id in val_ids for record in dev_by_db[db_id]]
    test_pool = [record for db_id in db_ids if db_id not in val_ids for record in dev_by_db[db_id]]
    val = randomizer.sample(val_pool, VAL_SIZE)
    test = randomizer.sample(test_pool, test_size)

    val_schemas = {record["db_id"] for record in val}
    test_schemas = {record["db_id"] for record in test}
    assert train_ids.isdisjoint(val_schemas)
    assert train_ids.isdisjoint(test_schemas)
    assert val_schemas.isdisjoint(test_schemas)
    return {"train": train, "val": val, "test": test}


def prepare_dataset(
    spider_dir: Path, out_dir: Path, *, seed: int = 42, test_size: int = DEFAULT_TEST_SIZE
) -> dict[str, list[Record]]:
    spider_dir, out_dir = spider_dir.resolve(), out_dir.resolve()
    schemas: dict[str, str | None] = {}
    train = verify_source(spider_dir, "train_spider.json", out_dir, schemas)
    dev = verify_source(spider_dir, "dev.json", out_dir, schemas)
    splits = make_splits(train, dev, seed=seed, test_size=test_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as destination:
            for record in records:
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
        LOG.info("Wrote %d examples across %d databases to %s",
                 len(records), len({record["db_id"] for record in records}), path)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spider-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    args = parser.parse_args()
    if not 300 <= args.test_size <= 500:
        parser.error("--test-size must be between 300 and 500")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        prepare_dataset(args.spider_dir, args.out_dir, seed=args.seed, test_size=args.test_size)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
