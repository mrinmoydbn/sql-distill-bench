"""Shared prompt format for baseline inference and supervised fine-tuning."""

from eval.eval_sql import require_string

SYSTEM_PROMPT = "Output only a single valid SQLite query inside a ```sql code block, with no explanation."


def build_messages(record: dict[str, object]) -> list[dict[str, str]]:
    """Build the system and user turns for one Text-to-SQL example."""
    schema = require_string(record, "schema_ddl")
    question = require_string(record, "question")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"SQLite schema:\n{schema}\n\nQuestion:\n{question}"},
    ]


def format_training_example(record: dict[str, object]) -> dict[str, list[dict[str, str]]]:
    """Use the inference turns verbatim and add the expected assistant answer."""
    gold_sql = require_string(record, "gold_sql")
    return {
        "messages": [
            *build_messages(record),
            {"role": "assistant", "content": f"```sql\n{gold_sql}\n```"},
        ]
    }
