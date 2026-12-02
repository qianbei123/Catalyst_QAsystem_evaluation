from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Keys and values are defined by the business layer; the framework only passes them through.
Context = dict[str, Any]


@dataclass(frozen=True)
class Sample:
    id: int | str
    question: str
    ground_truth: Any = None
    context: Context = field(default_factory=dict)


def read_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix in {".jsonl", ".ndjson"}:
        records = _read_jsonl(path)
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise TypeError(f"expected {path} to be a JSON array, got {type(records).__name__}")

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(
                f"{path} record #{index} must be a JSON object, "
                f"got {type(record).__name__}"
            )
    return records


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} line {number} is not valid JSON: {error.msg}"
                ) from error
    return records
