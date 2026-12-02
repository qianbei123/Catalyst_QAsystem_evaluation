from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .. import Sample


@dataclass(frozen=True)
class FieldSpec:
    question: str
    ground_truth: str
    id: str | None = None
    context: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "ground_truth": self.ground_truth,
            "id": self.id,
            "context": list(self.context),
        }


def map_records(
    records: Iterable[dict[str, Any]],
    fields: FieldSpec,
    *,
    id_prefix: str = "",
) -> list[Sample]:
    samples = []
    for index, row in enumerate(records, start=1):
        query = row.get(fields.question)
        ground_truth = row.get(fields.ground_truth)
        if not isinstance(query, str):
            raise TypeError(f"record #{index} field {fields.question} must be a string")
        sample_id = row[fields.id] if fields.id else f"{id_prefix}-{index}"
        context = {key: row[key] for key in fields.context if key in row}
        samples.append(
            Sample(id=sample_id, question=query, ground_truth=ground_truth, context=context)
        )
    return samples
