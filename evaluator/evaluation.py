from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .answer import Answer
from .dataset import Context
from .judge import Verdict


@dataclass(frozen=True)
class EvaluationSpec:
    dataset: str
    subject: dict[str, Any] = field(default_factory=dict)
    judge: dict[str, Any] | None = None
    mapping: dict[str, Any] = field(default_factory=dict)
    purpose: str = ""
    trigger: str = ""
    note: str = ""


@dataclass
class PhaseState:
    started_at: str | None = None
    finished_at: str | None = None


@dataclass(frozen=True)
class Failure:
    stage: str
    message: str


@dataclass
class Record:
    id: int | str
    question: str
    ground_truth: Any = None
    context: Context = field(default_factory=dict)
    answer: Answer | None = None
    verdict: Verdict | None = None
    failure: Failure | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "context": self.context,
            "answer": self.answer.to_dict() if self.answer else None,
            "verdict": self.verdict.to_dict() if self.verdict else None,
            "failure": (
                {"stage": self.failure.stage, "message": self.failure.message}
                if self.failure
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Record:
        answer = data.get("answer")
        verdict = data.get("verdict")
        failure = data.get("failure")
        return cls(
            id=data["id"],
            question=data.get("question", ""),
            ground_truth=data.get("ground_truth"),
            context=dict(data.get("context", {})),
            answer=Answer.from_dict(answer) if answer else None,
            verdict=Verdict.from_dict(verdict) if verdict else None,
            failure=Failure(stage=failure["stage"], message=failure["message"])
            if failure
            else None,
        )


# Fixed phase order; "the previous phase" is the one before in this sequence.
PHASES = ("pending", "generating", "generated", "scoring", "scored")


@dataclass
class Evaluation:
    id: str
    spec: EvaluationSpec
    owner: str = ""
    created_at: str = ""
    records: list[Record] = field(default_factory=list)
    status: str = "partial"
    generation: PhaseState = field(default_factory=PhaseState)
    scoring: PhaseState | None = None

    @property
    def phase(self) -> str:
        if self.generation.finished_at is None:
            return "generating" if self.generation.started_at else "pending"
        if self.scoring is None:
            return "generated"
        if self.scoring.finished_at is None:
            return "scoring"
        return "scored"

    def progress(self) -> dict[str, int]:
        return {
            "total": len(self.records),
            "answered": sum(record.answer is not None for record in self.records),
            "judged": sum(record.verdict is not None for record in self.records),
            "failed": sum(record.failure is not None for record in self.records),
        }

    def summary(self) -> dict[str, Any]:
        metric_values: dict[str, list[float]] = {}
        for record in self.records:
            if record.verdict is None:
                continue
            for name, value in record.verdict.metrics.items():
                metric_values.setdefault(name, []).append(float(value))
        return {
            "run_id": self.id,
            "phase": self.phase,
            **self.progress(),
            "average_metrics": {
                name: sum(values) / len(values)
                for name, values in metric_values.items()
                if values
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "spec": {
                "dataset": self.spec.dataset,
                "subject": self.spec.subject,
                "judge": self.spec.judge,
                "mapping": self.spec.mapping,
                "purpose": self.spec.purpose,
                "trigger": self.spec.trigger,
                "note": self.spec.note,
            },
            "owner": self.owner,
            "created_at": self.created_at,
            "status": self.status,
            "generation": {
                "started_at": self.generation.started_at,
                "finished_at": self.generation.finished_at,
            },
            "scoring": (
                {
                    "started_at": self.scoring.started_at,
                    "finished_at": self.scoring.finished_at,
                }
                if self.scoring
                else None
            ),
            "results": [record.to_dict() for record in self.records],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Evaluation:
        spec = data.get("spec", {})
        generation = data.get("generation", {})
        scoring = data.get("scoring")
        return cls(
            id=data["id"],
            spec=EvaluationSpec(
                dataset=spec.get("dataset", ""),
                subject=dict(spec.get("subject", {})),
                judge=spec.get("judge"),
                mapping=dict(spec.get("mapping", {})),
                purpose=spec.get("purpose", ""),
                trigger=spec.get("trigger", ""),
                note=spec.get("note", ""),
            ),
            owner=data.get("owner", ""),
            created_at=data.get("created_at", ""),
            records=[
                Record.from_dict(row) for row in data.get("results", []) if "id" in row
            ],
            status=data.get("status", "partial"),
            generation=PhaseState(
                started_at=generation.get("started_at"),
                finished_at=generation.get("finished_at"),
            ),
            scoring=PhaseState(
                started_at=scoring.get("started_at"),
                finished_at=scoring.get("finished_at"),
            )
            if scoring
            else None,
        )
