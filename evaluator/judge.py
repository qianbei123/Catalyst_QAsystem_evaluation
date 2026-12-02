from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .dataset import Context


@dataclass(frozen=True)
class JudgeRequest:
    id: int | str
    question: str
    ground_truth: Any
    response: str
    context: Context = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"metrics": self.metrics, "reason": self.reason}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Verdict:
        return cls(
            metrics={name: float(value) for name, value in data.get("metrics", {}).items()},
            reason=data.get("reason"),
        )


class Judge(Protocol):
    async def judge(self, request: JudgeRequest) -> Verdict: ...


class CallableJudge:
    def __init__(
        self,
        fn: Callable[
            [JudgeRequest],
            Verdict | dict[str, float] | Awaitable[Verdict | dict[str, float]],
        ],
    ):
        self._fn = fn

    async def judge(self, request: JudgeRequest) -> Verdict:
        result = self._fn(request)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, Verdict):
            return result
        return Verdict(metrics={name: float(value) for name, value in result.items()})
