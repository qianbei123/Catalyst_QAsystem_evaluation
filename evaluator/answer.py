from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .dataset import Context


@dataclass(frozen=True)
class AnswerRequest:
    id: int | str
    question: str
    context: Context = field(default_factory=dict)


@dataclass(frozen=True)
class Answer:
    text: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "details": self.details}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Answer:
        return cls(text=data.get("text", ""), details=dict(data.get("details", {})))


class Answerer(Protocol):
    async def answer(self, request: AnswerRequest) -> Answer: ...


class CallableAnswerer:
    def __init__(
        self,
        fn: Callable[[AnswerRequest], Answer | str | Awaitable[Answer | str]],
    ):
        self._fn = fn

    async def answer(self, request: AnswerRequest) -> Answer:
        result = self._fn(request)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, Answer):
            return result
        return Answer(text=str(result))
