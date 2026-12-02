from __future__ import annotations

from .. import Answer, AnswerRequest


class EchoAnswerer:
    async def answer(self, request: AnswerRequest) -> Answer:
        return Answer(text=request.question)


ANSWERERS: dict[str, type] = {
    "echo": EchoAnswerer,
}
