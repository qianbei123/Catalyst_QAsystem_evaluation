from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from cat_agent.pipeline.retrieval_controller import BoundedAgent

from cat_agent.prompt import CAT_KG


def answer_text(result: dict[str, Any]) -> str:
    for message in reversed(result["messages"]):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


class CatKG:
    def __init__(self, model, tools: Sequence[BaseTool | Any], prompt: str = CAT_KG):
        self.agent = BoundedAgent(
            model=model,
            tools=list(tools),
            name="Cat-KG Agent",
            prompt=prompt,
        )

    async def query(self, messages: list) -> dict[str, Any]:
        result = await self.agent.ainvoke({"messages": messages})
        return {"answer": answer_text(result), "retrieval": result.get("retrieval", {})}
