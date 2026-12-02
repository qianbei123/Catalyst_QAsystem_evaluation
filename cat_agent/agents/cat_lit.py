from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from cat_agent.pipeline.retrieval_controller import BoundedAgent, current_controller, current_call
from cat_agent.agents.evidence import normalize_doi

from cat_agent.prompt import CAT_LIT

Factual = Callable[[str], Awaitable[tuple[str, Sequence[tuple[Document, float]] | None]]]
Opinion = Callable[[str], Awaitable[str]]

collected_documents: ContextVar[list[dict[str, Any]]] = ContextVar("cat_lit_documents")


def format_documents(docs: Sequence[tuple[Document, float]]) -> list[dict[str, Any]]:
    formatted = []
    for doc, score in docs:
        formatted.append(
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown source"),
                "score": float(score) if score is not None else 0.0,
                "metadata": dict(doc.metadata),
            }
        )
    return formatted


def answer_text(result: dict[str, Any]) -> str:
    for message in reversed(result["messages"]):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            content = message.content
            if isinstance(content, str) and "RELEVANCE_SCORE:" in content:
                return content.split("RELEVANCE_SCORE:", 1)[0].strip()
            return content if isinstance(content, str) else str(content)
    return ""


class CatLitAgent:
    def __init__(self, model, factual: Factual, opinion: Opinion, prompt: str = CAT_LIT, paper=None):
        async def factual_retrieval(query: str) -> str:
            answer, docs = await factual(query)
            if docs:
                collected_documents.get([]).extend(format_documents(docs))
                controller = current_controller.get()
                if controller:
                    for doc, score in docs:
                        controller.ledger.add(doc.page_content, doc.metadata, kind="literature",
                                              call_id=current_call.get(), stage="factual_result",
                                              score=score, status="accepted")
            return answer

        async def opinion_retrieval(query: str) -> str:
            return await opinion(query)

        async def paper_retrieval(query: str, source: str) -> str:
            controller = current_controller.get()
            if not controller or (source not in controller.ledger.sources()
                                  and normalize_doi(source) not in controller.ledger.known_dois()):
                raise ValueError("source must match a retrieved paper or a graph-returned DOI")
            answer, docs = await paper(query, source)
            if docs:
                collected_documents.get([]).extend(format_documents(docs))
            return answer

        tools = [factual_retrieval, opinion_retrieval]
        if paper is not None:
            tools.append(paper_retrieval)
        self.agent = BoundedAgent(
            model=model,
            tools=tools,
            name="Cat-Lit Agent",
            prompt=prompt,
        )

    async def query(self, messages: list) -> dict[str, Any]:
        documents: list[dict[str, Any]] = []
        token = collected_documents.set(documents)
        try:
            result = await self.agent.ainvoke({"messages": messages})
        finally:
            collected_documents.reset(token)
        unique = {(item["source"], item["content"]): item for item in documents}
        return {"answer": answer_text(result), "documents": list(unique.values()),
                "retrieval": result.get("retrieval", {})}
