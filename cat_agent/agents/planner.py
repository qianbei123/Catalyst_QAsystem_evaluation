from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from cat_agent.prompt import COMPLETION, PLAN
from cat_agent.pipeline.retrieval_controller import current_controller

STEPS = ("cat_kg", "cat_lit")
PRONOUNS = (
    "it",
    "its",
    "they",
    "them",
    "their",
    "this",
    "that",
    "these",
    "those",
    "the former",
    "the latter",
    "aforementioned",
    "he",
    "she",
    "him",
    "his",
    "her",
)
PRONOUN_RE = re.compile(r"\b(" + "|".join(map(re.escape, PRONOUNS)) + r")\b", re.IGNORECASE)


def message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content)


def recent_history(messages: list, turns: int = 3) -> list:
    kept = []
    human_turns = 0
    for message in reversed(messages):
        if not isinstance(message, (HumanMessage, AIMessage)):
            continue
        if getattr(message, "name", None):
            continue
        kept.append(message)
        if isinstance(message, HumanMessage):
            human_turns += 1
            if human_turns >= turns:
                break
    kept.reverse()
    return kept


def history_text(messages: list) -> str:
    if not messages:
        return ""
    lines = ["Conversation history:"]
    for message in messages:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {message_text(message)}")
    return "\n".join(lines)


def needs_completion(query: str) -> bool:
    return bool(PRONOUN_RE.search(query))


def parse_plan(text: str) -> tuple[list[str], str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return ["cat_lit"], "No parseable plan; use the default route"
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return ["cat_lit"], "Plan parsing failed; use the default route"
    if not isinstance(data, dict):
        return ["cat_lit"], "Invalid planning object"
    raw = data.get("execution_steps", ["cat_lit"])
    steps = raw if raw in (["cat_kg"], ["cat_lit"], ["cat_kg", "cat_lit"]) else ["cat_lit"]
    return steps, str(data.get("reasoning", ""))


def question_spec(text: str, query: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
        spec = data.get("question_spec", {}) if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        spec = {}
    if not isinstance(spec, dict):
        spec = {}
    points = spec.get("required_points", [])
    points = points if isinstance(points, list) else []
    normalized = {}
    for point in points:
        if not isinstance(point, dict) or not isinstance(point.get("text"), str) or not point["text"].strip():
            continue
        need = point.get("evidence_need", "unspecified")
        if need not in ("structured_reaction", "literature", "both"):
            need = "unspecified"
        normalized[point["text"].strip()] = need
    if not normalized:
        normalized[query] = "unspecified"
    result = {"original_query": query, "reaction": str(spec.get("reaction", "")),
              "required_points": [{"id": f"P{i}", "text": value, "evidence_need": need}
                                  for i, (value, need) in enumerate(normalized.items(), 1)]}
    for key in ("entities", "constraints", "ambiguities"):
        value = spec.get(key, [])
        result[key] = value if isinstance(value, list) else []
    return result


class Planner:
    def __init__(self, model):
        self.model = model

    async def invoke(self, messages: list):
        controller = current_controller.get()
        if controller:
            return await controller.invoke_model(self.model, messages, "planner")
        return await self.model.ainvoke(messages)

    async def plan(self, messages: list) -> dict[str, Any]:
        if not messages:
            raise ValueError("messages is empty")
        query = message_text(messages[-1])
        history = recent_history(messages[:-1])
        completed = await self.complete(query, history)
        response = await self.invoke(
            [HumanMessage(content=PLAN.format(history=history_text(history), query=completed))]
        )
        steps, reasoning = parse_plan(message_text(response))
        return {"query": completed, "steps": steps, "reasoning": reasoning,
                "question_spec": question_spec(message_text(response), completed)}

    async def complete(self, query: str, history: list) -> str:
        if not history or not needs_completion(query):
            return query
        response = await self.invoke(
            [
                HumanMessage(
                    content=COMPLETION.format(history=history_text(history), query=query)
                )
            ]
        )
        completed = message_text(response).strip().strip('"').strip("'").strip()
        return completed or query
