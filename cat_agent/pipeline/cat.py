from __future__ import annotations

import os

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from cat_agent.agents.cat_kg import CatKG
from cat_agent.agents.cat_lit import CatLitAgent
from cat_agent.agents.planner import Planner, question_spec
from cat_agent.agents.answer_verifier import AnswerVerifier
from cat_agent.agents.evidence import json_text
from cat_agent.pipeline.retrieval_controller import RetrievalController, RetrievalLimits, current_controller
from cat_agent.store.kg import ReactionSearch
from cat_agent.store.lit import literature
from config import load_config


def chat_model() -> ChatOpenAI:
    cfg = load_config("chat")
    return ChatOpenAI(
        model=cfg["model"],
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        temperature=cfg.get("temperature", 0),
        timeout=cfg.get("timeout", 180),
    )


def dialogue(messages: list) -> list:
    kept = []
    for message in messages:
        if isinstance(message, HumanMessage) or isinstance(message, AIMessage) and message.name == "synthesizer":
            kept.append(message)
    return kept


def with_query(messages: list, query: str) -> list:
    history = dialogue(messages)
    if not history or not isinstance(history[-1], HumanMessage):
        return [HumanMessage(content=query)]
    if history[-1].content == query:
        return history
    return history[:-1] + [HumanMessage(content=query)]


class Cat:
    def __init__(self, model=None, cat_kg=None, cat_lit=None, limits: RetrievalLimits | None = None):
        self.model = model or chat_model()
        self.planner = Planner(self.model)
        self.cat_kg = cat_kg or CatKG(self.model, ReactionSearch().as_tools())
        factual, opinion, paper = ((None, None, None) if cat_lit is not None else
                                   literature(self.model, include_paper=True, extract_passages=False))
        self.cat_lit = cat_lit or CatLitAgent(self.model, factual, opinion, paper=paper)
        self.limits = limits or RetrievalLimits()
        self.verifier = AnswerVerifier(self.model)

    async def query(self, messages: list) -> dict:
        if not messages:
            raise ValueError("messages is empty")
        controller = RetrievalController(self.limits)
        token = current_controller.set(controller)
        try:
            try:
                plan = await self.planner.plan(messages)
            except Exception as exc:
                query = str(messages[-1].content)
                plan = {"query": query, "steps": ["cat_lit"], "reasoning": "Planning unavailable; preserve original question",
                        "question_spec": question_spec("", query)}
                controller.decisions.append({"purpose": "planner_fallback", "error": str(exc)})
            return await self.run(messages, plan)
        finally:
            current_controller.reset(token)

    async def run(self, messages: list, plan: dict) -> dict:
        controller = current_controller.get() or RetrievalController(self.limits)
        token = current_controller.set(controller)
        try:
            return await self.execute(messages, plan, controller)
        finally:
            current_controller.reset(token)

    async def execute(self, messages: list, plan: dict, controller: RetrievalController) -> dict:
        query = plan["query"]
        planned = plan.get("steps", ["cat_lit"])
        planned = [step for step in dict.fromkeys(planned) if step in ("cat_kg", "cat_lit")] or ["cat_lit"]
        controller.spec = question_spec(json_text({"question_spec": plan.get("question_spec", {})}), query)
        asked = with_query(messages, query)
        answers = {"cat_kg": [], "cat_lit": []}
        steps = []
        for index, step in enumerate(planned):
            remaining = max(0, self.limits.initial_calls - controller.counts["initial"])
            # Reserve a share for the other initial route instead of letting the first consume all calls.
            quota = remaining // (len(planned) - index)
            controller.begin_stage("initial", quota)
            result = await self.run_agent(step, asked, controller)
            answers[step].append(result.get("answer", ""))
            steps.append(step)

        coverage = await self.verifier.coverage(query, controller)
        if await self.followup(query, coverage["actions"], controller, steps, answers):
            coverage = await self.verifier.coverage(query, controller, previous=coverage)
        verification = {"passed": False, "issues": ["No candidate generated"], "actions": []}
        fallback = False
        answer = ""
        # Discovery mode only synthesizes evidence and skips verification and revision:
        # verification checks whether an answer is backed by evidence, while discovery
        # questions ask for hypotheses beyond that evidence, so tightening would remove them.
        discovery = bool(os.environ.get("CAT_DISCOVERY"))
        try:
            answer = await self.verifier.compose(query, controller, coverage)
            if discovery:
                verification = {"passed": True, "issues": [], "actions": [], "skipped": "discovery mode"}
            else:
                verification = await self.verifier.verify(query, answer, controller, coverage)
            if not discovery:
                if not verification["passed"]:
                    controller.decisions.append({"purpose": "repair", "round": 1, "issues": verification["issues"]})
                    if await self.followup(query, verification["actions"], controller, steps, answers):
                        coverage = await self.verifier.coverage(query, controller, previous=coverage)
                    answer = await self.verifier.compose(query, controller, coverage,
                                                         {"previous_answer": answer, "issues": verification["issues"]})
                    verification = await self.verifier.verify(query, answer, controller, coverage)
                    if not verification["passed"]:
                        fallback = True
        except Exception as exc:
            controller.decisions.append({"purpose": "answer_fallback", "error": str(exc)})
            verification = {"passed": False, "issues": [str(exc)], "actions": []}
            fallback = True
        if fallback:
            # Last synthesized answer first; child answers remain useful if synthesis timed out.
            drafts = [answer, *reversed(answers["cat_lit"]), *reversed(answers["cat_kg"])]
            answer = await self.verifier.fallback(query, controller, coverage, drafts, verification["issues"])
        controller.decisions.append({"purpose": "final_answer", "verified": verification["passed"],
                                     "fallback": fallback, "answer_with_evidence_ids": answer})
        answer = self.verifier.render_citations(answer, controller)
        return {
            "query": query,
            "steps": steps,
            "planned_steps": planned,
            "reasoning": plan.get("reasoning", ""),
            "question_spec": controller.spec,
            "cat_kg": "\n\n".join(answers["cat_kg"]) or None,
            "cat_lit": "\n\n".join(answers["cat_lit"]) or None,
            "documents": controller.ledger.documents(),
            "retrieval": controller.trace(),
            "coverage": coverage,
            "verification": {**verification, "fallback": fallback},
            "answer": answer,
            "messages": messages + [AIMessage(content=answer, name="synthesizer")],
        }

    async def run_agent(self, route: str, messages: list, controller) -> dict:
        agent = self.cat_kg if route == "cat_kg" else self.cat_lit
        try:
            result = await agent.query(messages)
            # Preserve compatibility with injected Cat-Lit agents that return documents only.
            for doc in result.get("documents", []):
                metadata = {**doc.get("metadata", {}), "source": doc.get("source", "Unknown source")}
                controller.ledger.add(doc["content"], metadata, kind="literature", call_id="",
                                      stage="agent_documents", score=doc.get("score"), status="accepted")
            return result
        except Exception as exc:
            controller.decisions.append({"purpose": "agent_error", "route": route, "error": str(exc)})
            return {"answer": "", "documents": []}

    async def followup(self, query: str, actions: list, controller, steps: list, answers: dict) -> bool:
        performed = False
        for action in actions[:2]:
            controller.begin_stage("followup", 1)
            if not controller.available(bool(action["source"])):
                controller.decisions.append({"purpose": "followup_skipped", "reason": "budget_or_deadline", "action": action})
                continue
            route = action["route"]
            controller.decisions.append({"purpose": "followup", "action": action})
            tools = getattr(getattr(self.cat_lit, "agent", None), "tools", {})
            tool_name = "paper_retrieval" if action["source"] else "factual_retrieval"
            if route == "cat_lit" and tool_name in tools:
                args = {"query": action["query"]}
                if action["source"]:
                    args["source"] = action["source"]
                event = controller.reserve(tool_name, args, paper=bool(action["source"]))
                result = await controller.execute(tools[tool_name], event, "Cat-Lit Agent")
                answers[route].append(result)
                performed |= event["status"] == "ok"
                if event["status"] != "denied" and route not in steps:
                    steps.append(route)
            else:
                if action["source"]:
                    controller.decisions.append({"purpose": "followup_skipped", "reason": "paper_tool_unavailable"})
                    continue
                result = await self.run_agent(route, [HumanMessage(content=
                    f"Original question: {query}\nAddress only this evidence gap in this round: {json_text(action)}")], controller)
                if route not in steps:
                    steps.append(route)
                answers[route].append(result.get("answer", ""))
                performed = True
        return performed
