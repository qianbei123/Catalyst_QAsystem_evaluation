from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections import Counter
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import threading
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

from cat_agent.agents.evidence import EvidenceLedger, json_text
from cat_agent.prompt.control import AGENT_CONTEXT, STOP_RETRIEVAL

logger = logging.getLogger(__name__)
current_controller: ContextVar[RetrievalController | None] = ContextVar("cat_controller", default=None)
current_call: ContextVar[str] = ContextVar("cat_tool_call", default="")
current_tool_deadline: ContextVar[float | None] = ContextVar("cat_tool_deadline", default=None)


@dataclass(frozen=True)
class RetrievalLimits:
    initial_calls: int = 4
    followup_calls: int = 2
    paper_calls: int = 2
    total_calls: int = 8
    tool_timeout: float = 120
    model_timeout: float = 120
    retrieval_seconds: float = 420
    request_seconds: float = 600
    final_answer_seconds: float = 120
    max_agent_turns: int = 8

    def __post_init__(self):
        for name in ("initial_calls", "followup_calls", "paper_calls", "total_calls"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if min(self.tool_timeout, self.model_timeout, self.retrieval_seconds, self.request_seconds, self.final_answer_seconds) <= 0:
            raise ValueError("timeouts must be positive")
        if self.max_agent_turns < 1 or self.request_seconds <= self.retrieval_seconds:
            raise ValueError("reserve time after retrieval for synthesis; max_agent_turns must be positive")


class RetrievalController:
    def __init__(self, limits: RetrievalLimits | None = None):
        self.limits = limits or RetrievalLimits()
        self.started = time.monotonic()
        self.ledger = EvidenceLedger()
        self.spec: dict = {}
        self.phase = "initial"
        self.stage_limit = self.limits.initial_calls
        self.stage_calls = 0
        self.counts = Counter()
        self.events: list[dict] = []
        self.decisions: list[dict] = []
        self.transport_attempts: list[dict] = []
        self.lock = threading.Lock()
        self.seen: set[str] = set()

    def remaining(self, retrieval: bool = False) -> float:
        duration = self.limits.retrieval_seconds if retrieval else self.limits.request_seconds
        return max(0.0, duration - (time.monotonic() - self.started))

    def begin_stage(self, phase: str, limit: int):
        self.phase, self.stage_limit, self.stage_calls = phase, limit, 0

    def available(self, paper: bool = False) -> bool:
        bucket = "paper" if paper else self.phase
        maximum = getattr(self.limits, f"{bucket}_calls")
        return (self.remaining(True) > 0 and sum(self.counts.values()) < self.limits.total_calls
                and self.counts[bucket] < maximum and self.stage_calls < self.stage_limit)

    def reserve(self, name: str, args: dict, *, paper: bool = False) -> dict:
        fingerprint = json.dumps([name, args], sort_keys=True, ensure_ascii=False, default=str)
        event = {"id": f"T{len(self.events) + 1}", "tool": name, "args": args,
                 "phase": self.phase, "bucket": "paper" if paper else self.phase}
        self.events.append(event)
        if fingerprint in self.seen:
            event.update(status="denied", reason="duplicate_call")
        elif not self.available(paper):
            event.update(status="denied", reason="budget_or_deadline")
        else:
            self.seen.add(fingerprint)
            self.counts[event["bucket"]] += 1
            self.stage_calls += 1
            event["status"] = "reserved"
        logger.info("Cat-Agent tool %s %s: %s, counts=%s", event["id"], name, event["status"], dict(self.counts))
        return event

    async def invoke_model(self, model, messages: list, purpose: str):
        if purpose == "best_effort_answer":
            # A bounded reserve exclusively for the final answer, never more retrieval.
            remaining = self.limits.request_seconds + self.limits.final_answer_seconds - (time.monotonic() - self.started)
            timeout = min(self.limits.final_answer_seconds, remaining)
        else:
            timeout = min(self.limits.model_timeout, self.remaining())
        if timeout <= 0:
            raise TimeoutError("Cat-Agent request deadline reached")
        started = time.monotonic()
        event = {"purpose": purpose, "status": "running"}
        self.decisions.append(event)
        logger.info("Cat-Agent model stage: %s (timeout %.1fs)", purpose, timeout)
        try:
            response = await asyncio.wait_for(model.ainvoke(messages), timeout)
            event["status"] = "ok"
            return response
        except asyncio.CancelledError:
            event["status"] = "cancelled"
            raise
        except Exception as exc:
            event.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            event["seconds"] = round(time.monotonic() - started, 3)
            logger.info("Cat-Agent model stage completed: %s %s (%.1fs)", purpose, event["status"], event["seconds"])

    def transport(self, service: str, timeout: float) -> float:
        remaining = self.remaining(True)
        deadline = current_tool_deadline.get()
        if deadline is not None:
            remaining = min(remaining, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Retrieval deadline reached")
        with self.lock:
            self.transport_attempts.append({"call_id": current_call.get(), "service": service})
        return min(timeout, remaining)

    async def execute(self, tool: BaseTool, event: dict, agent_name: str):
        if event["status"] == "denied":
            return json_text(event)
        token = current_call.set(event["id"])
        started = time.monotonic()
        deadline_token = current_tool_deadline.set(started + min(self.limits.tool_timeout, self.remaining(True)))
        try:
            timeout = min(self.limits.tool_timeout, self.remaining(True))
            if timeout <= 0:
                raise TimeoutError("Retrieval deadline reached")
            result = await asyncio.wait_for(tool.ainvoke(event["args"]), timeout)
            event.update(status="ok", result=result)
            if agent_name == "Cat-KG Agent" and result:
                self.ledger.add(json_text(result), {"source": f"Cat-KG:{tool.name}"},
                                kind="graph", call_id=event["id"], stage="tool_result", status="accepted")
            return result if isinstance(result, str) else json_text(result)
        except asyncio.CancelledError:
            event["status"] = "cancelled"
            raise
        except Exception as exc:
            event.update(status="error", error=f"{type(exc).__name__}: {exc}")
            return json_text({"error": event["error"], "instruction": "Report the evidence gap; do not infer absence."})
        finally:
            event["seconds"] = round(time.monotonic() - started, 3)
            current_tool_deadline.reset(deadline_token)
            current_call.reset(token)

    def trace(self) -> dict:
        return json.loads(json_text({"limits": asdict(self.limits), "counts": dict(self.counts),
                "seconds": round(time.monotonic() - self.started, 3),
                "tool_calls": self.events, "transport_attempts": self.transport_attempts,
                "decisions": self.decisions, "evidence": list(self.ledger.records.values())}))


class BoundedAgent:
    def __init__(self, model, tools, name: str, prompt: str):
        self.model, self.name, self.prompt = model, name, prompt
        self.tools = {}
        for candidate in tools:
            if isinstance(candidate, BaseTool):
                tool = candidate
            elif inspect.iscoroutinefunction(candidate):
                tool = StructuredTool.from_function(coroutine=candidate)
            else:
                tool = StructuredTool.from_function(candidate)
            self.tools[tool.name] = tool
        self.bound_model = model.bind_tools(list(self.tools.values()))

    async def ainvoke(self, state: dict, config: dict | None = None) -> dict:
        controller = current_controller.get()
        token = None
        if controller is None:
            controller = RetrievalController()
            token = current_controller.set(controller)
        messages = [SystemMessage(content=self.prompt), *state["messages"]]
        messages.append(HumanMessage(content=AGENT_CONTEXT.format(
            spec=json_text(controller.spec), evidence=controller.ledger.context(),
            budget=json_text({"phase": controller.phase, "stage_limit": controller.stage_limit,
                              "used": dict(controller.counts)}))))
        try:
            for _ in range(controller.limits.max_agent_turns):
                if not (controller.available() or ("paper_retrieval" in self.tools and controller.available(True))):
                    break
                response = await controller.invoke_model(self.bound_model, messages, self.name)
                messages.append(response)
                if not response.tool_calls:
                    return {"messages": messages, "retrieval": controller.trace()}
                pending = []
                for call in response.tool_calls:
                    tool = self.tools.get(call["name"])
                    if tool is None:
                        event = {"id": f"T{len(controller.events) + 1}", "tool": call["name"],
                                 "args": call["args"], "phase": controller.phase,
                                 "status": "denied", "reason": "unknown_tool"}
                        controller.events.append(event)
                    else:
                        event = controller.reserve(tool.name, call["args"], paper=tool.name == "paper_retrieval")
                    pending.append((call, tool, event))
                outputs = await asyncio.gather(*(
                    controller.execute(tool, event, self.name) if tool else asyncio.sleep(0, result=json_text(event))
                    for _, tool, event in pending))
                for (call, _, _), output in zip(pending, outputs):
                    messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=call["name"]))
                # A denied call never creates a new retry loop.
                if any(event["status"] == "denied" for _, _, event in pending):
                    break
            messages.append(HumanMessage(content=STOP_RETRIEVAL))
            response = await controller.invoke_model(self.model, messages, f"{self.name}:finalize")
            messages.append(response)
            return {"messages": messages, "retrieval": controller.trace()}
        finally:
            if token is not None:
                current_controller.reset(token)
