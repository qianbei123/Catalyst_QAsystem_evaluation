from __future__ import annotations

import json
import os
import re

from langchain_core.messages import HumanMessage

from cat_agent.agents.evidence import json_text, normalize_doi
from cat_agent.prompt.control import BEST_EFFORT, COVERAGE, DISCOVERY_ANSWER, EVIDENCE_ANSWER, VERIFY

CITATION = re.compile(r"\[(E-[A-Za-z0-9_-]+)\]")


def parse_object(text) -> dict:
    if not isinstance(text, str):
        raise ValueError("Expected a JSON text response")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    data = json.loads(match.group()) if match else None
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


class AnswerVerifier:
    def __init__(self, model):
        self.model = model

    def actions(self, raw, controller, allowed_points: set[str]) -> list[dict]:
        actions = []
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict) or item.get("route") not in ("cat_lit", "cat_kg"):
                continue
            query, reason, source = item.get("query"), item.get("reason"), item.get("source", "")
            point_ids = item.get("point_ids", [])
            if not isinstance(point_ids, list):
                continue
            point_ids = [p for p in point_ids if isinstance(p, str) and p in allowed_points]
            if not point_ids or not isinstance(query, str) or not query.strip() or not isinstance(reason, str) or not reason.strip():
                continue
            if item["route"] == "cat_kg":
                graph_points = {p["id"] for p in controller.spec["required_points"]
                                if p.get("evidence_need") in ("structured_reaction", "both")}
                point_ids = [p for p in point_ids if p in graph_points]
                if not point_ids:
                    controller.decisions.append({"purpose": "action_rejected", "reason": "no_structured_reaction_need", "action": item})
                    continue
            if not isinstance(source, str):
                controller.decisions.append({"purpose": "action_rejected", "reason": "invalid_source", "action": item})
                continue
            if source:
                if item["route"] != "cat_lit":
                    controller.decisions.append({"purpose": "action_rejected", "reason": "source_requires_literature", "action": item})
                    continue
                if source not in controller.ledger.sources():
                    doi = normalize_doi(source)
                    if not doi or doi not in controller.ledger.known_dois():
                        controller.decisions.append({"purpose": "action_rejected", "reason": "unknown_source", "action": item})
                        continue
                    if source != doi:
                        controller.decisions.append({"purpose": "source_normalized", "original_source": source, "source": doi})
                    source = doi
            actions.append({"route": item["route"], "query": query.strip(), "point_ids": point_ids,
                            "source": source, "reason": reason})
        return actions[:2]

    async def coverage(self, query: str, controller, previous: dict | None = None) -> dict:
        try:
            response = await controller.invoke_model(self.model, [HumanMessage(content=COVERAGE.format(
                query=query, spec=json_text(controller.spec), evidence=controller.ledger.context()))], "coverage")
            raw = parse_object(response.content)
            controller.decisions.append({"purpose": "coverage_raw", "response": raw})
            raw_points = raw.get("points", [])
            mapping = {item["id"]: item for item in raw_points
                       if isinstance(item, dict) and isinstance(item.get("id"), str)} if isinstance(raw_points, list) else {}
            if not mapping:
                raise ValueError("Coverage response contains no valid points")
        except Exception as exc:
            raw, mapping = {}, {}
            error = f"{type(exc).__name__}: {exc}"
            controller.decisions.append({"purpose": "coverage_validation", "error": error})
            if previous is not None:
                result = {**previous, "actions": [], "check_error": error, "reused_previous": True}
                controller.decisions.append({"purpose": "coverage_result", **result})
                return result
        points = []
        usable = controller.ledger.usable_ids()
        for required in controller.spec["required_points"]:
            item = mapping.get(required["id"], {})
            ids = item.get("evidence_ids", [])
            ids = [eid for eid in ids if isinstance(eid, str) and eid in usable] if isinstance(ids, list) else []
            raw_quotes = item.get("quotes", [])
            quotes = []
            for quote in raw_quotes if isinstance(raw_quotes, list) else []:
                if not isinstance(quote, dict):
                    continue
                eid, text = quote.get("evidence_id"), quote.get("text")
                if isinstance(eid, str) and eid in ids and isinstance(text, str) and text.strip():
                    original = controller.ledger.records[eid]["content"]
                    # PDF thin spaces/newlines must not erase otherwise exact evidence.
                    match = re.search(r"\s+".join(re.escape(part) for part in text.split()), original)
                    if match:
                        quotes.append({"evidence_id": eid, "text": match.group()})
                    else:
                        controller.decisions.append({"purpose": "quote_rejected", "point_id": required["id"],
                                                     "evidence_id": eid, "text": text, "reason": "not_in_original"})
            cited = {q["evidence_id"] for q in quotes}
            ids = [eid for eid in ids if eid in cited]
            status = item.get("status", "missing")
            if status not in ("covered", "partial", "missing", "conflict") or not ids:
                status = "missing"
            points.append({"id": required["id"], "text": required["text"], "status": status,
                           "evidence_ids": ids, "quotes": quotes,
                           "evidence_type": str(item.get("evidence_type", "unknown")),
                           "applicability": str(item.get("applicability", "")),
                           "reason": str(item.get("reason", "No validated supporting quote"))})
        missing = {p["id"] for p in points if p["status"] != "covered"}
        result = {"points": points, "actions": self.actions(raw.get("actions"), controller, missing)}
        controller.decisions.append({"purpose": "coverage_result", **result})
        return result

    async def compose(self, query: str, controller, coverage: dict, issues=None) -> str:
        template = DISCOVERY_ANSWER if os.environ.get("CAT_DISCOVERY") else EVIDENCE_ANSWER
        response = await controller.invoke_model(self.model, [HumanMessage(content=template.format(
            query=query, spec=json_text(controller.spec), evidence=controller.ledger.context(include_leads=False),
            coverage=json_text(self.answer_coverage(coverage)), issues=json_text(issues or [])))], "evidence_synthesis")
        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError("Empty answer")
        answer = response.content.strip()
        controller.decisions.append({"purpose": "answer_draft", "answer": answer})
        return answer

    def answer_coverage(self, coverage: dict) -> dict:
        # Failed matches are useful for retrieval auditing, not answer generation.
        return {"points": [{**point, "quotes": [], "evidence_ids": []}
                           if point["status"] == "missing" else point
                           for point in coverage.get("points", [])]}

    def citation_issues(self, answer: str, controller) -> list[str]:
        ids = set(CITATION.findall(answer))
        usable = controller.ledger.usable_ids()
        invalid = ids - usable
        issues = [f"Unknown or rejected evidence citation: {eid}" for eid in sorted(invalid)]
        if usable and not ids:
            issues.append("Answer has no traceable evidence citation; verify whether it makes unsupported claims")
        if re.search(r"\[\d+(?:[,， -]\d+)*\](?![A-Za-z0-9])", answer):
            issues.append("Use supplied E evidence IDs, not untraceable numeric citations")
        return issues

    async def verify(self, query: str, answer: str, controller, coverage: dict) -> dict:
        issues = self.citation_issues(answer, controller)
        try:
            response = await controller.invoke_model(self.model, [HumanMessage(content=VERIFY.format(
                query=query, spec=json_text(controller.spec), evidence=controller.ledger.context(include_leads=False),
                coverage=json_text(self.answer_coverage(coverage)), answer=answer))], "answer_verification")
            raw = parse_object(response.content)
            model_issues = raw.get("issues", [])
            if not isinstance(model_issues, list):
                raise ValueError("Verifier issues must be a list")
            issues.extend(str(value) for value in model_issues if value)
            passed = raw.get("passed") is True and not issues
            if not passed and not issues:
                issues.append("Verifier did not approve the candidate answer")
            actions = self.actions(raw.get("actions"), controller,
                                   {p["id"] for p in controller.spec["required_points"]})
            if passed:
                actions = []
        except Exception as exc:
            passed, actions = False, []
            issues.append(f"Verification unavailable: {type(exc).__name__}: {exc}")
        result = {"passed": passed, "issues": issues, "actions": actions}
        controller.decisions.append({"purpose": "verification_result", **result})
        return result

    async def fallback(self, query: str, controller, coverage: dict, drafts: list[str], issues: list[str]) -> str:
        drafts = [draft for draft in drafts if isinstance(draft, str) and draft.strip()]
        try:
            response = await controller.invoke_model(self.model, [HumanMessage(content=BEST_EFFORT.format(
                query=query, spec=json_text(controller.spec), evidence=controller.ledger.context(),
                coverage=json_text(coverage), drafts=json_text(drafts), issues=json_text(issues)))], "best_effort_answer")
            if not isinstance(response.content, str) or not response.content.strip():
                raise ValueError("Empty best-effort answer")
            answer = response.content.strip()
            controller.decisions.append({"purpose": "best_effort_result", "mode": "generated",
                                         "answer": answer, "citation_issues": self.citation_issues(answer, controller)})
        except Exception as exc:
            controller.decisions.append({"purpose": "best_effort_result", "mode": "retained_draft" if drafts else "failed",
                                         "error": f"{type(exc).__name__}: {exc}"})
            if not drafts:
                raise RuntimeError("Final answer generation failed and no model draft is available") from exc
            answer = drafts[0]
        return "This is a best-effort answer that has not passed full verification. Inferences and estimates should not be treated as established findings.\n\n" + answer

    def render_citations(self, answer: str, controller) -> str:
        sources: dict[str, int] = {}

        def replace(match):
            record = controller.ledger.records.get(match.group(1))
            if not record or not record["usable"]:
                return ""
            source = record["source"]
            number = sources.setdefault(source, len(sources) + 1)
            return f"[{number}]"

        rendered = CITATION.sub(replace, answer)
        if sources:
            rendered += "\n\nSources:\n" + "\n".join(f"[{number}] {source}" for source, number in sources.items())
        return rendered
