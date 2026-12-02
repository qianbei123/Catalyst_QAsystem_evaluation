from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def normalize_doi(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", value.strip(), flags=re.I)
    match = re.fullmatch(r"(10\.\d{4,9})[/_]([^\s]+)", value)
    return f"{match[1]}/{match[2]}".casefold() if match else ""


class EvidenceLedger:
    def __init__(self):
        self.records: dict[str, dict] = {}

    def add(self, content: str, metadata: dict, *, kind: str, call_id: str,
            stage: str, score: float | None = None, extraction: str | None = None,
            status: str = "candidate", reason: str = "") -> str:
        # Source + content is also stable when dense and BM25 disagree on chunk IDs.
        source = str(metadata.get("source") or "Unknown source")
        digest = hashlib.sha256((source + "\n" + content).encode()).hexdigest()[:20]
        evidence_id = f"E-{digest}"
        record = self.records.setdefault(evidence_id, {
            "id": evidence_id, "kind": kind, "source": source,
            "content": content, "metadata": dict(metadata), "occurrences": [],
            "extractions": [], "usable": False,
        })
        record["metadata"].update({k: v for k, v in metadata.items() if v is not None and v != ""})
        record["occurrences"].append({
            "call_id": call_id, "stage": stage, "score": score,
            "status": status, "reason": reason,
        })
        if extraction and extraction not in record["extractions"]:
            record["extractions"].append(extraction)
        if status == "accepted":
            record["usable"] = True
        return evidence_id

    def usable_ids(self) -> set[str]:
        return {key for key, item in self.records.items() if item["usable"]}

    def sources(self) -> set[str]:
        return {item["source"] for item in self.records.values()
                if item["kind"] == "literature" and item["source"] != "Unknown source"}

    def known_dois(self) -> set[str]:
        dois = set()
        for item in self.records.values():
            if item["kind"] != "graph" or not item["usable"]:
                continue
            pending = [item["metadata"]]
            try:
                pending.append(json.loads(item["content"]))
            except (TypeError, ValueError):
                pass
            while pending:
                value = pending.pop()
                if isinstance(value, list):
                    pending.extend(value)
                elif isinstance(value, dict):
                    for key, field in value.items():
                        if key.casefold() == "doi":
                            doi = normalize_doi(field)
                            if doi:
                                dois.add(doi)
                        elif isinstance(field, (dict, list)):
                            pending.append(field)
        return dois

    def documents(self) -> list[dict]:
        return json.loads(json_text([{"content": item["content"], "source": item["source"],
                 "score": item["occurrences"][-1]["score"] or 0.0,
                 "evidence_id": item["id"], "metadata": item["metadata"]}
                for item in self.records.values()
                if item["usable"] and item["kind"] == "literature"]))

    def context(self, max_chars: int = 120_000, *, allowed_ids: set[str] | None = None,
                include_leads: bool = True) -> str:
        items = []
        used = 0
        for item in self.records.values():
            if not item["usable"] or allowed_ids is not None and item["id"] not in allowed_ids:
                continue
            view = {key: item[key] for key in
                    ("id", "kind", "source", "content", "metadata", "extractions")}
            size = len(json_text(view))
            if used + size > max_chars:
                continue  # Never truncate a quote halfway and present it as complete.
            items.append(view)
            used += size
        leads = []
        for item in self.records.values():
            if not include_leads:
                break
            if item["usable"] or item["source"] == "Unknown source":
                continue
            # Retain clues from failed extraction without silently promoting them to evidence.
            if not any(hit["stage"] in ("extract", "within_paper") for hit in item["occurrences"]):
                continue
            lead = {"source": item["source"], "content": item["content"],
                    "eligible_for_citation": False, "filter_results": item["occurrences"]}
            size = len(json_text(lead))
            if used + size <= max_chars and len(leads) < 20:
                leads.append(lead)
                used += size
        eligible = self.usable_ids() if allowed_ids is None else self.usable_ids() & allowed_ids
        return json_text({"evidence": items, "retrieval_leads": leads,
                          "omitted_count": len(eligible) - len(items)})
