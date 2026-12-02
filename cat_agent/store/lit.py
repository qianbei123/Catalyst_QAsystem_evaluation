from __future__ import annotations

import asyncio
import json
import time
import urllib.request

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from cat_agent.prompt import EXTRACT
from cat_agent.agents.evidence import json_text, normalize_doi
from cat_agent.pipeline.retrieval_controller import current_controller, current_call
from cat_agent.store.embed import EmbeddingClient
from cat_agent.store.vec import VectorSearch
from config import load_bm25_config, load_neo4j_config, load_rerank_config

DENSE_K = 20
BM25_K = 20
FUSE_K = 10
RERANK_K = 10
PAPER_K = 5
RRF_K = 60
OPINION_K = 20
OPINION_RERANK_K = 3


def paper_index() -> VectorSearch:
    neo = load_neo4j_config()
    return VectorSearch(
        EmbeddingClient(),
        neo["uri"],
        neo["username"],
        neo["password"],
        "paper",
        neo["database"],
    )


def abstract_index() -> VectorSearch:
    neo = load_neo4j_config()
    return VectorSearch(
        EmbeddingClient(),
        neo["uri"],
        neo["username"],
        neo["password"],
        "abstract",
        neo["database"],
    )


def bm25_search(query: str, k: int = BM25_K, timeout: float = 120) -> list[tuple[Document, float]]:
    cfg = load_bm25_config()
    body = json.dumps({"query": query, "k": k}).encode()
    request = urllib.request.Request(
        cfg["url"],
        data=body,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            controller = current_controller.get()
            request_timeout = controller.transport("bm25", timeout) if controller else timeout
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                payload = json.loads(response.read().decode())
            break
        except ConnectionResetError:
            if attempt == 2:
                raise
            time.sleep(0.5 * 2**attempt)
    docs = []
    for item in payload["results"]:
        docs.append(
            (
                Document(
                    page_content=item["text"],
                    metadata={
                        "source": item.get("title") or "Unknown source",
                        "chunkId": item.get("chunkId", ""),
                        "chunkSeqId": item.get("chunkSeqId", 0),
                        "type": item.get("type", ""),
                    },
                ),
                float(item["score"]),
            )
        )
    return docs


def rerank(query: str, docs: list[tuple[Document, float]], k: int, timeout: float = 120) -> list[tuple[Document, float]]:
    unique: dict[str, tuple[Document, float]] = {}
    for doc, score in docs:
        current = unique.get(doc.page_content)
        if current is None or current[1] < score:
            unique[doc.page_content] = (doc, score)
    ordered = list(unique.values())
    if not ordered:
        return []
    cfg = load_rerank_config()
    body = json.dumps(
        {
            "model": cfg["model"],
            "query": query,
            "documents": [doc.page_content for doc, _ in ordered],
            "top_n": k,
        }
    ).encode()
    request = urllib.request.Request(
        cfg["url"],
        data=body,
        headers={"Content-Type": "application/json"},
    )
    controller = current_controller.get()
    request_timeout = controller.transport("rerank", timeout) if controller else timeout
    with urllib.request.urlopen(request, timeout=request_timeout) as response:
        payload = json.loads(response.read().decode())
    ranked = []
    for item in payload["results"]:
        doc, _ = ordered[item["index"]]
        ranked.append((doc, float(item["relevance_score"])))
    return ranked[:k]


def rrf(
    bm25_docs: list[tuple[Document, float]],
    dense_docs: list[tuple[Document, float]],
    k: int = RRF_K,
) -> list[tuple[Document, float]]:
    scores: dict[str, float] = {}
    mapping: dict[str, Document] = {}
    for rank, (doc, _) in enumerate(bm25_docs):
        scores[doc.page_content] = scores.get(doc.page_content, 0.0) + 1 / (k + rank + 1)
        mapping[doc.page_content] = doc
    for rank, (doc, _) in enumerate(dense_docs):
        scores[doc.page_content] = scores.get(doc.page_content, 0.0) + 1 / (k + rank + 1)
        mapping[doc.page_content] = doc
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    return [(mapping[text], scores[text]) for text in ranked]


def format_hits(docs: list[tuple[Document, float]], max_chars: int | None = 800) -> str:
    blocks = []
    for index, (doc, _) in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown source")
        blocks.append(f"Document {index}:\n{doc.page_content[:max_chars]}\n(Source: {source})")
    return "\n\n".join(blocks)


def raw_passages(docs: list[tuple[Document, float]], stage: str):
    controller = current_controller.get()
    passages = []
    for doc, score in docs:
        item = {"content": doc.page_content, "source": doc.metadata.get("source", "Unknown source"),
                "metadata": dict(doc.metadata), "score": score}
        if controller:
            item["evidence_id"] = controller.ledger.add(
                doc.page_content, doc.metadata, kind="literature", call_id=current_call.get(),
                stage=stage, score=score, status="accepted")
        passages.append(item)
    return json_text({"passages": passages}), docs


async def extract(model, query: str, docs: list[tuple[Document, float]]):
    async def one(doc: Document, score: float):
        controller = current_controller.get()
        messages = [HumanMessage(content=EXTRACT.format(query=query, document=doc.page_content))]
        try:
            response = (await controller.invoke_model(model, messages, "extract") if controller
                        else await model.ainvoke(messages))
        except Exception as exc:
            if controller is None:
                raise
            controller.ledger.add(doc.page_content, doc.metadata, kind="literature",
                                  call_id=current_call.get(), stage="extract", score=score,
                                  status="rejected", reason=f"extraction_error: {type(exc).__name__}: {exc}")
            return None
        content = response.content
        text = content if isinstance(content, str) else str(content)
        rejected = not text.strip() or text.strip().lower() == "unknown"
        if controller:
            controller.ledger.add(doc.page_content, doc.metadata, kind="literature",
                                  call_id=current_call.get(), stage="extract", score=score,
                                  extraction=None if rejected else text.strip(),
                                  status="rejected" if rejected else "accepted",
                                  reason="extractor_unknown_or_empty" if rejected else "")
        if rejected:
            return None
        return text.strip(), doc, score

    found = [item for item in await asyncio.gather(*(one(doc, score) for doc, score in docs)) if item]
    if not found:
        return "No relevant information found in the retrieved documents.", None
    blocks = []
    pairs = []
    for index, (text, doc, score) in enumerate(found, start=1):
        source = doc.metadata.get("source", "Unknown source")
        blocks.append(f"Document {index}:\n{text}\n(Source: {source})")
        pairs.append((doc, score))
    return "\n\n".join(blocks), pairs


def naive_retriever(top_k: int = 3):
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    paper = paper_index()

    async def retrieve(query: str) -> list[tuple[Document, float]]:
        dense, sparse = await asyncio.gather(
            asyncio.to_thread(paper.retrieve, query, DENSE_K),
            asyncio.to_thread(bm25_search, query, BM25_K),
        )
        return rrf(sparse, dense)[:top_k]

    return retrieve


def simple_retriever(top_k: int = 3):
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    paper = paper_index()

    async def retrieve(query: str) -> list[tuple[Document, float]]:
        return await asyncio.to_thread(paper.retrieve, query, top_k)

    return retrieve


def factual_retriever(top_k: int = RERANK_K, *, record_evidence: bool = False):
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    paper = paper_index()

    async def retrieve(query: str) -> list[tuple[Document, float]]:
        dense, sparse = await asyncio.gather(
            asyncio.to_thread(paper.retrieve, query, DENSE_K),
            asyncio.to_thread(bm25_search, query, BM25_K),
        )
        fused = rrf(sparse, dense)[:FUSE_K]
        if record_evidence:
            record_hits(dense, "dense")
            record_hits(sparse, "bm25")
            fused_texts = {doc.page_content for doc, _ in fused}
            record_hits([(doc, score) for doc, score in rrf(sparse, dense)
                         if doc.page_content not in fused_texts], "rrf", "rejected", "outside_fuse_top_k")
            record_hits(fused, "rrf")
        ranked = await asyncio.to_thread(rerank, query, fused, top_k)
        if record_evidence:
            ranked_texts = {doc.page_content for doc, _ in ranked}
            record_hits([(doc, score) for doc, score in fused if doc.page_content not in ranked_texts],
                        "rerank", "rejected", "outside_rerank_top_k")
            record_hits(ranked, "rerank")
        return ranked

    return retrieve


def record_hits(docs, stage: str, status: str = "candidate", reason: str = ""):
    controller = current_controller.get()
    if controller:
        for doc, score in docs:
            controller.ledger.add(doc.page_content, doc.metadata, kind="literature",
                                  call_id=current_call.get(), stage=stage, score=score,
                                  status=status, reason=reason)


def literature(model, *, include_paper: bool = False, extract_passages: bool = True):
    retrieve = factual_retriever(record_evidence=True)
    abstract = abstract_index()
    paper = paper_index() if include_paper else None

    async def factual(query: str):
        ranked = await retrieve(query)
        if not extract_passages:
            return raw_passages(ranked, "raw_passages")
        return await extract(model, query, ranked)

    async def opinion(query: str) -> str:
        dense = await asyncio.to_thread(abstract.retrieve, query, OPINION_K)
        record_hits(dense, "abstract_dense")
        ranked = await asyncio.to_thread(rerank, query, dense, OPINION_RERANK_K)
        selected = {doc.page_content for doc, _ in ranked}
        record_hits([(doc, score) for doc, score in dense if doc.page_content not in selected],
                    "abstract_rerank", "rejected", "outside_rerank_top_k")
        record_hits(ranked, "abstract_rerank", "accepted")
        return format_hits(ranked, max_chars=800 if extract_passages else None)

    async def within_paper(query: str, source: str):
        controller = current_controller.get()
        if not controller:
            raise ValueError("Cannot expand an unidentified paper")
        if source not in controller.ledger.sources():
            doi = normalize_doi(source)
            if not doi or doi not in controller.ledger.known_dois():
                raise ValueError("Cannot expand an unidentified paper")
            try:
                resolved = await asyncio.to_thread(paper.resolve_source, doi)
            except TimeoutError:
                raise
            except Exception as exc:
                controller.decisions.append({"purpose": "source_resolution_error", "doi": doi,
                                             "error_type": type(exc).__name__})
                resolved = None
            if not resolved:
                controller.decisions.append({"purpose": "source_fallback", "doi": doi,
                                             "reason": "no_unique_indexed_paper", "mode": "general_search"})
                text, docs = await factual(f"{query}\nSource lead DOI: {doi}")
                return ("The DOI could not be mapped to one indexed paper. These are general-search "
                        "candidates; check their actual sources and applicability.\n" + text), docs
            controller.decisions.append({"purpose": "source_resolved", "doi": doi, "source": resolved})
            source = resolved
        # Existing Neo4j metadata filtering; no assumed chunk adjacency/schema.
        docs = await asyncio.to_thread(paper.retrieve, query, PAPER_K, {"source": {"$eq": source}})
        docs = [(doc, score) for doc, score in docs if doc.metadata.get("source") == source]
        record_hits(docs, "within_paper")
        if not extract_passages:
            return raw_passages(docs, "within_paper_raw")
        return await extract(model, query, docs)

    if include_paper:
        return factual, opinion, within_paper
    return factual, opinion
