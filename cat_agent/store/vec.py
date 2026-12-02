from __future__ import annotations

from typing import Any

from langchain_community.vectorstores import Neo4jVector
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from neo4j import Query

from cat_agent.agents.evidence import normalize_doi
from cat_agent.pipeline.retrieval_controller import current_controller


class VectorSearch:
    def __init__(
        self,
        embeddings: Embeddings,
        uri: str,
        username: str,
        password: str,
        index_name: str,
        database: str | None = None,
    ):
        self.index_name = index_name
        self.store = Neo4jVector.from_existing_index(
            embedding=embeddings,
            index_name=index_name,
            url=uri,
            username=username,
            password=password,
            database=database,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 50,
        filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=top_k, filter=filter)

    def resolve_source(self, doi: str) -> str | None:
        doi = normalize_doi(doi)
        if not doi:
            return None
        controller = current_controller.get()
        timeout = controller.transport("neo4j_source", 120) if controller else 120
        query = """
        MATCH (article:Article)
        WHERE article.doi IS NOT NULL AND article.title IS NOT NULL
        WITH article, toLower(trim(article.doi)) AS raw
        WITH article, reduce(value = raw, prefix IN
            ['https://doi.org/', 'http://doi.org/', 'https://dx.doi.org/', 'http://dx.doi.org/', 'doi:'] |
            CASE WHEN value STARTS WITH prefix THEN substring(value, size(prefix)) ELSE value END) AS stripped
        WHERE trim(stripped) IN $doi_forms
        RETURN DISTINCT article.title AS source
        """
        rows = self.store.query(Query(query, timeout=timeout), params={"doi_forms": [doi, doi.replace("/", "_", 1)]})
        titles = {row["source"] for row in rows if isinstance(row.get("source"), str) and row["source"].strip()}
        if not titles:
            return None
        # Keep the scans separate: a correlated EXISTS can scan Chunk for every Article
        # before applying DOI normalization, despite only one article being relevant.
        timeout = controller.transport("neo4j_source", 120) if controller else 120
        rows = self.store.query(Query("""
            MATCH (chunk:Chunk)
            WHERE chunk.source IN $sources
            RETURN DISTINCT chunk.source AS source
            LIMIT 2
            """, timeout=timeout), params={"sources": sorted(titles)})
        sources = {row["source"] for row in rows if row.get("source") in titles}
        return next(iter(sources)) if len(sources) == 1 else None
