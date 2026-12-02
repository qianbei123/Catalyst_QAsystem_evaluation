from __future__ import annotations

import json
import urllib.request

from langchain_core.embeddings import Embeddings

from config import load_embedding_config
from cat_agent.pipeline.retrieval_controller import current_controller


class EmbeddingClient(Embeddings):
    def __init__(self, url: str | None = None, model: str | None = None, timeout: float = 120):
        if url is None or model is None:
            cfg = load_embedding_config()
            url = url or cfg["url"]
            model = model or cfg["model"]
        self.url = url
        self.model = model
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        controller = current_controller.get()
        timeout = controller.transport("embedding", self.timeout) if controller else self.timeout
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode())
        vectors: list[list[float] | None] = [None] * len(texts)
        for item in payload["data"]:
            vectors[item["index"]] = item["embedding"]
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
