import tomllib
from pathlib import Path
from typing import Any


def _load_toml() -> dict[str, Any]:
    config_path = Path(__file__).with_name("config.toml")
    with config_path.open("rb") as source:
        return tomllib.load(source)


def load_model_names() -> list[str]:
    models = _load_toml().get("models")
    if not isinstance(models, dict):
        raise TypeError("config.toml must define [models.<name>] sections")
    return sorted(models)


def load_config(model: str = "chat") -> dict[str, Any]:
    values = _load_toml()
    models = values.get("models")
    if not isinstance(models, dict):
        raise TypeError("config.toml must define [models.<name>] sections")
    selected = models.get(model)
    if not isinstance(selected, dict):
        available = ", ".join(sorted(models))
        raise KeyError(f"Unknown model config {model!r}; available: {available}")
    return selected


def load_neo4j_config() -> dict[str, Any]:
    neo4j = _load_toml().get("neo4j")
    if not isinstance(neo4j, dict):
        raise TypeError("config.toml must define [neo4j]")
    return neo4j


def load_embedding_config() -> dict[str, Any]:
    embedding = _load_toml().get("embedding")
    if not isinstance(embedding, dict):
        raise TypeError("config.toml must define [embedding]")
    return embedding


def load_rerank_config() -> dict[str, Any]:
    rerank = _load_toml().get("rerank")
    if not isinstance(rerank, dict):
        raise TypeError("config.toml must define [rerank]")
    return rerank


def load_bm25_config() -> dict[str, Any]:
    bm25 = _load_toml().get("bm25")
    if not isinstance(bm25, dict):
        raise TypeError("config.toml must define [bm25]")
    return bm25
