import json
import logging
from pathlib import Path
from typing import Any, Optional

from common_framework.rag.embeddings import (
    BaseEmbeddingProvider,
    EmbeddingFactory,
    MockEmbeddingProvider,
)
from common_framework.rag.models import Document
from common_framework.rag.vectorstore import InMemoryVectorStore

from src.config import (
    ALLOW_MOCK_FALLBACK,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PROVIDER,
    FRAUD_RULES_PATH,
    IS_PRODUCTION,
)

logger = logging.getLogger(__name__)

FRAUD_RULES_COLLECTION = "fraud_rules"

_cached_store: Optional[InMemoryVectorStore] = None
_cached_raw_rules: Optional[list[dict[str, Any]]] = None
_cached_embedder: Optional[BaseEmbeddingProvider] = None


def get_provider_identity(provider: Optional[BaseEmbeddingProvider] = None) -> tuple[str, str, int]:
    """Return (provider_name, model_name, dimension) for a given provider or the active embedder."""
    active = provider or get_embedding_provider()
    if isinstance(active, MockEmbeddingProvider):
        return ("mock", f"mock-{active.dimension}", int(active.dimension))

    provider_name = getattr(active, "provider_name", "unknown")
    model_name = getattr(active, "model", getattr(active, "model_name", EMBEDDING_MODEL_NAME))
    dimension = getattr(active, "dimension", 768)
    return (str(provider_name), str(model_name), int(dimension))


def get_embedding_provider(
    model_name: str = EMBEDDING_MODEL_NAME,
    provider_name: Optional[str] = None,
    allow_mock_fallback: Optional[bool] = None,
) -> BaseEmbeddingProvider:
    """
    Create or return the cached embedding provider.
    Enforces that mock embeddings cannot be used as a silent fallback in production.
    """
    global _cached_embedder
    if _cached_embedder is not None:
        return _cached_embedder

    target_provider = provider_name or EMBEDDING_PROVIDER
    should_allow_mock = (
        allow_mock_fallback
        if allow_mock_fallback is not None
        else ALLOW_MOCK_FALLBACK
    )

    try:
        _cached_embedder = EmbeddingFactory.create(target_provider, model=model_name)
    except Exception as exc:
        if not should_allow_mock:
            logger.error(
                "Embedding provider '%s' failed and mock fallback is prohibited in production: %s",
                target_provider,
                exc,
            )
            raise RuntimeError(
                f"Embedding provider '{target_provider}' unavailable and mock fallback is disabled: {exc}"
            ) from exc

        logger.warning(
            "Embedding provider '%s' unavailable (%s). Falling back to MockEmbeddingProvider.",
            target_provider,
            exc,
        )
        _cached_embedder = MockEmbeddingProvider(dimension=768)

    return _cached_embedder


async def embed_with_metadata(
    texts: list[str],
    provider: Optional[BaseEmbeddingProvider] = None,
    allow_mock_fallback: Optional[bool] = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    """
    Generate dense embeddings and return metadata identifying the provider and model.
    Raises RuntimeError if provider fails and mock fallback is disabled.
    """
    should_allow_mock = (
        allow_mock_fallback
        if allow_mock_fallback is not None
        else ALLOW_MOCK_FALLBACK
    )

    active_provider = provider or get_embedding_provider(allow_mock_fallback=should_allow_mock)
    try:
        embeddings = await active_provider.embed_documents(texts)
        p_name, m_name, dim = get_provider_identity(active_provider)
        metadata = {
            "provider": p_name,
            "model": m_name,
            "dimension": dim,
            "is_mock": isinstance(active_provider, MockEmbeddingProvider),
        }
        return embeddings, metadata
    except Exception as exc:
        if not should_allow_mock:
            logger.error(
                "Embedding generation failed and mock fallback is prohibited in production: %s",
                exc,
            )
            raise RuntimeError(
                f"Embedding generation failed and mock fallback is prohibited: {exc}"
            ) from exc

        logger.warning(
            "Embedding provider unavailable (%s). Using deterministic MockEmbeddingProvider.",
            exc,
        )
        fallback = MockEmbeddingProvider(dimension=768)
        embeddings = await fallback.embed_documents(texts)
        metadata = {
            "provider": "mock",
            "model": f"mock-{fallback.dimension}",
            "dimension": fallback.dimension,
            "is_mock": True,
        }
        return embeddings, metadata


async def embed_with_fallback(
    texts: list[str],
    provider: Optional[BaseEmbeddingProvider] = None,
    allow_mock_fallback: Optional[bool] = None,
) -> list[list[float]]:
    """Generate dense embeddings via the active provider, respecting production mock guards."""
    embeddings, _ = await embed_with_metadata(
        texts=texts,
        provider=provider,
        allow_mock_fallback=allow_mock_fallback,
    )
    return embeddings


async def load_and_embed_rules(
    model_name: str = EMBEDDING_MODEL_NAME,
    rules_file_path: Optional[str] = None,
    force_reload: bool = False,
    allow_mock_fallback: Optional[bool] = None,
) -> tuple[InMemoryVectorStore, list[dict[str, Any]]]:
    """
    Load fraud rules from JSON, vectorize them into an InMemoryVectorStore
    with BM25 + dense indexing, attach index provider/model identity metadata,
    and cache as the single source of truth.
    """
    global _cached_store, _cached_raw_rules
    if _cached_store is not None and _cached_raw_rules is not None and not force_reload:
        return _cached_store, _cached_raw_rules

    path = Path(rules_file_path) if rules_file_path else FRAUD_RULES_PATH
    if not path.exists():
        logger.error("Fraud rules file not found at: %s", path)
        empty_store = InMemoryVectorStore()
        setattr(empty_store, "index_metadata", {
            "provider": "none",
            "model": "none",
            "dimension": 0,
            "rules_count": 0,
            "is_operational": False,
            "status": "missing_rules",
        })
        _cached_store = empty_store
        _cached_raw_rules = []
        return empty_store, []

    with open(path, "r", encoding="utf-8") as f:
        try:
            raw_rules = json.load(f)
        except Exception as exc:
            logger.error("Failed to parse rules JSON at %s: %s", path, exc)
            raw_rules = []

    if not isinstance(raw_rules, list) or len(raw_rules) == 0:
        logger.warning("Fraud rules dataset is empty at: %s", path)
        empty_store = InMemoryVectorStore()
        setattr(empty_store, "index_metadata", {
            "provider": "none",
            "model": "none",
            "dimension": 0,
            "rules_count": 0,
            "is_operational": False,
            "status": "empty_rules",
        })
        _cached_store = empty_store
        _cached_raw_rules = []
        return empty_store, []

    provider = get_embedding_provider(
        model_name=model_name,
        allow_mock_fallback=allow_mock_fallback,
    )
    docs: list[Document] = []
    texts: list[str] = []

    for rule in raw_rules:
        keywords_str = ", ".join(rule.get("keywords", []))
        tags_str = ", ".join(rule.get("tags", []))
        rule_text = (
            f"Rule: {rule.get('id', '')}. Description: {rule.get('description', '')}. "
            f"Keywords: {keywords_str}. Tags: {tags_str}."
        )
        texts.append(rule_text)
        docs.append(
            Document(
                id=rule["id"],
                content=rule_text,
                metadata={
                    "id": rule["id"],
                    "risk_level": rule.get("risk_level", "MEDIUM"),
                    "tags": rule.get("tags", []),
                    "mitigation_steps": rule.get("mitigation_steps", []),
                    "description": rule.get("description", ""),
                },
            )
        )

    embeddings, meta = await embed_with_metadata(
        texts,
        provider=provider,
        allow_mock_fallback=allow_mock_fallback,
    )
    for doc, emb in zip(docs, embeddings):
        doc.embedding = emb

    store = InMemoryVectorStore()
    await store.add_documents(docs, collection=FRAUD_RULES_COLLECTION)

    index_metadata = {
        "provider": meta["provider"],
        "model": meta["model"],
        "dimension": meta["dimension"],
        "rules_count": len(docs),
        "is_operational": True,
        "status": "operational",
    }
    setattr(store, "index_metadata", index_metadata)

    _cached_store = store
    _cached_raw_rules = raw_rules
    logger.info(
        "Indexed %d fraud rules into InMemoryVectorStore (provider=%s, model=%s).",
        len(docs),
        meta["provider"],
        meta["model"],
    )
    return store, raw_rules


def clear_rules_cache() -> None:
    """Clear all cached vector stores, raw rules, and embedder instances."""
    global _cached_store, _cached_raw_rules, _cached_embedder
    _cached_store = None
    _cached_raw_rules = None
    _cached_embedder = None
    logger.info("Cleared rule cache and embedding provider singleton.")


def get_rules_cache() -> tuple[Optional[InMemoryVectorStore], Optional[list[dict[str, Any]]]] :
    """Return currently cached store and raw rules without reloading."""
    global _cached_store, _cached_raw_rules
    return _cached_store, _cached_raw_rules


async def get_rule_index_status(rules_file_path: Optional[str] = None) -> dict[str, Any]:
    """Inspect and return current status and operational state of the fraud rule index."""
    global _cached_store, _cached_raw_rules
    if _cached_store is None or _cached_raw_rules is None:
        await load_and_embed_rules(rules_file_path=rules_file_path)

    meta = getattr(_cached_store, "index_metadata", {})
    rules_count = len(_cached_raw_rules) if _cached_raw_rules else 0
    is_operational = bool(meta.get("is_operational", False) and rules_count > 0)
    status_str = meta.get("status", "operational" if is_operational else "empty_rules")

    return {
        "is_operational": is_operational,
        "status": status_str,
        "rules_count": rules_count,
        "provider": meta.get("provider", "unknown"),
        "model": meta.get("model", "unknown"),
        "dimension": meta.get("dimension", 0),
    }
