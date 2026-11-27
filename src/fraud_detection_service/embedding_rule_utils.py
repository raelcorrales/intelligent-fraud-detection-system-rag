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

from src.config import EMBEDDING_MODEL_NAME, FRAUD_RULES_PATH

logger = logging.getLogger(__name__)

FRAUD_RULES_COLLECTION = "fraud_rules"

_cached_store: Optional[InMemoryVectorStore] = None
_cached_raw_rules: Optional[list[dict[str, Any]]] = None
_cached_embedder: Optional[BaseEmbeddingProvider] = None


def get_embedding_provider(model_name: str = EMBEDDING_MODEL_NAME) -> BaseEmbeddingProvider:
    """Create or return the cached embedding provider (Ollama with Mock fallback)."""
    global _cached_embedder
    if _cached_embedder is None:
        try:
            _cached_embedder = EmbeddingFactory.create("ollama", model=model_name)
        except Exception as exc:
            logger.warning("Falling back to MockEmbeddingProvider: %s", exc)
            _cached_embedder = MockEmbeddingProvider(dimension=768)
    return _cached_embedder


async def embed_with_fallback(
    texts: list[str],
    provider: Optional[BaseEmbeddingProvider] = None,
) -> list[list[float]]:
    """Generate dense embeddings via the active provider, falling back to deterministic vectors if offline."""
    active_provider = provider or get_embedding_provider()
    try:
        return await active_provider.embed_documents(texts)
    except Exception as exc:
        logger.warning("Embedding provider unavailable (%s). Using deterministic MockEmbeddingProvider.", exc)
        fallback = MockEmbeddingProvider(dimension=768)
        return await fallback.embed_documents(texts)


async def load_and_embed_rules(
    model_name: str = EMBEDDING_MODEL_NAME,
    rules_file_path: Optional[str] = None,
    force_reload: bool = False,
) -> tuple[InMemoryVectorStore, list[dict[str, Any]]]:
    """
    Load fraud rules from JSON, vectorize them into an InMemoryVectorStore
    with BM25 + dense indexing, and cache in memory.
    """
    global _cached_store, _cached_raw_rules
    if _cached_store is not None and _cached_raw_rules is not None and not force_reload:
        return _cached_store, _cached_raw_rules

    path = Path(rules_file_path) if rules_file_path else FRAUD_RULES_PATH
    if not path.exists():
        logger.error("Fraud rules file not found at: %s", path)
        return InMemoryVectorStore(), []

    with open(path, "r", encoding="utf-8") as f:
        raw_rules: list[dict[str, Any]] = json.load(f)

    provider = get_embedding_provider(model_name=model_name)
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

    embeddings = await embed_with_fallback(texts, provider=provider)
    for doc, emb in zip(docs, embeddings):
        doc.embedding = emb

    store = InMemoryVectorStore()
    await store.add_documents(docs, collection=FRAUD_RULES_COLLECTION)

    _cached_store = store
    _cached_raw_rules = raw_rules
    logger.info("Indexed %d fraud rules into InMemoryVectorStore (dense + BM25).", len(docs))
    return store, raw_rules
