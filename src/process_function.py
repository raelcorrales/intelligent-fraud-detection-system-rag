import asyncio
import logging
from typing import Any, Optional

from common_framework.observability.tracing import trace_span
from common_framework.rag.vectorstore import InMemoryVectorStore

from src.transaction import Transaction
from src.fraud_detection_service.anomaly_detector import AnomalyDetector
from src.fraud_detection_service.embedding_rule_utils import (
    embed_with_metadata,
    load_and_embed_rules,
)
from src.fraud_detection_service.llm_explainer import LLMExplainer
from src.fraud_detection_service.rag_retriever import RAGRetriever

logger = logging.getLogger(__name__)

_default_anomaly_detector: Optional[AnomalyDetector] = None
_default_llm_explainer: Optional[LLMExplainer] = None


def get_or_create_components() -> tuple[AnomalyDetector, LLMExplainer]:
    """Reuse detector and explainer instances across requests."""
    global _default_anomaly_detector, _default_llm_explainer
    if _default_anomaly_detector is None:
        _default_anomaly_detector = AnomalyDetector()
    if _default_llm_explainer is None:
        _default_llm_explainer = LLMExplainer()
    return _default_anomaly_detector, _default_llm_explainer


async def process_transaction_async(
    transaction_data: dict[str, Any],
    vector_store: Optional[InMemoryVectorStore] = None,
    raw_rules: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Async orchestrator of the fraud detection & explainability pipeline:
    1. Parse & validate bank transaction domain object.
    2. Protect sensitive identifiers before embedding & text search.
    3. Evaluate anomaly status, exposing decision origin (LLM vs heuristics).
    4. Guard vector search compatibility, falling back to lexical or deterministic modes.
    5. Generate explanation and evaluate grounding (distinguishing grounded, ungrounded, and unevaluated).
    6. Ensure internal logs and returned strings sanitize sensitive data.
    """
    with trace_span("process_transaction") as span:
        try:
            transaction = Transaction(transaction_data)
        except Exception as exc:
            logger.error("Failed to validate transaction data: %s", exc)
            return {"error": f"Invalid transaction data: {exc}"}

        masked_tx_id = transaction.mask_identifier(transaction.TransactionID)
        masked_acc_id = transaction.mask_identifier(transaction.AccountID)
        span.attributes["transaction_id"] = masked_tx_id

        # Central cache access
        if vector_store is None or raw_rules is None:
            vector_store, raw_rules = await load_and_embed_rules()

        anomaly_detector, llm_explainer = get_or_create_components()
        rag_retriever = RAGRetriever(vector_store=vector_store, raw_rules=raw_rules)

        # Protected string representation for embeddings and retrieval (PII sanitized)
        protected_retrieval_str = transaction.to_retrieval_text(protect_sensitive=True)

        # STEP 1: Dense Vector Embedding with failure guard
        transaction_embedding: Optional[list[float]] = None
        query_provider_info: Optional[tuple[str, str]] = None
        embedding_shape: list[int] = []

        try:
            embeddings, emb_meta = await embed_with_metadata([protected_retrieval_str])
            if embeddings:
                transaction_embedding = embeddings[0]
                query_provider_info = (emb_meta["provider"], emb_meta["model"])
                embedding_shape = [len(transaction_embedding)]
        except Exception as exc:
            logger.warning("Query vectorization unavailable (%s). Degrading to lexical/deterministic search.", exc)

        # STEP 2: Anomaly Detection with origin reporting
        anomaly_result = await anomaly_detector.detect_anomaly(transaction)
        is_fraudulent = anomaly_result.is_fraudulent
        pii_redacted_count = anomaly_result.pii_redacted_count

        span.attributes["is_fraudulent"] = is_fraudulent
        span.attributes["pii_redacted_count"] = pii_redacted_count
        span.attributes["anomaly_source"] = anomaly_result.source

        return_data = transaction_data.copy()
        return_data.update({
            "is_fraudulent": is_fraudulent,
            "pii_redacted_count": pii_redacted_count,
            "transaction_details_str_for_llm": protected_retrieval_str,
            "transaction_embedding_shape": embedding_shape,
            "anomaly_detection_source": anomaly_result.source,
            "anomaly_decision_data": anomaly_result.decision_data,
        })

        if is_fraudulent:
            logger.warning(
                "🚨 Suspicious Transaction Detected: ID %s | Amount: $%.2f | Account: %s (Source: %s)",
                masked_tx_id,
                transaction.TransactionAmount,
                masked_acc_id,
                anomaly_result.source,
            )

            # STEP 3: RAG Retrieval (Dense + BM25 RRF or degraded lexical/deterministic)
            fraud_context = await rag_retriever.retrieve_context(
                transaction=transaction,
                transaction_embedding=transaction_embedding,
                query_provider_info=query_provider_info,
            )

            # STEP 4: Audit Explanation + Grounding Verification
            explanation_res = await llm_explainer.generate_explanation(
                protected_retrieval_str, fraud_context
            )

            return_data.update({
                "fraud_context": fraud_context.get("rule_descriptions", []),
                "detected_risk_level": fraud_context.get("risk_level", "HIGH"),
                "detected_rule_tags": fraud_context.get("tags", []),
                "mitigation_steps": fraud_context.get("mitigation_steps", []),
                "matched_rules_details": fraud_context.get("matched_rules_details", []),
                "retrieval_mode": fraud_context.get("retrieval_mode", "none"),
                "is_index_compatible": fraud_context.get("is_index_compatible", False),
                "explanation": explanation_res.explanation,
                "grounding_score": explanation_res.grounding_score,
                "is_grounded": explanation_res.is_grounded,
                "grounding_status": explanation_res.grounding_status,
            })
        else:
            logger.info("✅ Normal Transaction: ID %s", masked_tx_id)
            return_data.update({
                "fraud_context": None,
                "detected_risk_level": "NONE",
                "detected_rule_tags": [],
                "mitigation_steps": [],
                "matched_rules_details": [],
                "retrieval_mode": "none",
                "is_index_compatible": True,
                "explanation": "Transaction within normal behavioral parameters.",
                "grounding_score": None,
                "is_grounded": None,
                "grounding_status": "unevaluated",
            })

        return return_data


def process_transaction(
    transaction_data: dict[str, Any],
    vector_store: Optional[InMemoryVectorStore] = None,
    raw_rules: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Synchronous wrapper for CLI scripts, notebooks, and batch jobs."""
    return asyncio.run(
        process_transaction_async(
            transaction_data=transaction_data,
            vector_store=vector_store,
            raw_rules=raw_rules,
        )
    )
