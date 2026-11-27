import asyncio
import logging
from typing import Any, Optional

from common_framework.observability.tracing import trace_span
from common_framework.rag.vectorstore import InMemoryVectorStore

from src.transaction import Transaction
from src.fraud_detection_service.anomaly_detector import AnomalyDetector
from src.fraud_detection_service.embedding_rule_utils import (
    embed_with_fallback,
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
    2. Vectorize transaction text (Ollama embeddings with Mock fallback).
    3. Classify anomaly (PIISanitizer + Structured LLM Output + Heuristic fallback).
    4. Retrieve fraud rules via Hybrid Search (Dense + BM25 RRF).
    5. Generate explanation & verify groundedness via HallucinationDetector.
    """
    with trace_span("process_transaction") as span:
        try:
            transaction = Transaction(transaction_data)
        except Exception as exc:
            logger.error("Failed to parse transaction data: %s", exc)
            return {"error": f"Invalid transaction data: {exc}"}

        span.attributes["transaction_id"] = transaction.TransactionID

        if vector_store is None or raw_rules is None:
            vector_store, raw_rules = await load_and_embed_rules()

        anomaly_detector, llm_explainer = get_or_create_components()
        rag_retriever = RAGRetriever(vector_store=vector_store, raw_rules=raw_rules)

        transaction_details_str = transaction.to_string_for_embedding()

        # STEP 1: Dense Vector Embedding
        embeddings = await embed_with_fallback([transaction_details_str])
        transaction_embedding = embeddings[0]

        # STEP 2: Anomaly Detection (PII-sanitized)
        is_fraudulent, pii_redacted_count = await anomaly_detector.predict_fraud(transaction)
        span.attributes["is_fraudulent"] = is_fraudulent
        span.attributes["pii_redacted_count"] = pii_redacted_count

        return_data = transaction_data.copy()
        return_data.update({
            "is_fraudulent": is_fraudulent,
            "pii_redacted_count": pii_redacted_count,
            "transaction_details_str_for_llm": transaction_details_str,
            "transaction_embedding_shape": [len(transaction_embedding)],
        })

        if is_fraudulent:
            logger.warning(
                "🚨 Suspicious Transaction Detected: ID %s | Amount: $%.2f | Account: %s",
                transaction.TransactionID,
                transaction.TransactionAmount,
                transaction.AccountID,
            )

            # STEP 3: Hybrid RAG Retrieval (Dense + BM25 RRF)
            fraud_context = await rag_retriever.retrieve_context(
                transaction=transaction,
                transaction_embedding=transaction_embedding,
            )

            # STEP 4: Audit Explanation + Hallucination Detection
            explanation, hallucination_report = await llm_explainer.generate_explanation(
                transaction_details_str, fraud_context
            )

            return_data.update({
                "fraud_context": fraud_context.get("rule_descriptions", []),
                "detected_risk_level": fraud_context.get("risk_level", "HIGH"),
                "detected_rule_tags": fraud_context.get("tags", []),
                "mitigation_steps": fraud_context.get("mitigation_steps", []),
                "matched_rules_details": fraud_context.get("matched_rules_details", []),
                "explanation": explanation,
                "grounding_score": hallucination_report.overall_grounding_score,
                "is_grounded": hallucination_report.is_grounded,
            })
        else:
            logger.info("✅ Normal Transaction: ID %s", transaction.TransactionID)
            return_data.update({
                "fraud_context": None,
                "detected_risk_level": "NONE",
                "detected_rule_tags": [],
                "mitigation_steps": [],
                "matched_rules_details": [],
                "explanation": "Transaction within normal behavioral parameters.",
                "grounding_score": 1.0,
                "is_grounded": True,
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("\n--- Executing Suspicious Transaction Inference Demo ---")
    sample_transaction = {
        "TransactionID": "DEMO_TXN_001",
        "AccountID": "ACC_DEMO_99",
        "TransactionAmount": 3800.0,
        "TransactionDate": "2024-06-15 02:30:00",
        "TransactionType": "Debit",
        "Location": "Unknown",
        "DeviceID": "DEV_UNKNOWN",
        "IP Address": "10.0.0.12",
        "MerchantID": "MERCH_ELECTRONICS",
        "Channel": "Online",
        "CustomerAge": 21,
        "CustomerOccupation": "Student",
        "TransactionDuration": 15,
        "LoginAttempts": 4,
        "AccountBalance": 4000.0,
        "PreviousTransactionDate": "2024-06-14 10:00:00",
    }
    result = process_transaction(sample_transaction)
    print("\nAnalysis Result:")
    print(f"- Is Fraudulent: {result['is_fraudulent']}")
    print(f"- Detected Risk Level: {result['detected_risk_level']}")
    print(f"- PII Entities Redacted: {result['pii_redacted_count']}")
    print(f"- Grounding Score: {result['grounding_score']} (Grounded: {result['is_grounded']})")
    print(f"- Rule Tags: {result['detected_rule_tags']}")
    print(f"- Mitigation Steps: {result['mitigation_steps']}")
    print(f"- Technical Explanation: {result['explanation']}")
