import logging
from typing import Any, Optional

from common_framework.rag.vectorstore import InMemoryVectorStore

from src.config import RAG_TOP_K_RULES
from src.fraud_detection_service.embedding_rule_utils import FRAUD_RULES_COLLECTION

logger = logging.getLogger(__name__)

RISK_LEVEL_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}


class RAGRetriever:
    """
    Hybrid RAG retriever for financial fraud rules powered by common_framework.
    Combines dense cosine similarity + sparse BM25 via Reciprocal Rank Fusion (RRF)
    with structured domain heuristic checks for grounded auditability.
    """

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        raw_rules: list[dict[str, Any]],
        top_k: int = RAG_TOP_K_RULES,
    ) -> None:
        self.vector_store = vector_store
        self.raw_rules = raw_rules
        self.top_k = top_k

    async def retrieve_context(
        self,
        transaction: Any,
        transaction_embedding: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        """Retrieve relevant fraud rules using Hybrid Search (Dense + BM25 RRF) and domain triggers."""
        tx_str = transaction.to_string_for_embedding()
        matched_by_id: dict[str, dict[str, Any]] = {}

        # 1. Hybrid Search (Dense Cosine + Sparse BM25 fused via RRF)
        if transaction_embedding:
            results = await self.vector_store.hybrid_search(
                query_text=tx_str,
                query_embedding=transaction_embedding,
                top_k=self.top_k,
                collection=FRAUD_RULES_COLLECTION,
            )
            for res in results:
                meta = res.document.metadata
                rid = meta.get("id", res.document.id)
                matched_by_id[rid] = {
                    "id": rid,
                    "risk_level": meta.get("risk_level", "MEDIUM"),
                    "tags": meta.get("tags", []),
                    "mitigation_steps": meta.get("mitigation_steps", []),
                    "description": meta.get("description", res.document.content),
                    "similarity_score": round(float(res.score), 4),
                }

        # 2. Structured Financial Domain Rules (Deterministic Audit Grounding)
        amt = getattr(transaction, "TransactionAmount", 0.0)
        bal = getattr(transaction, "AccountBalance", 0.0)
        logins = getattr(transaction, "LoginAttempts", 0)
        device = getattr(transaction, "DeviceID", "").lower()

        for rule in self.raw_rules:
            rid = rule.get("id", "")
            triggered = (
                (rid == "RULE_006_LARGE_PERCENTAGE_OF_ACCOUNT_BALANCE" and bal > 0 and (amt / bal) > 0.70)
                or (rid == "RULE_003_MULTIPLE_FAILED_LOGIN_ATTEMPTS" and logins >= 3)
                or (rid == "RULE_001_HIGH_VALUE_UNUSUAL_CATEGORY" and amt >= 2000)
                or (rid == "RULE_005_UNUSUAL_DEVICE_OR_CHANNEL" and "unknown" in device)
            )
            if triggered and rid not in matched_by_id:
                matched_by_id[rid] = {
                    "id": rid,
                    "risk_level": rule.get("risk_level", "HIGH"),
                    "tags": rule.get("tags", []),
                    "mitigation_steps": rule.get("mitigation_steps", []),
                    "description": rule.get("description", ""),
                    "similarity_score": 0.85,
                }

        matched_rules = list(matched_by_id.values())
        if matched_rules:
            max_rule = max(matched_rules, key=lambda r: RISK_LEVEL_ORDER.get(r.get("risk_level", "LOW"), 1))
            return {
                "matched_rule_ids": [r["id"] for r in matched_rules],
                "risk_level": max_rule.get("risk_level", "HIGH"),
                "tags": list({tag for r in matched_rules for tag in r.get("tags", [])}),
                "rule_descriptions": [r["description"] for r in matched_rules],
                "mitigation_steps": list({step for r in matched_rules for step in r.get("mitigation_steps", [])}),
                "matched_rules_details": [
                    {
                        "id": r["id"],
                        "risk_level": r.get("risk_level"),
                        "similarity_score": r.get("similarity_score", 0.0),
                        "description": r.get("description"),
                    }
                    for r in matched_rules
                ],
                "explanation_base": f"Hybrid RAG and domain activation of {len(matched_rules)} risk rule(s).",
            }

        return {
            "matched_rule_ids": [],
            "risk_level": "HIGH",
            "tags": ["anomalous-behavior", "risk-mitigation"],
            "rule_descriptions": ["Atypical transactional pattern relative to account or demographic profile."],
            "mitigation_steps": ["Place transaction on manual review and enforce MFA verification."],
            "matched_rules_details": [],
            "explanation_base": "Anomaly detected without direct rule matching.",
        }
