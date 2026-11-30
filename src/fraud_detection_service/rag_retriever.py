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
    Combines dense cosine similarity + sparse BM25 with structured domain heuristic checks.
    Enforces compatibility guards, differentiates retrieval origins, and eliminates
    artificial similarity scores for deterministic activations.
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

    def check_index_compatibility(
        self,
        transaction_embedding: Optional[list[float]],
        query_provider_info: Optional[tuple[str, str]] = None,
    ) -> tuple[bool, str]:
        """
        Verify if the query vector is compatible with the stored index.
        Returns (is_compatible, reason).
        """
        if transaction_embedding is None or len(transaction_embedding) == 0:
            return False, "No query embedding provided"

        meta = getattr(self.vector_store, "index_metadata", {})
        if not meta.get("is_operational", True) or meta.get("rules_count", 1) == 0:
            return False, "Rule index is not operational or empty"

        index_dim = meta.get("dimension")
        if index_dim and len(transaction_embedding) != index_dim:
            return False, f"Dimension mismatch: query ({len(transaction_embedding)}) vs index ({index_dim})"

        if query_provider_info:
            query_prov, query_model = query_provider_info
            idx_prov = meta.get("provider")
            idx_model = meta.get("model")
            if idx_prov and idx_prov != "unknown" and query_prov != idx_prov:
                return False, f"Provider mismatch: query ({query_prov}) vs index ({idx_prov})"
            if idx_model and idx_model != "unknown" and query_model != idx_model:
                return False, f"Model mismatch: query ({query_model}) vs index ({idx_model})"

        return True, "Compatible"

    async def retrieve_context(
        self,
        transaction: Any,
        transaction_embedding: Optional[list[float]] = None,
        query_provider_info: Optional[tuple[str, str]] = None,
    ) -> dict[str, Any]:
        """Retrieve relevant fraud rules using verified search and domain triggers."""
        tx_str = (
            transaction.to_retrieval_text(protect_sensitive=True)
            if hasattr(transaction, "to_retrieval_text")
            else transaction.to_string_for_embedding()
        )
        matched_by_id: dict[str, dict[str, Any]] = {}

        if not self.raw_rules:
            logger.warning("No fraud rules loaded in retriever.")
            return {
                "matched_rule_ids": [],
                "risk_level": "NONE",
                "tags": [],
                "rule_descriptions": [],
                "mitigation_steps": ["Knowledge base is empty. Rule-based evaluation cannot be performed."],
                "matched_rules_details": [],
                "retrieval_mode": "none",
                "is_index_compatible": False,
                "explanation_base": "No fraud rules available in the knowledge base.",
            }

        is_compatible, compat_reason = self.check_index_compatibility(
            transaction_embedding=transaction_embedding,
            query_provider_info=query_provider_info,
        )

        retrieval_mode = "none"

        # 1. Vector / Lexical Search
        if is_compatible and transaction_embedding is not None:
            retrieval_mode = "hybrid"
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
                    "origin": "retrieval",
                }
        else:
            # Dense search avoided. Attempt sparse BM25 lexical search if available.
            bm25_indexes = getattr(self.vector_store, "_bm25_indexes", {})
            bm25_idx = bm25_indexes.get(FRAUD_RULES_COLLECTION)
            meta = getattr(self.vector_store, "index_metadata", {})
            if bm25_idx is not None and meta.get("is_operational", True) and meta.get("rules_count", 0) > 0:
                logger.info(
                    "Dense search avoided (%s). Executing BM25 lexical search.",
                    compat_reason,
                )
                sparse_results = bm25_idx.search(
                    query=tx_str,
                    top_k=self.top_k,
                )
                if sparse_results:
                    retrieval_mode = "lexical"
                    for res in sparse_results:
                        doc = res.document
                        if doc is not None:
                            d_meta = doc.metadata
                            rid = d_meta.get("id", doc.id)
                            matched_by_id[rid] = {
                                "id": rid,
                                "risk_level": d_meta.get("risk_level", "MEDIUM"),
                                "tags": d_meta.get("tags", []),
                                "mitigation_steps": d_meta.get("mitigation_steps", []),
                                "description": d_meta.get("description", doc.content),
                                "similarity_score": round(float(res.score), 4),
                                "origin": "retrieval_lexical",
                            }
            else:
                logger.info(
                    "Dense and lexical search unavailable (%s). Relying on deterministic rules.",
                    compat_reason,
                )
                retrieval_mode = "deterministic"

        # 2. Structured Financial Domain Rules (Deterministic Audit Grounding)
        amt = getattr(transaction, "TransactionAmount", 0.0)
        bal = getattr(transaction, "AccountBalance", 0.0)
        logins = getattr(transaction, "LoginAttempts", 0)
        device = str(getattr(transaction, "DeviceID", "")).lower()

        for rule in self.raw_rules:
            rid = rule.get("id", "")
            triggered = (
                (rid == "RULE_006_LARGE_PERCENTAGE_OF_ACCOUNT_BALANCE" and bal > 0 and (amt / bal) > 0.70)
                or (rid == "RULE_003_MULTIPLE_FAILED_LOGIN_ATTEMPTS" and logins >= 3)
                or (rid == "RULE_001_HIGH_VALUE_UNUSUAL_CATEGORY" and amt >= 2000)
                or (rid == "RULE_005_UNUSUAL_DEVICE_OR_CHANNEL" and "unknown" in device)
            )
            if triggered:
                if rid in matched_by_id:
                    matched_by_id[rid]["origin"] = "retrieval_and_deterministic"
                else:
                    matched_by_id[rid] = {
                        "id": rid,
                        "risk_level": rule.get("risk_level", "HIGH"),
                        "tags": rule.get("tags", []),
                        "mitigation_steps": rule.get("mitigation_steps", []),
                        "description": rule.get("description", ""),
                        "similarity_score": None,  # No artificial score for deterministic matches
                        "origin": "deterministic",
                    }
                    if retrieval_mode == "none":
                        retrieval_mode = "deterministic"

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
                        "similarity_score": r.get("similarity_score"),
                        "origin": r.get("origin", "retrieval"),
                        "description": r.get("description"),
                    }
                    for r in matched_rules
                ],
                "retrieval_mode": retrieval_mode,
                "is_index_compatible": is_compatible,
                "explanation_base": f"{retrieval_mode.capitalize()} activation of {len(matched_rules)} risk rule(s).",
            }

        return {
            "matched_rule_ids": [],
            "risk_level": "NONE",
            "tags": [],
            "rule_descriptions": [],
            "mitigation_steps": [],
            "matched_rules_details": [],
            "retrieval_mode": retrieval_mode,
            "is_index_compatible": is_compatible,
            "explanation_base": "No rules activated by search or deterministic heuristics.",
        }
