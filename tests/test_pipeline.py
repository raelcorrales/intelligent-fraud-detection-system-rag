import json
import math
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from common_framework.rag.vectorstore import InMemoryVectorStore

from main_api import app
from src.fraud_detection_service.anomaly_detector import (
    AnomalyDecision,
    AnomalyDetector,
)
from src.fraud_detection_service.embedding_rule_utils import (
    FRAUD_RULES_COLLECTION,
    clear_rules_cache,
    embed_with_fallback,
    embed_with_metadata,
    get_rule_index_status,
    load_and_embed_rules,
)
from src.fraud_detection_service.llm_explainer import (
    AuditExplanationOutput,
    LLMExplainer,
)
from src.fraud_detection_service.rag_retriever import RAGRetriever
from src.process_function import process_transaction, process_transaction_async
from src.transaction import Transaction


@pytest.fixture
def sample_normal_transaction_data():
    return {
        "TransactionID": "TXN_NORM_001",
        "AccountID": "ACC_100",
        "TransactionAmount": 45.0,
        "TransactionDate": "2024-05-10 12:00:00",
        "TransactionType": "Debit",
        "Location": "New York",
        "DeviceID": "DEV_US_1",
        "IP Address": "192.168.1.10",
        "MerchantID": "MERCH_GROCERY",
        "Channel": "Online",
        "CustomerAge": 38,
        "CustomerOccupation": "Engineer",
        "TransactionDuration": 50,
        "LoginAttempts": 1,
        "AccountBalance": 5000.0,
        "PreviousTransactionDate": "2024-05-09 11:00:00",
    }


@pytest.fixture
def sample_fraud_transaction_data():
    return {
        "TransactionID": "TXN_FRAUD_001",
        "AccountID": "ACC_200",
        "TransactionAmount": 4200.0,
        "TransactionDate": "2024-05-10 03:15:00",
        "TransactionType": "Debit",
        "Location": "Unknown",
        "DeviceID": "DEV_UNKNOWN",
        "IP Address": "10.0.0.99",
        "MerchantID": "MERCH_JEWELRY",
        "Channel": "Online",
        "CustomerAge": 22,
        "CustomerOccupation": "Student",
        "TransactionDuration": 10,
        "LoginAttempts": 4,
        "AccountBalance": 4500.0,
        "PreviousTransactionDate": "2024-05-01 10:00:00",
    }


# ============================================================================
# P0 & P2: Transaction Model, Privacy, & Validation Unification
# ============================================================================

def test_transaction_model_and_privacy_masking(sample_normal_transaction_data):
    tx = Transaction(sample_normal_transaction_data)
    assert tx.TransactionID == "TXN_NORM_001"
    assert tx.TransactionAmount == 45.0
    assert tx.IPAddress == "192.168.1.10"

    # Protected representation for retrieval / embedding
    protected_repr = tx.to_string_for_embedding()
    assert "TXN_NORM_001" not in protected_repr
    assert "ACC_100" not in protected_repr
    assert "192.168.1.10" not in protected_repr
    # Retains necessary attributes for fraud rules
    assert "45.00" in protected_repr
    assert "Online" in protected_repr
    assert "Engineer" in protected_repr

    # Unprotected representation when explicitly requested
    unprotected = tx.to_string_for_embedding(protect_sensitive=False)
    assert "TXN_NORM_001" in unprotected
    assert "ACC_100" in unprotected


def test_transaction_validation_errors():
    # Negative transaction amount must be rejected by Pydantic validation
    with pytest.raises(ValidationError):
        Transaction({"TransactionAmount": -50.0})


# ============================================================================
# P0 & P2: Embedding Provider Identity, Mock Fallback Guard & Cache
# ============================================================================

@pytest.mark.asyncio
async def test_embedding_with_fallback_and_metadata():
    clear_rules_cache()
    embeddings, meta = await embed_with_metadata(
        ["Banking transaction vectorization test prompt"],
        allow_mock_fallback=True,
    )
    assert len(embeddings) == 1
    emb = embeddings[0]
    assert len(emb) > 0
    norm = math.sqrt(sum(x * x for x in emb))
    assert pytest.approx(norm, 0.01) == 1.0
    assert meta["provider"] in ["ollama", "mock"]
    assert "model" in meta


@pytest.mark.asyncio
async def test_prevent_silent_mock_fallback_when_disabled():
    clear_rules_cache()
    # When mock fallback is prohibited (production setting) and ollama is offline, raise RuntimeError
    with pytest.raises(RuntimeError) as exc_info:
        await embed_with_metadata(
            ["Vectorization attempt"],
            allow_mock_fallback=False,
        )
    assert "prohibited" in str(exc_info.value).lower() or "disabled" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_load_and_embed_rules_into_vector_store():
    clear_rules_cache()
    store, raw_rules = await load_and_embed_rules(allow_mock_fallback=True)
    assert isinstance(store, InMemoryVectorStore)
    assert len(raw_rules) > 0
    assert len(store._collections.get(FRAUD_RULES_COLLECTION, {})) == len(raw_rules)
    meta = getattr(store, "index_metadata", {})
    assert meta["is_operational"] is True
    assert meta["rules_count"] == len(raw_rules)


@pytest.mark.asyncio
async def test_detect_empty_or_missing_rules():
    clear_rules_cache()
    # 1. Non-existent file
    empty_store, rules = await load_and_embed_rules(
        rules_file_path="non_existent_rules_file.json",
        force_reload=True,
    )
    assert len(rules) == 0
    status_missing = await get_rule_index_status(rules_file_path="non_existent_rules_file.json")
    assert status_missing["is_operational"] is False
    assert status_missing["status"] == "missing_rules"

    # 2. Empty JSON file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([], f)
        temp_path = f.name

    clear_rules_cache()
    _, empty_rules = await load_and_embed_rules(rules_file_path=temp_path, force_reload=True)
    assert len(empty_rules) == 0
    status_empty = await get_rule_index_status(rules_file_path=temp_path)
    assert status_empty["is_operational"] is False
    assert status_empty["status"] == "empty_rules"


# ============================================================================
# P1: RAG Retriever Origins, Scores, & Incompatibility Degradation
# ============================================================================

@pytest.mark.asyncio
async def test_rag_retriever_hybrid_and_deterministic_origins(sample_fraud_transaction_data):
    clear_rules_cache()
    store, raw_rules = await load_and_embed_rules(allow_mock_fallback=True)
    retriever = RAGRetriever(vector_store=store, raw_rules=raw_rules)
    tx = Transaction(sample_fraud_transaction_data)
    tx_emb = (await embed_with_fallback([tx.to_string_for_embedding()], allow_mock_fallback=True))[0]

    context = await retriever.retrieve_context(tx, transaction_embedding=tx_emb)
    assert context["risk_level"] in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    assert context["retrieval_mode"] == "hybrid"
    assert context["is_index_compatible"] is True

    details = context["matched_rules_details"]
    assert len(details) > 0
    for r in details:
        assert "origin" in r
        if r["origin"] == "deterministic":
            assert r["similarity_score"] is None
        elif "retrieval" in r["origin"]:
            assert isinstance(r["similarity_score"], float)


@pytest.mark.asyncio
async def test_rag_retriever_degradation_on_incompatible_embedding(sample_fraud_transaction_data):
    clear_rules_cache()
    store, raw_rules = await load_and_embed_rules(allow_mock_fallback=True)
    retriever = RAGRetriever(vector_store=store, raw_rules=raw_rules)
    tx = Transaction(sample_fraud_transaction_data)

    # Incompatible query vector (different provider/model info)
    context = await retriever.retrieve_context(
        tx,
        transaction_embedding=[0.1] * 768,
        query_provider_info=("incompatible_provider", "other_model"),
    )
    assert context["is_index_compatible"] is False
    # Dense comparison was avoided, degraded to lexical BM25 search
    assert context["retrieval_mode"] in ["lexical", "deterministic"]


# ============================================================================
# P2: Anomaly Detector Classification Source & Decision Data
# ============================================================================

@pytest.mark.asyncio
async def test_anomaly_detector_sources(sample_normal_transaction_data, sample_fraud_transaction_data):
    # 1. Heuristic fallback when LLM fails
    mock_llm_fail = AsyncMock()
    mock_llm_fail.complete_structured.side_effect = ConnectionError("Ollama offline")
    detector_heuristic = AnomalyDetector(llm_client=mock_llm_fail)

    tx_fraud = Transaction(sample_fraud_transaction_data)
    res_heuristic = await detector_heuristic.detect_anomaly(tx_fraud)
    assert res_heuristic.is_fraudulent is True
    assert res_heuristic.source == "heuristic"
    assert "triggered_heuristics" in res_heuristic.decision_data

    # 2. LLM classification source
    mock_llm_ok = AsyncMock()
    mock_llm_ok.complete_structured.return_value = AnomalyDecision(
        is_fraudulent=False,
        confidence=0.99,
        rationale="Account behaves within baseline.",
    )
    detector_llm = AnomalyDetector(llm_client=mock_llm_ok)
    tx_norm = Transaction(sample_normal_transaction_data)
    res_llm = await detector_llm.detect_anomaly(tx_norm)
    assert res_llm.is_fraudulent is False
    assert res_llm.source == "llm"
    assert res_llm.decision_data["confidence"] == 0.99


# ============================================================================
# P1: Grounding States (Grounded, Ungrounded/Rejected, Unevaluated)
# ============================================================================

@pytest.mark.asyncio
async def test_llm_explainer_grounding_rejection_and_unevaluated():
    # 1. No rule evidence -> unevaluated
    explainer = LLMExplainer()
    res_no_rules = await explainer.generate_explanation("sanitized txn", {"rule_descriptions": []})
    assert res_no_rules.grounding_status == "unevaluated"
    assert res_no_rules.is_grounded is None
    assert "No rule evidence" in res_no_rules.explanation

    # 2. Hallucinated / Ungrounded -> explanation rejected and suppressed
    mock_hallucination_reject = MagicMock()
    mock_hallucination_reject.detect.return_value = MagicMock(
        is_grounded=False, overall_grounding_score=0.20
    )
    mock_llm = AsyncMock()
    mock_llm.complete_structured.return_value = AuditExplanationOutput(
        explanation="Hallucinated claim with no backing rules."
    )
    explainer_reject = LLMExplainer(
        llm_client=mock_llm,
        hallucination_detector=mock_hallucination_reject,
    )
    fraud_ctx = {
        "rule_descriptions": ["Rule 1: High amount"],
        "matched_rule_ids": ["RULE_001"],
        "risk_level": "HIGH",
    }
    res_reject = await explainer_reject.generate_explanation("sanitized txn", fraud_ctx)
    assert res_reject.grounding_status == "ungrounded"
    assert res_reject.is_grounded is False
    assert "Hallucinated claim" not in res_reject.explanation
    assert "Ungrounded explanation rejected" in res_reject.explanation


# ============================================================================
# P0 & P1: End-to-End Pipeline & Privacy Verification
# ============================================================================

@pytest.mark.asyncio
async def test_process_transaction_end_to_end_privacy_and_grounding(
    sample_fraud_transaction_data,
    sample_normal_transaction_data,
):
    clear_rules_cache()
    # Fast mock LLM for end-to-end pipeline test
    mock_llm = AsyncMock()
    mock_llm.complete_structured.side_effect = [
        AnomalyDecision(is_fraudulent=True, confidence=0.95, rationale="Suspicious patterns detected"),
        AuditExplanationOutput(explanation="Transaction flagged due to multiple failed login attempts and large balance percentage."),
    ]
    mock_detector = AnomalyDetector(llm_client=mock_llm)
    mock_explainer = LLMExplainer(llm_client=mock_llm)

    with patch("src.process_function.get_or_create_components", return_value=(mock_detector, mock_explainer)):
        result_fraud = await process_transaction_async(sample_fraud_transaction_data)
        assert result_fraud["is_fraudulent"] is True
        assert result_fraud["detected_risk_level"] in ["CRITICAL", "HIGH", "MEDIUM"]
        assert result_fraud["grounding_status"] in ["grounded", "ungrounded"]
        assert result_fraud["retrieval_mode"] in ["hybrid", "lexical", "deterministic"]

        # Verify sensitive identifiers are protected in internal strings
        llm_text = result_fraud["transaction_details_str_for_llm"]
        assert "TXN_FRAUD_001" not in llm_text
        assert "ACC_200" not in llm_text
        assert "10.0.0.99" not in llm_text

        # Normal transaction must not default to is_grounded=True
        mock_llm_norm = AsyncMock()
        mock_llm_norm.complete_structured.return_value = AnomalyDecision(
            is_fraudulent=False, confidence=0.99, rationale="Normal"
        )
        detector_norm = AnomalyDetector(llm_client=mock_llm_norm)
        with patch("src.process_function.get_or_create_components", return_value=(detector_norm, mock_explainer)):
            result_normal = await process_transaction_async(sample_normal_transaction_data)
            assert result_normal["is_fraudulent"] is False
            assert result_normal["detected_risk_level"] == "NONE"
            assert result_normal["is_grounded"] is None
            assert result_normal["grounding_status"] == "unevaluated"


def test_sync_wrapper(sample_normal_transaction_data):
    clear_rules_cache()
    mock_llm = AsyncMock()
    mock_llm.complete_structured.return_value = AnomalyDecision(
        is_fraudulent=False, confidence=0.99, rationale="Normal"
    )
    detector = AnomalyDetector(llm_client=mock_llm)
    explainer = LLMExplainer(llm_client=mock_llm)
    with patch("src.process_function.get_or_create_components", return_value=(detector, explainer)):
        result = process_transaction(sample_normal_transaction_data)
        assert result["is_fraudulent"] is False
        assert result["grounding_status"] == "unevaluated"


# ============================================================================
# P1 & P2: FastAPI Endpoints Contract & Status Checks
# ============================================================================

def test_fastapi_endpoints_contract(sample_normal_transaction_data, sample_fraud_transaction_data):
    clear_rules_cache()
    client = TestClient(app)

    # 1. Health check reports operational state
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    health_json = resp_health.json()
    assert health_json["status"] == "healthy"
    assert health_json["is_operational"] is True
    assert health_json["rules_cached"] > 0

    # 2. Normal transaction: is_grounded is None, grounding_status is unevaluated
    mock_llm = AsyncMock()
    mock_llm.complete_structured.return_value = AnomalyDecision(
        is_fraudulent=False, confidence=0.99, rationale="Normal"
    )
    detector = AnomalyDetector(llm_client=mock_llm)
    explainer = LLMExplainer(llm_client=mock_llm)

    with patch("src.process_function.get_or_create_components", return_value=(detector, explainer)):
        resp_norm = client.post("/process-transaction/", json=sample_normal_transaction_data)
        assert resp_norm.status_code == 200
        json_norm = resp_norm.json()
        assert json_norm["is_fraudulent"] is False
        assert json_norm["is_grounded"] is None
        assert json_norm["grounding_status"] == "unevaluated"

    # 3. Fraud transaction: provides origin and does not use artificial 0.85 for deterministic
    mock_llm_fraud = AsyncMock()
    mock_llm_fraud.complete_structured.side_effect = [
        AnomalyDecision(is_fraudulent=True, confidence=0.98, rationale="High amount anomaly"),
        AuditExplanationOutput(explanation="High value purchase with failed logins."),
    ]
    detector_fraud = AnomalyDetector(llm_client=mock_llm_fraud)
    with patch("src.process_function.get_or_create_components", return_value=(detector_fraud, explainer)):
        resp_fraud = client.post("/process-transaction/", json=sample_fraud_transaction_data)
        assert resp_fraud.status_code == 200
        json_fraud = resp_fraud.json()
        assert json_fraud["is_fraudulent"] is True
        assert json_fraud["grounding_status"] in ["grounded", "ungrounded"]
        for rule in json_fraud["matched_rules_details"]:
            if rule["origin"] == "deterministic":
                assert rule["similarity_score"] is None

    # 4. Input validation: negative amount rejected
    invalid_data = sample_normal_transaction_data.copy()
    invalid_data["TransactionAmount"] = -100.0
    resp_bad = client.post("/process-transaction/", json=invalid_data)
    assert resp_bad.status_code == 422


@pytest.mark.asyncio
async def test_pipeline_logging_privacy(caplog, sample_fraud_transaction_data):
    import logging
    clear_rules_cache()
    mock_llm = AsyncMock()
    mock_llm.complete_structured.side_effect = [
        AnomalyDecision(is_fraudulent=True, confidence=0.95, rationale="Anomaly detected"),
        AuditExplanationOutput(explanation="Flagged due to rules"),
    ]
    mock_detector = AnomalyDetector(llm_client=mock_llm)
    mock_explainer = LLMExplainer(llm_client=mock_llm)

    sample_sensitive = sample_fraud_transaction_data.copy()
    sample_sensitive["TransactionID"] = "TXN_SUPER_SECRET_123"
    sample_sensitive["AccountID"] = "ACC_SUPER_SECRET_456"
    sample_sensitive["IP Address"] = "198.51.100.77"

    with caplog.at_level(logging.INFO):
        with patch("src.process_function.get_or_create_components", return_value=(mock_detector, mock_explainer)):
            await process_transaction_async(sample_sensitive)

    log_records = caplog.text
    assert "TXN_SUPER_SECRET_123" not in log_records
    assert "ACC_SUPER_SECRET_456" not in log_records
    assert "198.51.100.77" not in log_records
    assert "TXN***" in log_records
    assert "ACC***" in log_records


def test_fastapi_health_degraded_when_empty_rules():
    client = TestClient(app)
    with patch(
        "main_api.get_rule_index_status",
        return_value={
            "is_operational": False,
            "status": "empty_rules",
            "rules_count": 0,
            "provider": "none",
            "model": "none",
            "dimension": 0,
        },
    ):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["is_operational"] is False
        assert data["rules_cached"] == 0


@pytest.mark.asyncio
async def test_cache_synchronization_across_modules():
    clear_rules_cache()
    store1, rules1 = await load_and_embed_rules(allow_mock_fallback=True)
    status1 = await get_rule_index_status()
    assert status1["is_operational"] is True
    assert status1["rules_count"] == len(rules1)

    clear_rules_cache()
    from src.fraud_detection_service.embedding_rule_utils import get_rules_cache
    cached_store, cached_rules = get_rules_cache()
    assert cached_store is None
    assert cached_rules is None

