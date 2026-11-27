import math
import pytest
from fastapi.testclient import TestClient

from common_framework.rag.vectorstore import InMemoryVectorStore

from src.transaction import Transaction
from src.fraud_detection_service.embedding_rule_utils import (
    FRAUD_RULES_COLLECTION,
    embed_with_fallback,
    load_and_embed_rules,
)
from src.fraud_detection_service.rag_retriever import RAGRetriever
from src.fraud_detection_service.anomaly_detector import AnomalyDetector
from src.process_function import process_transaction, process_transaction_async
from main_api import app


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


def test_transaction_model(sample_normal_transaction_data):
    tx = Transaction(sample_normal_transaction_data)
    assert tx.TransactionID == "TXN_NORM_001"
    assert tx.TransactionAmount == 45.0
    text_repr = tx.to_string_for_embedding()
    assert "TXN_NORM_001" in text_repr
    assert "ACC_100" in text_repr


@pytest.mark.asyncio
async def test_embedding_with_fallback():
    embeddings = await embed_with_fallback(["Banking transaction vectorization test prompt"])
    assert len(embeddings) == 1
    emb = embeddings[0]
    assert len(emb) > 0
    norm = math.sqrt(sum(x * x for x in emb))
    assert pytest.approx(norm, 0.01) == 1.0


@pytest.mark.asyncio
async def test_load_and_embed_rules_into_vector_store():
    store, raw_rules = await load_and_embed_rules()
    assert isinstance(store, InMemoryVectorStore)
    assert len(raw_rules) > 0
    assert len(store._collections.get(FRAUD_RULES_COLLECTION, {})) == len(raw_rules)


@pytest.mark.asyncio
async def test_rag_retriever_hybrid_search(sample_fraud_transaction_data):
    store, raw_rules = await load_and_embed_rules()
    retriever = RAGRetriever(vector_store=store, raw_rules=raw_rules)
    tx = Transaction(sample_fraud_transaction_data)
    tx_emb = (await embed_with_fallback([tx.to_string_for_embedding()]))[0]

    context = await retriever.retrieve_context(tx, transaction_embedding=tx_emb)
    assert context["risk_level"] in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    assert len(context["matched_rule_ids"]) > 0
    assert len(context["rule_descriptions"]) > 0


@pytest.mark.asyncio
async def test_anomaly_detector_with_pii_sanitization(sample_normal_transaction_data, sample_fraud_transaction_data):
    detector = AnomalyDetector()

    tx_norm = Transaction(sample_normal_transaction_data)
    is_fraud_normal, redacted_norm = await detector.predict_fraud(tx_norm)
    assert is_fraud_normal is False
    assert redacted_norm >= 1  # IPv4 address redacted by PIISanitizer

    tx_fraud = Transaction(sample_fraud_transaction_data)
    is_fraud_suspicious, redacted_fraud = await detector.predict_fraud(tx_fraud)
    assert is_fraud_suspicious is True
    assert redacted_fraud >= 1


@pytest.mark.asyncio
async def test_process_transaction_end_to_end_with_grounding(sample_fraud_transaction_data, sample_normal_transaction_data):
    result_fraud = await process_transaction_async(sample_fraud_transaction_data)
    assert result_fraud["is_fraudulent"] is True
    assert result_fraud["detected_risk_level"] in ["CRITICAL", "HIGH", "MEDIUM"]
    assert result_fraud["pii_redacted_count"] >= 1
    assert result_fraud["grounding_score"] >= 0.60
    assert result_fraud["is_grounded"] is True
    assert len(result_fraud["explanation"]) > 0

    result_normal = await process_transaction_async(sample_normal_transaction_data)
    assert result_normal["is_fraudulent"] is False
    assert result_normal["detected_risk_level"] == "NONE"
    assert result_normal["is_grounded"] is True


def test_sync_wrapper(sample_normal_transaction_data):
    result = process_transaction(sample_normal_transaction_data)
    assert result["is_fraudulent"] is False


def test_fastapi_endpoints(sample_normal_transaction_data, sample_fraud_transaction_data):
    client = TestClient(app)

    # 1. Root, Health & Framework Health/Metrics
    resp_root = client.get("/")
    assert resp_root.status_code == 200
    assert resp_root.json()["service"] == "FraudAI Detection API"

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "healthy"

    assert client.get("/healthz").status_code == 200
    assert client.get("/metrics").status_code == 200

    # 2. Normal POST inference
    resp_norm = client.post("/process-transaction/", json=sample_normal_transaction_data)
    assert resp_norm.status_code == 200
    json_norm = resp_norm.json()
    assert json_norm["is_fraudulent"] is False
    assert json_norm["detected_risk_level"] == "NONE"
    assert json_norm["pii_redacted_count"] >= 1

    # 3. Fraud POST inference
    resp_fraud = client.post("/process-transaction/", json=sample_fraud_transaction_data)
    assert resp_fraud.status_code == 200
    json_fraud = resp_fraud.json()
    assert json_fraud["is_fraudulent"] is True
    assert json_fraud["is_grounded"] is True
    assert json_fraud["grounding_score"] >= 0.60
    assert len(json_fraud["explanation"]) > 0
