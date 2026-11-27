import logging
from typing import Any, Optional
from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from common_framework.api.app import create_app
from common_framework.rag.vectorstore import InMemoryVectorStore

from src.__version__ import __version__
from src.config import EMBEDDING_MODEL_NAME, FRAUD_RULES_PATH, LLM_MODEL_NAME
from src.fraud_detection_service.embedding_rule_utils import load_and_embed_rules
from src.process_function import process_transaction_async

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app via common_framework (CORS, exception handlers, /healthz, /readyz, /metrics)
app = create_app(
    title="FraudAI Detection & Explainability API",
    description="Intelligent financial fraud detection system powered by Hybrid RAG (common_framework) and local LLM explainability.",
    version=__version__,
    include_metrics=True,
)

_vector_store: Optional[InMemoryVectorStore] = None
_raw_rules: Optional[list[dict[str, Any]]] = None


async def _ensure_rules_loaded() -> tuple[InMemoryVectorStore, list[dict[str, Any]]]:
    """Lazily initialize and cache the hybrid vector store for fraud rules."""
    global _vector_store, _raw_rules
    if _vector_store is None or _raw_rules is None:
        _vector_store, _raw_rules = await load_and_embed_rules(rules_file_path=str(FRAUD_RULES_PATH))
    return _vector_store, _raw_rules


class TransactionSchema(BaseModel):
    """Input validation schema for incoming banking transactions."""

    model_config = ConfigDict(populate_by_name=True)

    TransactionID: str = Field(..., examples=["TXN10293"])
    AccountID: str = Field(..., examples=["ACC9821"])
    TransactionAmount: float = Field(..., ge=0.0, examples=[2450.50])
    TransactionDate: str = Field(..., examples=["2024-05-12 14:35:00"])
    TransactionType: str = Field(..., examples=["Debit"])
    Location: str = Field(default="N/A", examples=["New York"])
    DeviceID: str = Field(default="N/A", examples=["DEV_048"])
    IPAddress: str = Field(default="N/A", alias="IP Address", examples=["192.168.1.45"])
    MerchantID: str = Field(default="N/A", examples=["MERCH_003"])
    Channel: str = Field(default="Online", examples=["Online"])
    CustomerAge: int = Field(default=35, ge=0, examples=[32])
    CustomerOccupation: str = Field(default="Engineer", examples=["Engineer"])
    TransactionDuration: int = Field(default=30, ge=0, examples=[12])
    LoginAttempts: int = Field(default=1, ge=0, examples=[3])
    AccountBalance: float = Field(default=0.0, ge=0.0, examples=[1200.00])
    PreviousTransactionDate: Optional[str] = Field(default="N/A", examples=["2024-05-11 10:00:00"])


class RuleDetail(BaseModel):
    id: str
    risk_level: Optional[str] = None
    similarity_score: Optional[float] = None
    description: Optional[str] = None


class FraudAnalysisResponse(BaseModel):
    """Structured, auditable fraud assessment response with grounding metrics."""

    TransactionID: str
    TransactionAmount: float
    is_fraudulent: bool
    detected_risk_level: str
    detected_rule_tags: list[str]
    mitigation_steps: list[str]
    explanation: str
    grounding_score: float = Field(default=1.0, ge=0.0, le=1.0)
    is_grounded: bool = True
    pii_redacted_count: int = 0
    matched_rules_details: Optional[list[RuleDetail]] = None
    transaction_embedding_shape: Optional[list[int]] = None


@app.get("/", tags=["General"])
def root() -> dict[str, Any]:
    return {
        "service": "FraudAI Detection API",
        "version": __version__,
        "status": "ready",
        "models": {
            "embedding": EMBEDDING_MODEL_NAME,
            "llm": LLM_MODEL_NAME,
        },
        "docs_url": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, Any]:
    _, raw_rules = await _ensure_rules_loaded()
    return {
        "status": "healthy",
        "rules_cached": len(raw_rules),
    }


@app.post(
    "/process-transaction/",
    response_model=FraudAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Fraud Inference"],
)
async def process_single_transaction(transaction_in: TransactionSchema) -> FraudAnalysisResponse:
    """
    Process an individual banking transaction through the async Hybrid RAG + LLM pipeline.
    Returns risk classification, triggered semantic rules, PII redaction count, and groundedness score.
    """
    vector_store, raw_rules = await _ensure_rules_loaded()
    data_dict = transaction_in.model_dump(by_alias=True)
    result = await process_transaction_async(
        transaction_data=data_dict,
        vector_store=vector_store,
        raw_rules=raw_rules,
    )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result["error"],
        )

    return FraudAnalysisResponse(
        TransactionID=result.get("TransactionID", transaction_in.TransactionID),
        TransactionAmount=float(result.get("TransactionAmount", transaction_in.TransactionAmount)),
        is_fraudulent=bool(result.get("is_fraudulent", False)),
        detected_risk_level=result.get("detected_risk_level", "NONE"),
        detected_rule_tags=result.get("detected_rule_tags", []),
        mitigation_steps=result.get("mitigation_steps", []),
        explanation=result.get("explanation", "No explanation available."),
        grounding_score=float(result.get("grounding_score", 1.0)),
        is_grounded=bool(result.get("is_grounded", True)),
        pii_redacted_count=int(result.get("pii_redacted_count", 0)),
        matched_rules_details=[RuleDetail(**r) for r in result.get("matched_rules_details", [])],
        transaction_embedding_shape=result.get("transaction_embedding_shape", []),
    )
