import logging
from typing import Any, Optional
from fastapi import HTTPException, status
from pydantic import BaseModel, Field

from common_framework.api.app import create_app

from src.__version__ import __version__
from src.config import EMBEDDING_MODEL_NAME, LLM_MODEL_NAME
from src.fraud_detection_service.embedding_rule_utils import (
    get_rule_index_status,
    load_and_embed_rules,
)
from src.process_function import process_transaction_async
from src.transaction import Transaction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app via common_framework (CORS, exception handlers, /healthz, /readyz, /metrics)
app = create_app(
    title="FraudAI Detection & Explainability API",
    description="Intelligent financial fraud detection system powered by Hybrid RAG (common_framework) and local LLM explainability.",
    version=__version__,
    include_metrics=True,
)

# Public alias to maintain schema consistency across API and internal domain models
TransactionSchema = Transaction


class RuleDetail(BaseModel):
    """Detailed audit information for an individual activated fraud rule."""

    id: str
    risk_level: Optional[str] = None
    similarity_score: Optional[float] = None
    origin: Optional[str] = None
    description: Optional[str] = None


class FraudAnalysisResponse(BaseModel):
    """
    Structured, auditable fraud assessment response with explicit grounding metrics.
    Differentiates between grounded, ungrounded (rejected), and unevaluated explanations.
    """

    TransactionID: str
    TransactionAmount: float
    is_fraudulent: bool
    detected_risk_level: str
    detected_rule_tags: list[str]
    mitigation_steps: list[str]
    explanation: str
    grounding_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Grounding verification score between 0.0 and 1.0 (null if unevaluated).",
    )
    is_grounded: Optional[bool] = Field(
        default=None,
        description="True if grounded, False if rejected/ungrounded, null if unevaluated.",
    )
    grounding_status: str = Field(
        default="unevaluated",
        description="Categorical status: 'grounded', 'ungrounded', or 'unevaluated'.",
    )
    retrieval_mode: Optional[str] = Field(
        default="none",
        description="Retrieval mechanism used: 'hybrid', 'dense', 'lexical', 'deterministic', or 'none'.",
    )
    anomaly_detection_source: Optional[str] = Field(
        default=None,
        description="Origin of anomaly classification: 'llm' or 'heuristic'.",
    )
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
    """
    Service health check inspecting fraud rules index status and embedding provider.
    Reports 'degraded' if rules are missing or empty.
    """
    index_status = await get_rule_index_status()
    is_healthy = index_status["is_operational"]
    return {
        "status": "healthy" if is_healthy else "degraded",
        "is_operational": index_status["is_operational"],
        "rules_cached": index_status["rules_count"],
        "embedding_provider": index_status.get("provider"),
        "embedding_model": index_status.get("model"),
        "index_status": index_status.get("status"),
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
    Returns risk classification, triggered semantic rules, PII redaction count,
    retrieval mode, and groundedness metrics without false defaulting.
    """
    data_dict = transaction_in.to_dict()
    result = await process_transaction_async(transaction_data=data_dict)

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
        grounding_score=result.get("grounding_score"),
        is_grounded=result.get("is_grounded"),
        grounding_status=result.get("grounding_status", "unevaluated"),
        retrieval_mode=result.get("retrieval_mode", "none"),
        anomaly_detection_source=result.get("anomaly_detection_source"),
        pii_redacted_count=int(result.get("pii_redacted_count", 0)),
        matched_rules_details=[RuleDetail(**r) for r in result.get("matched_rules_details", [])],
        transaction_embedding_shape=result.get("transaction_embedding_shape", []),
    )
