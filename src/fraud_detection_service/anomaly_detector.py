import logging
from typing import Any, Optional
from pydantic import BaseModel, Field

from common_framework.core.llm import BaseLLMClient, ChatMessage, LLMFactory, Role
from common_framework.guardrails.sanitizer import PIISanitizer, RedactionStrategy

from src.config import LLM_MODEL_NAME
from src.transaction import Transaction

logger = logging.getLogger(__name__)


class AnomalyDecision(BaseModel):
    """Typed structured output schema for LLM fraud classification."""

    is_fraudulent: bool = Field(description="True if transaction exhibits fraud indicators, False if normal.")
    confidence: float = Field(ge=0.0, le=1.0, description="Classification confidence score.")
    rationale: str = Field(description="Brief one-sentence justification.")


class AnomalyDetectionResult(BaseModel):
    """Detailed anomaly detection result distinguishing model source and decision attributes."""

    is_fraudulent: bool
    source: str = Field(description="'llm' if inferred by language model, 'heuristic' if rule-based fallback.")
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    decision_data: dict[str, Any] = Field(default_factory=dict)
    pii_redacted_count: int = 0


class AnomalyDetector:
    """
    Hybrid transaction anomaly detector powered by common_framework:
    1. Sanitizes PII before LLM inference via PIISanitizer.
    2. Requests typed Pydantic output via complete_structured().
    3. Falls back to calibrated financial domain heuristics when offline,
       explicitly exposing the classification source and decision attributes.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        llm_client: Optional[BaseLLMClient] = None,
        sanitizer: Optional[PIISanitizer] = None,
    ) -> None:
        self.model_name = model_name
        self.llm_client = llm_client or LLMFactory.create("ollama", model=model_name)
        self.sanitizer = sanitizer or PIISanitizer(default_strategy=RedactionStrategy.MASK)

    def _rule_based_detection_detailed(self, transaction: Transaction) -> tuple[bool, list[str]]:
        """Calibrated financial heuristics for bank transaction datasets with detailed trigger names."""
        amt = transaction.TransactionAmount
        bal = transaction.AccountBalance
        logins = transaction.LoginAttempts
        duration = transaction.TransactionDuration
        device = str(transaction.DeviceID).lower()

        triggers: list[str] = []
        if bal > 0 and (amt / bal) > 0.75 and amt > 1000:
            triggers.append("balance_drain_over_75_percent")
        if logins >= 3 and duration < 40:
            triggers.append("multiple_failed_logins_rapid_duration")
        if amt > 3000 and ("unknown" in device or logins >= 2):
            triggers.append("high_amount_untrusted_device_or_logins")
        if amt > 2500 and duration < 15:
            triggers.append("high_amount_express_transaction")
        if transaction.CustomerAge < 25 and amt > 1500 and (bal < 500 or (bal > 0 and amt / bal > 0.6)):
            triggers.append("young_customer_high_risk_balance_ratio")

        return len(triggers) > 0, triggers

    def _rule_based_detection(self, transaction: Transaction) -> bool:
        """Calibrated financial heuristics for bank transaction datasets."""
        is_fraud, _ = self._rule_based_detection_detailed(transaction)
        return is_fraud

    async def detect_anomaly(self, transaction: Transaction) -> AnomalyDetectionResult:
        """
        Evaluate transaction anomaly status, exposing whether the source is 'llm' or 'heuristic'
        along with associated decision data.
        """
        raw_text = (
            transaction.to_retrieval_text(protect_sensitive=False)
            if hasattr(transaction, "to_retrieval_text")
            else transaction.to_string_for_embedding()
        )
        sanitized = self.sanitizer.sanitize(raw_text)
        redacted_count = len(sanitized.entities_found)

        messages = [
            ChatMessage(
                role=Role.SYSTEM,
                content=(
                    "You are a senior banking cybersecurity and fraud detection analyst. "
                    "Analyze the sanitized transaction and classify it accurately. "
                    "Fraud indicators: draining >70% of balance, >=3 failed logins with rapid execution (<40s), "
                    "or amounts disproportionate to customer age/balance."
                ),
            ),
            ChatMessage(
                role=Role.USER,
                content=f"Evaluate this transaction:\n{sanitized.sanitized_text}",
            ),
        ]

        try:
            decision = await self.llm_client.complete_structured(
                messages=messages,
                response_model=AnomalyDecision,
                model=self.model_name,
                temperature=0.1,
            )
            logger.info(
                "LLM structured decision: is_fraudulent=%s (confidence=%.2f)",
                decision.is_fraudulent,
                decision.confidence,
            )
            return AnomalyDetectionResult(
                is_fraudulent=decision.is_fraudulent,
                source="llm",
                confidence=float(decision.confidence),
                rationale=decision.rationale,
                decision_data={
                    "model": self.model_name,
                    "confidence": decision.confidence,
                    "rationale": decision.rationale,
                },
                pii_redacted_count=redacted_count,
            )
        except Exception as exc:
            logger.debug("LLM structured classification unavailable (%s). Using financial heuristics.", exc)
            is_fraud, triggers = self._rule_based_detection_detailed(transaction)
            confidence = 0.90 if is_fraud else 0.95
            rationale = (
                f"Calibrated heuristic rule match: {', '.join(triggers)}"
                if is_fraud
                else "Transaction within calibrated heuristic baseline limits."
            )
            return AnomalyDetectionResult(
                is_fraudulent=is_fraud,
                source="heuristic",
                confidence=confidence,
                rationale=rationale,
                decision_data={
                    "fallback_reason": str(exc),
                    "triggered_heuristics": triggers,
                },
                pii_redacted_count=redacted_count,
            )

    async def predict_fraud(self, transaction: Transaction) -> tuple[bool, int]:
        """
        Backward compatible evaluation method returning (is_fraudulent, pii_entities_redacted_count).
        """
        result = await self.detect_anomaly(transaction)
        return result.is_fraudulent, result.pii_redacted_count
