import logging
from typing import Optional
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


class AnomalyDetector:
    """
    Hybrid transaction anomaly detector powered by common_framework:
    1. Sanitizes PII (IPs, cards, emails) before LLM inference via PIISanitizer.
    2. Requests typed Pydantic output via complete_structured().
    3. Falls back seamlessly to calibrated financial domain heuristics when offline.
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

    def _rule_based_detection(self, transaction: Transaction) -> bool:
        """Calibrated financial heuristics for bank transaction datasets."""
        amt = transaction.TransactionAmount
        bal = transaction.AccountBalance
        logins = transaction.LoginAttempts
        duration = transaction.TransactionDuration
        device = transaction.DeviceID.lower()

        if bal > 0 and (amt / bal) > 0.75 and amt > 1000:
            return True
        if logins >= 3 and duration < 40:
            return True
        if amt > 3000 and ("unknown" in device or logins >= 2):
            return True
        if amt > 2500 and duration < 15:
            return True
        if transaction.CustomerAge < 25 and amt > 1500 and (bal < 500 or (bal > 0 and amt / bal > 0.6)):
            return True
        return False

    async def predict_fraud(self, transaction: Transaction) -> tuple[bool, int]:
        """
        Evaluate whether a transaction is fraudulent.
        Returns (is_fraudulent, pii_entities_redacted_count).
        """
        raw_text = transaction.to_string_for_embedding()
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
            logger.info("LLM structured decision: is_fraudulent=%s (confidence=%.2f)", decision.is_fraudulent, decision.confidence)
            return decision.is_fraudulent, redacted_count
        except Exception as exc:
            logger.debug("LLM structured classification unavailable (%s). Using financial heuristics.", exc)
            return self._rule_based_detection(transaction), redacted_count
