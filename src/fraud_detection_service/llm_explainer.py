import logging
from typing import Any, Optional
from pydantic import BaseModel, Field

from common_framework.core.llm import BaseLLMClient, ChatMessage, LLMFactory, Role
from common_framework.eval.hallucination import HallucinationDetector, HallucinationReport
from common_framework.guardrails.sanitizer import PIISanitizer, RedactionStrategy

from src.config import LLM_MODEL_NAME, LLM_TEMPERATURE

logger = logging.getLogger(__name__)


class AuditExplanationOutput(BaseModel):
    """Structured audit report output from LLM."""

    explanation: str = Field(description="Concise technical audit explanation citing matched rules and mitigations.")


class ExplanationResult:
    """
    Detailed audit explanation result distinguishing grounded, ungrounded,
    and unevaluated states.
    Supports 2-element tuple unpacking (explanation, hallucination_report)
    for backward compatibility.
    """

    def __init__(
        self,
        explanation: str,
        grounding_status: str,
        is_grounded: Optional[bool] = None,
        grounding_score: Optional[float] = None,
        hallucination_report: Optional[HallucinationReport] = None,
    ) -> None:
        self.explanation = explanation
        self.grounding_status = grounding_status
        self.is_grounded = is_grounded
        self.grounding_score = grounding_score
        self.hallucination_report = hallucination_report

    def __iter__(self):
        yield self.explanation
        yield self.hallucination_report


class LLMExplainer:
    """
    Natural language audit explainer with PII redaction and hallucination verification.
    Suppresses ungrounded explanations, differentiates evaluation states,
    and returns explicit notifications when evidence is insufficient.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        llm_client: Optional[BaseLLMClient] = None,
        sanitizer: Optional[PIISanitizer] = None,
        hallucination_detector: Optional[HallucinationDetector] = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.llm_client = llm_client or LLMFactory.create("ollama", model=model_name)
        self.sanitizer = sanitizer or PIISanitizer(default_strategy=RedactionStrategy.MASK)
        self.hallucination_detector = hallucination_detector or HallucinationDetector()

    def _generate_fallback_explanation(self, fraud_context: dict[str, Any]) -> str:
        """Structured audit rationale grounded in activated RAG rules when LLM is offline."""
        risk_level = fraud_context.get("risk_level", "HIGH")
        tags = ", ".join(fraud_context.get("tags", ["Anomalous Behavior"]))
        descriptions = fraud_context.get("rule_descriptions", [])
        rules_str = " ".join(descriptions) if descriptions else "Deviation detected from baseline behavior."
        mitigations = fraud_context.get("mitigation_steps", ["Manual review by fraud risk operations team."])
        mitigations_str = "; ".join(mitigations)

        return (
            f"Fraud Alert ({risk_level}): Transaction exhibits anomalous patterns tagged as [{tags}]. "
            f"Audit rationale: {rules_str} "
            f"Recommended mitigation actions: {mitigations_str}"
        )

    async def generate_explanation(
        self,
        transaction_details: str,
        fraud_context: dict[str, Any],
    ) -> ExplanationResult:
        """
        Generate an audit explanation and verify its groundedness against retrieved rules.
        Distinguishes between grounded, ungrounded (rejected), and unevaluated states.
        """
        sanitized_tx = self.sanitizer.sanitize(transaction_details).sanitized_text
        rule_descriptions: list[str] = fraud_context.get("rule_descriptions", [])

        # If no rule evidence exists, do not claim grounding or deliver unbacked explanation
        if not rule_descriptions:
            explicit_msg = (
                "Fraud Alert (No rule evidence): Transaction flagged by anomaly detection, "
                "but no specific fraud rules were retrieved from the knowledge base. "
                "Action required: manual review by security analyst without rule certification."
            )
            return ExplanationResult(
                explanation=explicit_msg,
                grounding_status="unevaluated",
                is_grounded=None,
                grounding_score=None,
                hallucination_report=None,
            )

        rules_context_str = "\n".join(rule_descriptions)
        explanation_text: Optional[str] = None
        messages = [
            ChatMessage(
                role=Role.SYSTEM,
                content=(
                    "You are an expert financial cybersecurity risk analyst. "
                    "Provide a concise technical rationale explaining why this transaction was flagged, "
                    "strictly grounded in the provided RAG rules and suggested mitigations."
                ),
            ),
            ChatMessage(
                role=Role.USER,
                content=(
                    f"TRANSACTION DETAILS (Sanitized):\n{sanitized_tx}\n\n"
                    f"ACTIVATED RAG RULES:\n{rules_context_str}\n"
                    f"Risk Level: {fraud_context.get('risk_level', 'HIGH')}"
                ),
            ),
        ]

        try:
            structured = await self.llm_client.complete_structured(
                messages=messages,
                response_model=AuditExplanationOutput,
                model=self.model_name,
                temperature=self.temperature,
            )
            explanation_text = structured.explanation.strip()
        except Exception as exc:
            logger.debug("LLM explanation unavailable (%s). Using grounded template fallback.", exc)

        if not explanation_text:
            explanation_text = self._generate_fallback_explanation(fraud_context)

        grounding_context = rule_descriptions + fraud_context.get("mitigation_steps", []) + [sanitized_tx]
        report = self.hallucination_detector.detect(answer=explanation_text, context=grounding_context)

        if report.is_grounded:
            return ExplanationResult(
                explanation=explanation_text,
                grounding_status="grounded",
                is_grounded=True,
                grounding_score=float(report.overall_grounding_score),
                hallucination_report=report,
            )

        rejected_msg = (
            f"Fraud Alert (Ungrounded explanation rejected): The generated rationale failed verification "
            f"against activated rules (grounding score: {report.overall_grounding_score:.2f}). "
            f"Activated rule IDs: {', '.join(fraud_context.get('matched_rule_ids', []))}. "
            f"Action required: manual security review; automated explanation suppressed."
        )
        return ExplanationResult(
            explanation=rejected_msg,
            grounding_status="ungrounded",
            is_grounded=False,
            grounding_score=float(report.overall_grounding_score),
            hallucination_report=report,
        )
