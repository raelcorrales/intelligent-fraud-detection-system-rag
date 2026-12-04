import json
from unittest.mock import AsyncMock, patch

import pytest
from common_framework.rag.embeddings import MockEmbeddingProvider
from rag_evaluation import CallableJudge, EvaluationReport, QualityGate, evaluate_gates

from src.config import FRAUD_RULES_PATH
from src.fraud_detection_service.anomaly_detector import AnomalyDecision, AnomalyDetector
from src.fraud_detection_service.embedding_rule_utils import clear_rules_cache
from src.fraud_detection_service.llm_explainer import AuditExplanationOutput, LLMExplainer
from src.fraud_detection_service.rag_evaluator import (
    FRAUD_EVAL_DATASET_PATH,
    OllamaLLMJudge,
    evaluate_fraud_rag_async,
    load_fraud_eval_dataset,
)


def test_golden_dataset_references_valid_fraud_rules():
    dataset = load_fraud_eval_dataset(FRAUD_EVAL_DATASET_PATH)
    assert len(dataset.cases) >= 5

    with open(FRAUD_RULES_PATH, "r", encoding="utf-8") as f:
        rule_ids = {rule["id"] for rule in json.load(f)}

    for case in dataset.cases:
        assert case.expected_doc_ids, f"{case.id} must define expected_doc_ids"
        for doc_id in case.expected_doc_ids:
            assert doc_id in rule_ids, f"Unknown rule ID {doc_id} in {case.id}"
        assert "transaction" in case.metadata


@pytest.mark.asyncio
async def test_evaluate_fraud_rag_retrieval_and_quality_gates():
    clear_rules_cache()

    mock_llm = AsyncMock()
    mock_llm.complete_structured.side_effect = lambda **kwargs: (
        AnomalyDecision(
            is_fraudulent=True,
            confidence=0.96,
            rationale="Suspicious transaction matching calibrated fraud triggers.",
        )
        if kwargs["response_model"] is AnomalyDecision
        else AuditExplanationOutput(
            explanation=(
                "Transaction flagged due to high percentage of account balance, "
                "multiple failed login attempts, high transaction amount, or unknown device."
            )
        )
    )
    detector = AnomalyDetector(llm_client=mock_llm)
    explainer = LLMExplainer(llm_client=mock_llm)

    with (
        patch(
            "src.fraud_detection_service.embedding_rule_utils.get_embedding_provider",
            return_value=MockEmbeddingProvider(dimension=768),
        ),
        patch(
            "src.process_function.get_or_create_components",
            return_value=(detector, explainer),
        ),
    ):
        report, regression = await evaluate_fraud_rag_async(
            allow_mock_fallback=True,
        )

    assert len(report.cases) == 5
    assert "recall@5" in report.summary
    assert "mrr" in report.summary
    assert "ndcg@5" in report.summary
    assert regression.passed, regression.summary_text()


@pytest.mark.asyncio
async def test_evaluate_fraud_rag_with_judge_and_regression_baseline():
    clear_rules_cache()

    mock_llm = AsyncMock()
    mock_llm.complete_structured.side_effect = lambda **kwargs: (
        AnomalyDecision(
            is_fraudulent=True,
            confidence=0.95,
            rationale="Anomalous transaction.",
        )
        if kwargs["response_model"] is AnomalyDecision
        else AuditExplanationOutput(
            explanation="Flagged by activated fraud rules due to balance drain and login attempts."
        )
    )
    detector = AnomalyDetector(llm_client=mock_llm)
    explainer = LLMExplainer(llm_client=mock_llm)
    judge = CallableJudge(
        lambda _prompt: '{"score": 0.92, "reason": "Grounded in retrieved fraud rules."}'
    )

    with (
        patch(
            "src.fraud_detection_service.embedding_rule_utils.get_embedding_provider",
            return_value=MockEmbeddingProvider(dimension=768),
        ),
        patch(
            "src.process_function.get_or_create_components",
            return_value=(detector, explainer),
        ),
    ):
        baseline_report, _ = await evaluate_fraud_rag_async(
            judge=judge,
            allow_mock_fallback=True,
        )
        current_report, regression = await evaluate_fraud_rag_async(
            judge=judge,
            baseline=baseline_report,
            gates=[
                QualityGate(metric="recall@5", min_score=0.85, max_regression=0.05),
                QualityGate(metric="faithfulness", min_score=0.80, max_regression=0.05),
                QualityGate(metric="answer_relevancy", min_score=0.80, max_regression=0.05),
            ],
            allow_mock_fallback=True,
        )

    assert isinstance(current_report, EvaluationReport)
    assert current_report.summary["faithfulness"] == pytest.approx(0.92)
    assert current_report.summary["answer_relevancy"] == pytest.approx(0.92)
    assert regression.passed, regression.summary_text()

    # Verify strict regression gate fails when baseline was artificially higher
    strict_baseline = baseline_report.model_copy(
        update={"summary": {**baseline_report.summary, "faithfulness": 1.0}}
    )
    strict_reg = evaluate_gates(
        current_report,
        [QualityGate(metric="faithfulness", max_regression=0.02)],
        baseline=strict_baseline,
    )
    assert strict_reg.passed is False


def test_ollama_llm_judge_adapter():
    mock_client = AsyncMock()
    mock_client.complete.return_value = type("Resp", (), {"content": '{"score": 0.9, "reason": "ok"}'})()
    judge = OllamaLLMJudge(llm_client=mock_client)
    output = judge.complete("Score faithfulness")
    assert '"score": 0.9' in output
