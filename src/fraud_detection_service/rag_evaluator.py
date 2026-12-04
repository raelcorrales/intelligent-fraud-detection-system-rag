"""RAG evaluation, benchmarking, and regression gates using rag-evaluation-framework."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

from common_framework.core.llm import BaseLLMClient, ChatMessage, LLMFactory, Role
from common_framework.rag.vectorstore import InMemoryVectorStore
from rag_evaluation import (
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    LLMJudge,
    QualityGate,
    RAGResponse,
    RegressionReport,
    evaluate_gates,
)

from src.config import DATA_DIR, LLM_MODEL_NAME
from src.fraud_detection_service.embedding_rule_utils import load_and_embed_rules
from src.process_function import process_transaction_async

logger = logging.getLogger(__name__)

FRAUD_EVAL_DATASET_PATH = DATA_DIR / "fraud_eval_dataset.json"

DEFAULT_RETRIEVAL_GATES: tuple[QualityGate, ...] = (
    QualityGate(metric="recall@5", min_score=0.85),
    QualityGate(metric="mrr", min_score=0.75),
    QualityGate(metric="ndcg@5", min_score=0.65),
)

DEFAULT_GENERATION_GATES: tuple[QualityGate, ...] = (
    QualityGate(metric="faithfulness", min_score=0.75),
    QualityGate(metric="answer_relevancy", min_score=0.70),
)


class OllamaLLMJudge:
    """Adapter bridging common_framework's BaseLLMClient to rag_evaluation's LLMJudge protocol."""

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        llm_client: Optional[BaseLLMClient] = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.llm_client = llm_client or LLMFactory.create("ollama", model=model_name)

    async def _complete_async(self, prompt: str) -> str:
        response = await self.llm_client.complete(
            messages=[ChatMessage(role=Role.USER, content=prompt)],
            model=self.model_name,
            temperature=self.temperature,
        )
        return response.content

    def complete(self, prompt: str) -> str:
        """Execute a synchronous judge completion, safely handling active event loops."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._complete_async(prompt))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self._complete_async(prompt)).result()


def load_fraud_eval_dataset(path: str | Path = FRAUD_EVAL_DATASET_PATH) -> GoldenDataset:
    """Load the versioned golden dataset for fraud RAG evaluation."""
    return GoldenDataset.from_json(path)


def build_rag_response_from_result(
    case: DatasetCase,
    result: dict[str, Any],
    latency_ms: float,
) -> RAGResponse:
    """Map pipeline output dict to rag-evaluation-framework's RAGResponse schema."""
    matched_details = result.get("matched_rules_details") or []
    retrieved_doc_ids = [
        str(rule["id"])
        for rule in matched_details
        if isinstance(rule, dict) and rule.get("id")
    ]
    contexts = list(result.get("fraud_context") or [])
    if not contexts and matched_details:
        contexts = [
            str(rule["description"])
            for rule in matched_details
            if isinstance(rule, dict) and rule.get("description")
        ]

    return RAGResponse(
        case_id=case.id,
        retrieved_doc_ids=retrieved_doc_ids,
        contexts=contexts,
        answer=str(result.get("explanation", "")),
        latency_ms=latency_ms,
        metadata={
            "is_fraudulent": result.get("is_fraudulent"),
            "risk_level": result.get("detected_risk_level"),
            "retrieval_mode": result.get("retrieval_mode"),
            "grounding_status": result.get("grounding_status"),
            "grounding_score": result.get("grounding_score"),
            "anomaly_detection_source": result.get("anomaly_detection_source"),
        },
    )


async def evaluate_fraud_rag_async(
    dataset: Optional[GoldenDataset] = None,
    dataset_path: str | Path = FRAUD_EVAL_DATASET_PATH,
    *,
    k_values: Sequence[int] = (1, 3, 5),
    judge: Optional[LLMJudge] = None,
    gates: Optional[Sequence[QualityGate]] = None,
    baseline: Optional[EvaluationReport] = None,
    vector_store: Optional[InMemoryVectorStore] = None,
    raw_rules: Optional[list[dict[str, Any]]] = None,
    allow_mock_fallback: Optional[bool] = None,
) -> tuple[EvaluationReport, RegressionReport]:
    """
    Run the fraud detection RAG pipeline on a GoldenDataset and evaluate quality gates.
    """
    active_dataset = dataset or load_fraud_eval_dataset(dataset_path)

    if vector_store is None or raw_rules is None:
        vector_store, raw_rules = await load_and_embed_rules(
            allow_mock_fallback=allow_mock_fallback,
        )

    responses: list[RAGResponse] = []
    for case in active_dataset.cases:
        tx_payload = dict(case.metadata.get("transaction") or {})
        if not tx_payload:
            tx_payload = {"TransactionID": case.id}

        start = time.perf_counter()
        result = await process_transaction_async(
            transaction_data=tx_payload,
            vector_store=vector_store,
            raw_rules=raw_rules,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        responses.append(build_rag_response_from_result(case, result, elapsed_ms))

    evaluator = Evaluator(k_values=k_values, judge=judge)
    report = evaluator.evaluate(
        active_dataset,
        responses,
        metadata={
            "rules_count": len(raw_rules),
            "judge_enabled": judge is not None,
        },
    )

    if gates is not None:
        active_gates = list(gates)
    else:
        active_gates = list(DEFAULT_RETRIEVAL_GATES)
        if judge is not None:
            active_gates.extend(DEFAULT_GENERATION_GATES)

    regression = evaluate_gates(report, active_gates, baseline=baseline)
    return report, regression


def evaluate_fraud_rag(
    dataset: Optional[GoldenDataset] = None,
    dataset_path: str | Path = FRAUD_EVAL_DATASET_PATH,
    **kwargs: Any,
) -> tuple[EvaluationReport, RegressionReport]:
    """Synchronous wrapper for CLI scripts and CI jobs."""
    return asyncio.run(
        evaluate_fraud_rag_async(
            dataset=dataset,
            dataset_path=dataset_path,
            **kwargs,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FraudAI Hybrid RAG pipeline with rag-evaluation-framework."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=FRAUD_EVAL_DATASET_PATH,
        help="Path to GoldenDataset JSON file.",
    )
    parser.add_argument(
        "--with-judge",
        action="store_true",
        help="Enable Ollama LLM-as-a-Judge for faithfulness and answer_relevancy metrics.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional baseline EvaluationReport JSON path for regression checks.",
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Optional output path to persist the EvaluationReport JSON.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    judge = OllamaLLMJudge() if args.with_judge else None
    baseline_report = EvaluationReport.from_json(args.baseline) if args.baseline else None

    report, regression = evaluate_fraud_rag(
        dataset_path=args.dataset,
        judge=judge,
        baseline=baseline_report,
    )
    print(f"Dataset: {report.dataset_name} v{report.dataset_version} (run_id={report.run_id})")
    print("Summary metrics:", {k: round(v, 4) for k, v in report.summary.items()})
    print(regression.summary_text())

    if args.save_report:
        report.to_json(args.save_report)
        print(f"Saved report to {args.save_report}")

    raise SystemExit(0 if regression.passed else 1)
