# Intelligent Financial Fraud Detection System with Vector RAG & Local LLM

[![Release](https://img.shields.io/badge/Release-v0.1.0-blue.svg)](https://github.com/raelcorrales/intelligent-fraud-detection-system-rag/releases/tag/v0.1.0)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-teal.svg)](https://fastapi.tiangolo.com)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-orange.svg)](https://ollama.com)
[![Tests](https://img.shields.io/badge/Tests-Pytest_Passing-success.svg)](tests/)

An end-to-end system for **financial fraud detection and auditable explainability**, combining dense semantic vector retrieval (**Hybrid RAG** with BM25 + cosine similarity), local large language models (**Ollama**), strongly typed REST APIs (**FastAPI**), and interactive analytics dashboards (**Streamlit**).

> Developed by **Rael Corrales** · Python Engineer & Data Specialist

-----

## 🏗️ System Architecture

The pipeline processes banking transactions via a high-resilience hybrid architecture designed for data sovereignty, low latency, and zero-hallucination compliance:

```mermaid
flowchart TD
    TX["Bank Transaction (JSON/REST)"] --> VAL["Pydantic V2 Validation\n(Transaction / TransactionSchema)"]
    VAL --> PRIV["Privacy & PII Protection\n(Redact AccountID, IP, TxnID)"]
    
    subgraph Core["Detection Engine & Hybrid RAG"]
        PRIV --> DET["Anomaly Detector\n(LLM vs Calibrated Heuristic Origin)"]
        PRIV --> RET_CHECK{"Index Compatibility Check\n(Provider / Model / Dim)"}
        
        RET_CHECK -->|Compatible| HYB["Hybrid Search\n(Dense Vector + BM25 Sparse RRF)"]
        RET_CHECK -->|Incompatible / Degraded| LEX["Lexical Search / Deterministic Rules\n(No Cross-Provider Vector Comparison)"]
        
        DET -->|Suspicious| RAG["Rule Activation & Context Assembly"]
        HYB --> RAG
        LEX --> RAG
        DET -->|Normal| NORM["NORMAL Classification\n(Risk: NONE, Unevaluated)"]
        
        RAG --> EXP["Audit Explainer\n(LLMExplainer + Hallucination Guard)"]
        EXP --> EVAL{"Hallucination Check"}
        EVAL -->|Passed| GRO["Grounded Explanation\n(is_grounded: true)"]
        EVAL -->|Failed| UNG["Suppressed / Rejected\n(is_grounded: false, ungrounded)"]
    end

    GRO --> RES["Auditable Output (JSON)\n- Risk Level & Origin\n- Grounding Status & Score\n- Actionable Mitigations\n- Verified Technical Explanation"]
    UNG --> RES
    NORM --> RES
    RES --> UI["Streamlit Dashboard / API Client"]
```

-----

## 🚀 Key Features

- **Dense & Sparse Hybrid Retrieval**: Normalized dense representations paired with sparse BM25 indexing via Reciprocal Rank Fusion (RRF) over structured fraud rules (`fraud_rules.json`).
- **Privacy by Design**: Sensitive identifiers (`AccountID`, `TransactionID`, and raw `IP Address`) are sanitized and masked **before** being passed to embedding generation, vector stores, or lexical search engines. Logs and internal state never leak raw customer credentials.
- **Strict Vector Compatibility Guards**: Associating provider and model identity (`provider`, `model`, `dimension`) directly with the rule index. If an incompatible provider or dimension is detected, vector comparison is halted to prevent false matches, gracefully degrading to lexical BM25 search or deterministic domain heuristics.
- **Production Mock Fallback Prevention**: In production environments (`ENVIRONMENT=production` or `ALLOW_MOCK_FALLBACK=false`), the system prevents mock embeddings from silently serving as vector fallbacks. Provider failures trigger explicit health degradation.
- **Auditable Origin & Score Calibration**: Matched rules explicitly indicate their origin (`retrieval`, `retrieval_lexical`, `deterministic`, or `retrieval_and_deterministic`). Deterministic heuristic rules no longer assign artificial similarity scores (reporting `similarity_score: null`).
- **Hallucination Detection & Grounding States**: Explanations distinguish between `grounded`, `ungrounded` (rejected by hallucination detector and suppressed), and `unevaluated` (e.g. normal transactions or rules without evidence).
- **Service Health & Degradation Reporting**: Empty or missing fraud rule sets are actively detected, reporting the index as non-operational and reflecting `"status": "degraded"` on `/health`.
- **Unified Domain & API Models**: The transaction entity in `src/transaction.py` and `TransactionSchema` in `main_api.py` are unified, sharing validation logic, aliases (`IP Address` / `IPAddress`), and serialization behavior.
- **RAG Evaluation & Regression Quality Gates**: Integrated with `rag-evaluation-framework` using a curated golden dataset (`data/fraud_eval_dataset.json`) to benchmark retrieval (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`), optional LLM-as-a-Judge generation quality (`Faithfulness`, `Answer Relevancy` via `OllamaLLMJudge`), and baseline regression checks.

-----

## 📁 Repository Structure

```
fraudai_project/
├── data/
│   ├── bank_transactions_data_2.csv    # Kaggle banking transactions dataset
│   ├── fraud_rules.json                # Structured fraud rules catalog
│   ├── fraud_eval_dataset.json         # Golden dataset for RAG evaluation & quality gates
│   └── processed_transactions.jsonl    # Batch processed results
├── src/
│   ├── config.py                       # Centralized configuration and model settings
│   ├── transaction.py                  # Unified transaction domain model with PII protection
│   ├── process_function.py             # Pipeline orchestrator with privacy and degraded modes
│   ├── app_fraude.py                   # Streamlit analytics dashboard
│   └── fraud_detection_service/
│       ├── embedding_rule_utils.py     # Centralized rule index cache and provider guards
│       ├── anomaly_detector.py         # Anomaly detection exposing 'llm' vs 'heuristic' origin
│       ├── rag_retriever.py            # Hybrid RAG retriever with compatibility checks
│       ├── rag_evaluator.py            # RAG evaluation runner, OllamaLLMJudge & quality gates
│       └── llm_explainer.py            # Audit explainer with grounding state enforcement
├── tests/
│   ├── test_pipeline.py                # Automated test suite covering P0/P1/P2 scenarios
│   └── test_rag_evaluation.py          # RAG evaluation & regression gate tests
├── main_api.py                         # Production REST API with FastAPI & OpenAPI
├── requirements.txt                    # Project dependencies
├── CHANGELOG.md                        # Historical release changelog
└── README.md
```

-----

## ⚙️ Quick Start

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Configure Environment

Settings can be overridden via environment variables:

```bash
export ENVIRONMENT="production"         # Disables silent mock fallbacks
export EMBEDDING_PROVIDER="ollama"      # or "openai", "gemini", "mock"
export EMBEDDING_MODEL_NAME="nomic-embed-text"
export LLM_MODEL_NAME="llama3.1"
```

### 3. Run Automated Tests

```bash
python -m pytest tests/ -v
```

### 4. Run RAG Evaluation & Quality Gates

Benchmark retrieval and regression quality gates against the golden dataset (`data/fraud_eval_dataset.json`):

```bash
# Retrieval metrics & quality gates (offline-safe)
python -m src.fraud_detection_service.rag_evaluator

# Include Ollama LLM-as-a-Judge (faithfulness & answer_relevancy) and save baseline report
python -m src.fraud_detection_service.rag_evaluator --with-judge --save-report eval_report.json

# Compare a new run against a saved baseline report
python -m src.fraud_detection_service.rag_evaluator --baseline eval_report.json
```

### 5. Run CLI Demo

```bash
python -m src.process_function
```

### 6. Launch REST API

```bash
python -m uvicorn main_api:app --reload --port 8000
```
- Interactive Swagger docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health probe: [http://localhost:8000/health](http://localhost:8000/health)

### 7. Launch Streamlit Dashboard

```bash
python -m streamlit run src/app_fraude.py
```

-----

## 📦 Sample API Response & Contract Changes

### Response Format (`POST /process-transaction/`):

```json
{
  "TransactionID": "TXN_FRAUD_001",
  "TransactionAmount": 4200.0,
  "is_fraudulent": true,
  "detected_risk_level": "CRITICAL",
  "detected_rule_tags": ["financial", "authentication", "account_takeover"],
  "mitigation_steps": [
    "Require multi-factor authentication (MFA).",
    "Temporarily lock account.",
    "Contact customer via secure channel."
  ],
  "explanation": "Fraud Alert (CRITICAL): Transaction exhibits anomalous patterns tagged as [financial, authentication, account_takeover]. Audit rationale: A transaction consumes a very high proportion of the current account balance following multiple failed login attempts.",
  "grounding_score": 0.94,
  "is_grounded": true,
  "grounding_status": "grounded",
  "retrieval_mode": "hybrid",
  "anomaly_detection_source": "llm",
  "pii_redacted_count": 1,
  "matched_rules_details": [
    {
      "id": "RULE_006_LARGE_PERCENTAGE_OF_ACCOUNT_BALANCE",
      "risk_level": "CRITICAL",
      "similarity_score": 0.8841,
      "origin": "retrieval",
      "description": "A transaction consumes a very high proportion of the current account balance..."
    },
    {
      "id": "RULE_003_MULTIPLE_FAILED_LOGIN_ATTEMPTS",
      "risk_level": "HIGH",
      "similarity_score": null,
      "origin": "deterministic",
      "description": "The successful transaction is preceded by an excessive number of failed login attempts..."
    }
  ],
  "transaction_embedding_shape": [768]
}
```

### Compatibility Notes for API Consumers:
- **`is_grounded`**: Defaults to `null` (not `true`). Only returns boolean `true` when evaluated and verified, `false` when evaluated and rejected as ungrounded, or `null` when unevaluated (such as normal transactions or when no rules are loaded).
- **`grounding_status`**: Categorical field indicating `"grounded"`, `"ungrounded"`, or `"unevaluated"`.
- **`retrieval_mode`**: Communicates whether rules were retrieved via `"hybrid"`, `"dense"`, `"lexical"`, `"deterministic"`, or `"none"`.
- **`matched_rules_details`**: Deterministic rule activations report `"similarity_score": null` rather than an arbitrary constant (`0.85`), with `"origin": "deterministic"`.

-----

## 📄 License & Author

Developed for architectural and demonstration purposes by **Rael Corrales**. Code released under the MIT License.
