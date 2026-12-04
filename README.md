# Intelligent Financial Fraud Detection System with Vector RAG & Local LLM

[![Release](https://img.shields.io/badge/Release-v0.1.0-blue.svg)](https://github.com/raelcorrales/intelligent-fraud-detection-system-rag/releases/tag/v0.1.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ai-rag-common-framework](https://img.shields.io/pypi/v/ai-rag-common-framework?label=ai-rag-common-framework&color=blueviolet)](https://pypi.org/project/ai-rag-common-framework/)
[![rag-evaluation-framework](https://img.shields.io/pypi/v/rag-evaluation-framework?label=rag-evaluation-framework&color=orange)](https://pypi.org/project/rag-evaluation-framework/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-black.svg?logo=ollama&logoColor=white)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-Pytest_Passing-success.svg?logo=pytest&logoColor=white)](tests/)

An end-to-end, production-oriented system for **financial fraud detection, retrieval-augmented rule matching, and auditable explainability**. Built on [`ai-rag-common-framework`](https://pypi.org/project/ai-rag-common-framework/) and [`rag-evaluation-framework`](https://pypi.org/project/rag-evaluation-framework/), it combines **Hybrid RAG** (normalized dense cosine similarity + sparse BM25 via RRF), **local LLM structured inference** (Ollama), **deterministic financial heuristics**, **strict PII redaction**, **hallucination verification**, **FastAPI** observability endpoints, and a **Streamlit** analytics dashboard.

> Developed by **Rael Corrales** · Python Engineer & Data Specialist

---

## Table of Contents

- [Architecture & Data Flows](#-architecture--data-flows)
  - [1. End-to-End Inference & Audit Pipeline](#1-end-to-end-inference--audit-pipeline)
  - [2. Hybrid Retrieval & Graceful Degradation](#2-hybrid-retrieval--graceful-degradation)
  - [3. RAG Evaluation & Regression Quality Gates](#3-rag-evaluation--regression-quality-gates)
- [Core Technical Subsystems](#-core-technical-subsystems)
- [Configuration Reference](#-configuration-reference)
- [REST API Specification](#-rest-api-specification)
- [Repository Structure](#-repository-structure)
- [Quick Start](#-quick-start)
- [License & Author](#-license--author)

---

## 🏗️ Architecture & Data Flows

The system separates **validation & privacy**, **anomaly classification**, **vector/lexical retrieval**, and **grounded explanation** into decoupled asynchronous stages designed for data sovereignty, deterministic auditability, and explicit failure signaling.

### 1. End-to-End Inference & Audit Pipeline

```mermaid
flowchart TD
    IN(["Bank Transaction JSON / REST"]) --> VAL["Pydantic V2 Validation\nTransaction / TransactionSchema"]
    VAL --> PRIV["Privacy by Design\nto_retrieval_text + PIISanitizer MASK"]

    subgraph EMB["Vectorization & Index Cache"]
        PRIV --> QEMB["embed_with_metadata\nOllama or Mock Guard"]
        RULES[("data/fraud_rules.json\n9 Fraud Rules")] --> IDX["InMemoryVectorStore\nDense + BM25 Index Cache"]
    end

    subgraph DET["Stage 1: Anomaly Detection"]
        PRIV --> ANOM{"AnomalyDetector\nLLM vs Heuristic"}
        ANOM -->|"LLM Online"| LLM_D["Ollama complete_structured\nsource: llm"]
        ANOM -->|"LLM Offline"| HEUR_D["5 Financial Heuristics\nsource: heuristic"]
    end

    LLM_D --> GATE{"is_fraudulent?"}
    HEUR_D --> GATE

    GATE -->|"False"| NORM["Normal Classification\nRisk: NONE | Status: unevaluated"]

    subgraph RAG["Stage 2: Retrieval & Grounded Explanation"]
        GATE -->|"True"| RET["RAGRetriever\nHybrid / Lexical / Deterministic"]
        QEMB --> RET
        IDX --> RET
        RET --> EXP["LLMExplainer\nStructured Rationale + Template Fallback"]
        EXP --> HALL["HallucinationDetector\nContext Grounding Check"]
        HALL -->|"Passed"| GRO["Grounded Output\nis_grounded: true | grounded"]
        HALL -->|"Failed"| UNG["Suppressed Output\nis_grounded: false | ungrounded"]
        RET -->|"No Rules Matched"| NO_EV["No Rule Evidence\nis_grounded: null | unevaluated"]
    end

    NORM --> OUT(["Auditable FraudAnalysisResponse"])
    GRO --> OUT
    UNG --> OUT
    NO_EV --> OUT

    classDef ingress fill:#1e293b,stroke:#38bdf8,color:#f8fafc,stroke-width:2px
    classDef security fill:#0f172a,stroke:#22c55e,color:#dcfce7,stroke-width:1.5px
    classDef engine fill:#1e1b4b,stroke:#818cf8,color:#e0e7ff,stroke-width:1.5px
    classDef success fill:#064e3b,stroke:#34d399,color:#ecfdf5,stroke-width:1.5px
    classDef warning fill:#451a03,stroke:#f59e0b,color:#fef3c7,stroke-width:1.5px
    classDef danger fill:#450a0a,stroke:#f87171,color:#fee2e2,stroke-width:1.5px

    class IN,OUT ingress
    class VAL,PRIV security
    class QEMB,IDX,ANOM,LLM_D,RET,EXP,HALL engine
    class NORM,GRO success
    class HEUR_D,NO_EV warning
    class UNG danger
```

### 2. Hybrid Retrieval & Graceful Degradation

Before any cosine similarity comparison runs, `RAGRetriever.check_index_compatibility` verifies operational state, embedding vector dimensionality, provider identity, and model identity to prevent cross-provider vector corruption.

```mermaid
flowchart LR
    START(["Query + Optional Embedding"]) --> HAS_RULES{"raw_rules loaded?"}
    HAS_RULES -->|"Empty / Missing"| NONE["retrieval_mode: none\nRisk: NONE"]

    HAS_RULES -->|"Loaded"| COMPAT{"Index Compatibility Check\nprovider, model, dim"}
    COMPAT -->|"Compatible"| HYB["Hybrid Search\nDense Cosine + Sparse BM25 RRF\norigin: retrieval"]
    COMPAT -->|"Incompatible / No Vector"| BM25_CHK{"BM25 Index Available?"}

    BM25_CHK -->|"Yes"| LEX["BM25 Lexical Search\nretrieval_mode: lexical\norigin: retrieval_lexical"]
    BM25_CHK -->|"No"| DET_ONLY["Deterministic Rules Only\nretrieval_mode: deterministic"]

    HYB --> MERGE["Evaluate 4 Deterministic Domain Rules\nRULE_001, RULE_003, RULE_005, RULE_006"]
    LEX --> MERGE
    DET_ONLY --> MERGE

    MERGE --> SCORE["Assign Provenance & Scores\nretrieval: float score\ndeterministic: similarity_score = null\nboth: retrieval_and_deterministic"]

    classDef check fill:#1e293b,stroke:#60a5fa,color:#f8fafc,stroke-width:1.5px
    classDef active fill:#064e3b,stroke:#34d399,color:#ecfdf5,stroke-width:1.5px
    classDef degraded fill:#451a03,stroke:#f59e0b,color:#fef3c7,stroke-width:1.5px
    classDef err fill:#450a0a,stroke:#f87171,color:#fee2e2,stroke-width:1.5px

    class HAS_RULES,COMPAT,BM25_CHK check
    class HYB,MERGE,SCORE active
    class LEX,DET_ONLY degraded
    class NONE err
```

### 3. RAG Evaluation & Regression Quality Gates

Automated benchmarking and CI/CD regression testing are powered by `rag-evaluation-framework` via [src/fraud_detection_service/rag_evaluator.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/rag_evaluator.py).

```mermaid
flowchart LR
    DS[("data/fraud_eval_dataset.json\nGoldenDataset")] --> RUN["evaluate_fraud_rag_async\nRuns process_transaction_async per case"]
    RUN --> RESP["RAGResponse List\nretrieved_doc_ids, contexts,\nanswer, latency_ms"]
    RESP --> EVAL["Evaluator\nRecall@K, Precision@K,\nMRR, NDCG@K"]
    JUDGE["Optional LLMJudge\nOllamaLLMJudge / CallableJudge"] -->|"Faithfulness &\nAnswer Relevancy"| EVAL
    EVAL --> REP["EvaluationReport\nJSON Summary + Per-Case Metrics"]
    BASE[("Optional Baseline\nEvaluationReport JSON")] --> GATES
    REP --> GATES["evaluate_gates\nQualityGate Thresholds & Max Regression"]
    GATES -->|"All Passed"| PASS(["Exit 0: CI Gate Passed"])
    GATES -->|"Threshold or Regression Breach"| FAIL(["Exit 1: CI Gate Failed"])

    classDef data fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef eval fill:#1e1b4b,stroke:#a78bfa,color:#ede9fe
    classDef pass fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef fail fill:#450a0a,stroke:#f87171,color:#fee2e2

    class DS,BASE,RESP data
    class RUN,EVAL,JUDGE,REP,GATES eval
    class PASS pass
    class FAIL fail
```

---

## 🧩 Core Technical Subsystems

| Subsystem | Module | Key Responsibilities & Contracts |
| :--- | :--- | :--- |
| **Domain & PII Layer** | [src/transaction.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/transaction.py) | Unified Pydantic V2 `Transaction` entity (`extra="allow"`, `"IP Address"` alias). Masks `TransactionID`, `AccountID`, `DeviceID`, replaces raw IPs with `[PROTECTED_IP]`, and sanitizes text via `PIISanitizer(RedactionStrategy.MASK)`. |
| **Rule Index & Guards** | [embedding_rule_utils.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/embedding_rule_utils.py) | Singleton `InMemoryVectorStore` cache over [data/fraud_rules.json](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/data/fraud_rules.json). Tracks `provider`, `model`, `dimension`, and `is_operational`. Blocks silent mock fallbacks when `ALLOW_MOCK_FALLBACK=false`. |
| **Anomaly Detector** | [anomaly_detector.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/anomaly_detector.py) | Requests typed `AnomalyDecision` from Ollama (`temperature=0.1`) and exposes `source="llm"`. Falls back offline to 5 calibrated heuristics (`source="heuristic"`) with triggered rule names in `decision_data`. |
| **Hybrid Retriever** | [rag_retriever.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/rag_retriever.py) | Executes Dense + BM25 RRF (`hybrid_search`), degrades safely to BM25-only (`lexical`) or rule checks (`deterministic`), and merges 4 deterministic domain triggers without fabricating similarity scores (`null`). |
| **Audit Explainer** | [llm_explainer.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/llm_explainer.py) | Generates `AuditExplanationOutput` (or structured template fallback) and validates claims with `HallucinationDetector`. Distinguishes `grounded`, `ungrounded` (suppressed), and `unevaluated`. |
| **Pipeline Orchestrator** | [src/process_function.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/process_function.py) | Async coordinator `process_transaction_async` (with sync wrapper `process_transaction`) wrapped in `trace_span("process_transaction")` with masked ID logging. |
| **RAG Evaluator** | [rag_evaluator.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/fraud_detection_service/rag_evaluator.py) | Evaluates `GoldenDataset` ([fraud_eval_dataset.json](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/data/fraud_eval_dataset.json)) against retrieval and generation quality gates with `OllamaLLMJudge` support. |
| **Analytics Dashboard** | [src/app_fraude.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/app_fraude.py) | Multi-tab Streamlit dashboard (*Overview*, *Cybersecurity & Fraud*, *Customer Insights*) for `.jsonl` exploration, US state choropleth hotspots, and transaction rationale inspection. |

### Deterministic Financial Triggers

In addition to semantic/lexical matching across all 9 rules in [data/fraud_rules.json](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/data/fraud_rules.json), two layers enforce deterministic guarantees:

- **`AnomalyDetector` Offline Heuristics** (active when LLM inference is unavailable):
  - `balance_drain_over_75_percent`: `AccountBalance > 0` and `TransactionAmount / AccountBalance > 0.75` and `TransactionAmount > 1000`
  - `multiple_failed_logins_rapid_duration`: `LoginAttempts >= 3` and `TransactionDuration < 40`
  - `high_amount_untrusted_device_or_logins`: `TransactionAmount > 3000` and (`"unknown"` in `DeviceID` or `LoginAttempts >= 2`)
  - `high_amount_express_transaction`: `TransactionAmount > 2500` and `TransactionDuration < 15`
  - `young_customer_high_risk_balance_ratio`: `CustomerAge < 25` and `TransactionAmount > 1500` and (`AccountBalance < 500` or `TransactionAmount / AccountBalance > 0.60`)
- **`RAGRetriever` Deterministic Audit Rules** (always evaluated on suspicious transactions; `similarity_score: null` unless also matched by RAG):
  - `RULE_006_LARGE_PERCENTAGE_OF_ACCOUNT_BALANCE`: `AccountBalance > 0` and `TransactionAmount / AccountBalance > 0.70`
  - `RULE_003_MULTIPLE_FAILED_LOGIN_ATTEMPTS`: `LoginAttempts >= 3`
  - `RULE_001_HIGH_VALUE_UNUSUAL_CATEGORY`: `TransactionAmount >= 2000`
  - `RULE_005_UNUSUAL_DEVICE_OR_CHANNEL`: `"unknown"` in `DeviceID`

### Evaluation Quality Gates (`rag-evaluation-framework`)

| Gate Set | Metric | Default Threshold | Scope |
| :--- | :--- | :--- | :--- |
| **Retrieval Gates** | `recall@5` | `>= 0.85` | Always evaluated on `GoldenDataset` |
| **Retrieval Gates** | `mrr` | `>= 0.75` | Always evaluated on `GoldenDataset` |
| **Retrieval Gates** | `ndcg@5` | `>= 0.65` | Graded relevance (`relevance_scores`) |
| **Generation Gates** | `faithfulness` | `>= 0.75` | Enabled when `--with-judge` / `LLMJudge` is passed |
| **Generation Gates** | `answer_relevancy` | `>= 0.70` | Enabled when `--with-judge` / `LLMJudge` is passed |

---

## ⚙️ Configuration Reference

All settings are centralized in [src/config.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/src/config.py) and can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENVIRONMENT` (or `ENV`) | `development` | Set to `production` / `prod` to disable silent mock embedding fallbacks. |
| `EMBEDDING_PROVIDER` | `ollama` | Embedding provider passed to `EmbeddingFactory.create` (`ollama`, `openai`, `gemini`, `mock`). |
| `EMBEDDING_MODEL_NAME` | `nomic-embed-text` | Embedding model identifier (also reads lowercase `embedding_model_name`). |
| `LLM_MODEL_NAME` | `llama3.1` | Ollama chat/structured model identifier (also reads lowercase `llm_model_name`). |
| `LLM_TEMPERATURE` | `0.5` | Sampling temperature for `LLMExplainer` (also reads `llm_model_temperature`). |
| `RAG_TOP_K_RULES` | `3` | Maximum top-$k$ rules requested from `hybrid_search` / BM25 per transaction. |
| `ALLOW_MOCK_FALLBACK` | `true` (dev) / `false` (prod) | Explicit control over `MockEmbeddingProvider` fallback when provider fails. |

---

## 📡 REST API Specification

The FastAPI service in [main_api.py](file:///c:/Users/rkens/Project/Personal/intelligent-fraud-detection-system-rag/main_api.py) is initialized with `common_framework.api.app.create_app`, providing CORS middleware, exception handlers, and operational probes.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata, version, and active model configuration. |
| `GET` | `/health` | Inspects fraud rule index state (`healthy` vs `degraded` if rules are missing/empty), cached count, provider, and model. |
| `POST` | `/process-transaction/` | Validates input with `TransactionSchema` and returns `FraudAnalysisResponse` (`200 OK` or `422 Unprocessable Entity`). |
| `GET` | `/healthz`, `/readyz`, `/metrics`, `/docs` | Framework-provided liveness, readiness, Prometheus-style metrics, and interactive Swagger UI. |

### Sample Response (`POST /process-transaction/`)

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

### Contract Guarantees

- **`is_grounded`**: Never falsely defaults to `true`. Returns `true` (verified), `false` (rejected by `HallucinationDetector`), or `null` (unevaluated, e.g. normal transactions or empty rule sets).
- **`grounding_status`**: Categorical audit state (`"grounded"`, `"ungrounded"`, or `"unevaluated"`).
- **`retrieval_mode`**: Provenance of rule matching (`"hybrid"`, `"dense"`, `"lexical"`, `"deterministic"`, or `"none"`).
- **`matched_rules_details`**: Deterministic rule activations explicitly set `"similarity_score": null` instead of synthetic constants.

---

## 📁 Repository Structure

```text
intelligent-fraud-detection-system-rag/
├── data/
│   ├── bank_transactions_data_2.csv    # Banking transactions dataset (2,512 records)
│   ├── fraud_rules.json                # Canonical catalog of 9 structured fraud rules
│   ├── fraud_eval_dataset.json         # GoldenDataset for retrieval & regression benchmarking
│   └── processed_transactions.jsonl    # Historical batch-processed sample output
├── screenshots/                        # Dashboard & prompt result captures
├── src/
│   ├── __version__.py                  # Package version (0.1.0)
│   ├── config.py                       # Centralized paths, model settings, and runtime guards
│   ├── transaction.py                  # Unified Transaction schema & PII masking utilities
│   ├── process_function.py             # Async pipeline orchestrator + sync wrapper
│   ├── app_fraude.py                   # Interactive Streamlit analytics dashboard
│   └── fraud_detection_service/
│       ├── embedding_rule_utils.py     # Rule vectorization, singleton cache & provider guards
│       ├── anomaly_detector.py         # Ollama structured classifier + heuristic fallback
│       ├── rag_retriever.py            # Hybrid RAG retriever + compatibility & deterministic checks
│       ├── llm_explainer.py            # Grounded audit explainer + HallucinationDetector
│       └── rag_evaluator.py            # Evaluation runner, OllamaLLMJudge & QualityGates CLI
├── tests/
│   ├── test_pipeline.py                # End-to-end, API contract, privacy & degradation tests
│   └── test_rag_evaluation.py          # Golden dataset, quality gate & regression tests
├── main_api.py                         # FastAPI service entrypoint
├── app_main.py                         # Exploratory data analysis script
├── app_main.ipynb                      # Exploratory data analysis notebook
├── requirements.txt                    # Python dependencies
├── CHANGELOG.md                        # Release history
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

```bash
export ENVIRONMENT="production"         # Disables silent mock fallbacks
export EMBEDDING_PROVIDER="ollama"      # "ollama", "openai", "gemini", or "mock"
export EMBEDDING_MODEL_NAME="nomic-embed-text"
export LLM_MODEL_NAME="llama3.1"
```

### 3. Run Automated Tests

```bash
python -m pytest tests/ -v
```

### 4. Run RAG Evaluation & Quality Gates

```bash
# Deterministic retrieval metrics & quality gates (offline-safe)
python -m src.fraud_detection_service.rag_evaluator

# Include Ollama LLM-as-a-Judge (faithfulness & answer_relevancy) and save baseline
python -m src.fraud_detection_service.rag_evaluator --with-judge --save-report eval_report.json

# Run regression check against a saved baseline
python -m src.fraud_detection_service.rag_evaluator --baseline eval_report.json
```

### 5. Launch REST API

```bash
python -m uvicorn main_api:app --reload --port 8000
```

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health probe: [http://localhost:8000/health](http://localhost:8000/health)

### 6. Launch Streamlit Dashboard

```bash
python -m streamlit run src/app_fraude.py
```

---

## 📄 License & Author

Developed for architectural and demonstration purposes by **Rael Corrales**. Released under the MIT License.
