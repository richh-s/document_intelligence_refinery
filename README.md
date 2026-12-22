# Document Intelligence Refinery

A robust, multi-strategy document intelligence system designed for precise triage, extraction, and semantic chunking of diverse PDF documents. 

It intelligently routes documents to the most cost-effective extraction strategy and provides an agentic RAG system with mathematically verifiable provenance.

## 🚀 Key Features

*   **Intelligent Triage**: Automatically detects document types (Financial, Legal, Survey) and Layout Complexity.
*   **Multi-Strategy Extraction**: Routes to Strategy A (pdfplumber), B (docling), or C (Vision VLMs) based on triage.
*   **PageIndex Navigation**: High-level hierarchical indexing of document sections for efficient retrieval.
*   **Agentic Query Interface**: A LangGraph agent that routes queries to either structured SQL (Quantitative) or semantic Vector (Conceptual) backends.
*   **Audit Mode**: Third-party verification of agent claims using LLM-based auditing and deterministic fallback checks.
*   **Provenance Enforcement**: Every answer is strictly cited with `document_name`, `page_number`, and `bounding_boxes`.

## 🛠️ Architecture

1.  **Triage Agent**: Determines the origin (Digital vs. Scanned) and Domain.
2.  **Extraction Logic**: Implements 5 chunking rules (Text, Table, List, Figure, Header) via `ChunkingEngine`.
3.  **Indexing Engine**: Builds the `PageIndex` tree and populates `RefineryVectorStore` (ChromaDB) and `FactTableStore` (SQLite).
4.  **Query Agent**: Orchestrates retrieval and synthesis with mandatory source verification.

## 📦 Setup Instructions

### 1. Prerequisites
- **Python 3.11+**
- **Virtual Environment** (e.g., `.venv`)

### 2. Installation
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3. Environment Configuration
Create a `.env` file with your OpenRouter credentials:
```env
OPENROUTER_API_KEY="your-sk-or-v1-key-here"
```

## 🎮 How to Test

### 1. Extraction Pipeline (Phase 2 & 3)
Run the orchestrator to process your PDFs and create LDUs:
```bash
PYTHONPATH=src python scripts/run_phase2.py
```

### 2. Manual Query Interface (Phase 4 & 5)
Interactive manual testing via the terminal:
```bash
# Ask a conceptual question (Vector)
PYTHONPATH=src python scripts/ask.py "Who prepared the report?"

# Ask a quantitative question (SQL)
PYTHONPATH=src python scripts/ask.py "What is the report_year?"
```

### 3. Automated Tests
```bash
pip install -e ".[dev]"

# Full suite (the `slow` tests download a small embedding model on first run)
PYTHONPATH=src pytest

# What CI runs on every push (see .github/workflows/ci.yml)
PYTHONPATH=src pytest -m "not slow"
```

Notable tests:
- `tests/agents/test_provenance_enforcement.py`: no citations means a refusal; SQL injection attempts are inert; end-to-end graph routing.
- `tests/indexing/test_fact_table_queries.py`: the fact table only runs single read-only `SELECT`s (shape check + SQLite authorizer).
- `tests/chunking/`: table header repetition on split, cross-reference linking, bounding-box and token-count validation.

### 4. Retrieval Evaluation
Compares vector-only, PageIndex-only and hybrid retrieval on a hand-labelled question set (hit@k, hit@1, MRR). Write the questions first; see [eval/README.md](eval/README.md).
```bash
PYTHONPATH=src python scripts/evaluate_retrieval.py --k 5
```

## 📊 Project Status

**Measured** (`.refinery/extraction_ledger.jsonl`): all four corpus documents (60–161 pages) were extracted by the local MinerU strategy at $0 model cost, with confidence 0.85–0.99 and 3–30 minutes per document. Strategies A (pdfplumber) and C (vision) are implemented and unit-tested but were not triggered by this corpus.

**Known limitations**
- Triage's column detector over-counts columns, so every corpus document was routed past the cheap pdfplumber strategy.
- Query routing is a keyword heuristic, and SQL query translation is a placeholder (it matches the last word of the question).
- Confidence weights and escalation thresholds are set by judgement, not calibrated on labelled data.
- OCR accuracy and retrieval quality have not been measured yet; the retrieval evaluation harness is in place and needs a labelled question set.

See section 6 of [final_project_report.md](final_project_report.md) for details and fixes.

## 📂 Artifacts
The application generates the following deterministic artifacts in the `.refinery/` directory:
- `.refinery/extraction_ledger.jsonl`: Full performance and confidence logs.
- `.refinery/pageindex/`: JSON representation of document hierarchies.
- `.refinery/extracted/`: Structured JSON output of raw extractions.
- `.refinery/facts.db`: Persistent SQLite store for quantitative data.
- `.refinery/ldus_sample.json`: Exported Logical Document Units for rubric validation.

