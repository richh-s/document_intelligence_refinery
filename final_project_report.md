# Document Intelligence Refinery: Final Project Report

**Author**: Rahel Samson  
**Date**: March 7, 2026 · **Revised**: December 22, 2026 (corrected figures, added measured results and post-review findings)

This report documents the end-to-end implementation of the Document Intelligence Refinery, an extraction and agentic RAG pipeline for Ethiopian financial and regulatory documents.

> **About the numbers in this report.** Every figure below is either produced by code in this repository (with the file named) or explicitly labelled as an estimate. An earlier version of this report included extraction-quality percentages and a financial-value comparison table that were not produced by any script in the repo; those have been removed.

---

## 1. Domain Analysis & Strategy Decision Tree

PDF structures are not monolithic. The corpus has **four documents, one per class**, chosen to stress different extraction failure modes.

### Document Classes & Corpus Evidence
| Class | Corpus document | Pages | Characteristics | Failure mode observed |
| :--- | :--- | ---: | :--- | :--- |
| **Native Financial** | `CBE ANNUAL REPORT 2023-24.pdf` | 161 | Dense multi-column, image-only cover pages | Column bleed when using pdfplumber (page 14) |
| **Scanned Audit** | `Audit Report - 2023.pdf` | 95 | Text cover page, then scanned pages | pdfplumber returns 0 characters (page 3) |
| **Table-Heavy Fiscal** | `tax_expenditure_ethiopia_2021_22.pdf` | 60 | Multi-line table headers | Header truncation (Table 5, page 21) |
| **Mixed Assessment** | `fta_performance_survey_final_report_2022.pdf` | 155 | Text mixed with infographics | Infographic text split into fragments (page 48) |

---

## 2. Pipeline Architecture & Data Flow

The system transforms raw PDF bytes into Logical Document Units (LDUs) across five typed stages.

```mermaid
graph TD
    A[Raw PDF Ingest] --> B[Triage Agent]
    B -- DocumentProfile --> C{Strategy Router}

    C -- Strategy A --> D[FastText / pdfplumber]
    C -- Strategy B --> E[MinerU Layout/OCR]
    C -- Strategy C --> F[Vision / GPT-4o-mini]

    D -- "Conf < 0.85" --> E
    E -- "Conf < 0.70 or error/OOM" --> F

    D & E & F -- ExtractedDocument --> G[Chunking Engine]

    subgraph "Chunk validation"
        G --> G1[Table & List Integrity]
        G --> G2[Header Propagation]
        G --> G3[Spatial Provenance]
    end

    G1 & G2 & G3 -- Validated LDUs --> H((Indexing Layer))

    H --> I[SQLite FactTable]
    H --> J[ChromaDB VectorStore]
    H --> K[PageIndex Tree]

    L[User Query] --> M[LangGraph Query Agent]
    M --> N{Query Classifier}

    N -- Quantitative --> I
    N -- Conceptual --> K
    K --> J

    I & J -- Context + provenance --> O[Answer Synthesis]
    O -- "No citations -> refuse" --> P[Cited Answer]
    P -.-> Q[Optional Claim Auditor]
```

### Stage Typed Interfaces
| Stage | Input Type | Output Type | Code |
| :--- | :--- | :--- | :--- |
| **Triage** | PDF path | `DocumentProfile` | `src/agents/triage.py` |
| **Extraction** | `DocumentProfile` | `ExtractedDocument` | `src/agents/extractor.py` |
| **Chunking** | `ExtractedDocument` | `List[LogicalDocumentUnit]` | `src/agents/chunker.py` |
| **PageIndex** | `List[LogicalDocumentUnit]` | `List[PageIndexNode]` (tree) | `src/agents/indexer.py` |
| **Query Agent** | query string | `AgentState` with cited answer | `src/agents/query_agent.py` |

### Provenance Threading
Provenance is threaded through every stage rather than added at the end:

*   **Extraction**: each text block, table and figure carries a normalised bounding box and page number.
*   **Chunking**: each LDU gets a SHA-256 `content_hash` over `text + bbox + page_refs + chunk_type` (bbox rounded to 4 decimals so float noise does not change the hash).
*   **Query**: answers list, for every source, the document name, page, and `content_hash`. Facts answered from SQL cite the hash of the LDU they were extracted from. If there are no sources, the agent refuses to answer.

---

## 3. Extraction Strategy Decision Tree

Triage is rule-based on purpose: it is free, fast, deterministic and explainable, and there was no labelled data to train a classifier.

```mermaid
graph TD
    A[PDF] --> B[Sample 5 pages: first 2, middle, last 2]
    B --> C[Per page: digital score from weighted signals]
    C --> D{"score >= 0.6 digital<br/>score <= 0.4 scanned<br/>else ambiguous"}
    D --> E{Page vote}
    E -- all digital --> F[DIGITAL_NATIVE]
    E -- all scanned --> G[SCANNED]
    E -- both --> H[MIXED]
    B --> I[Layout signals: columns, tables, graphic groups, fonts, line spacing]
    I --> J[SINGLE_COLUMN / MULTI_COLUMN / TABLE_HEAVY / FIGURE_HEAVY / MIXED]
    F & J --> K{Digital and single column?}
    K -- yes --> L[Strategy A]
    K -- no --> M[Strategy B]
    G & H --> M
    L -. "conf < 0.85" .-> M
    M -. "conf < 0.70 / error / OOM" .-> N[Strategy C, budget-capped]
```

### Decision Signals Used by Triage
Per sampled page (`src/detectors/origin.py`, weights in `src/config.py`):

| Signal | Weight | Digital page | Scanned page |
| :--- | ---: | :--- | :--- |
| Ink density (character area / page area) | 0.35 | ~2–15% | ~0% |
| Whitespace ratio | 0.25 | normal | near 100% |
| Image ratio (image area / page area) | 0.20 | low | near 100% |
| Font presence | 0.10 | ≥ 1 font | none |
| Vector shapes (lines/rects/curves) | 0.10 | many | few |

Layout (`src/detectors/layout.py`) uses five normalised signals (font count, clustered graphic groups, line-height variance, column estimate, pdfplumber table count) and picks the strongest category, returning `MIXED` when several are strong and none clearly wins.

Escalation thresholds (`src/agents/extractor.py`): Strategy A escalates below 0.85 confidence; Strategy B escalates below 0.70, on exception, or on `MemoryError`.

---

## 4. Cost-Quality Tradeoff Analysis

### Measured: the logged corpus run
From `.refinery/extraction_ledger.jsonl` joined with `.refinery/profiles/`:

| Document | Pages | Triage result | Strategy | Confidence | Wall time | Cost |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| CBE Annual Report 2023-24 | 161 | mixed / multi-column | B (MinerU) | 0.98 | 10.6 min | $0.00 |
| Tax Expenditure 2021-22 | 60 | digital / multi-column | B (MinerU) | 0.87 | 3.4 min | $0.00 |
| FTA Performance Survey | 155 | digital / multi-column | B (MinerU) | 0.85 | 9.6 min | $0.00 |
| Audit Report 2023 | 95 | mixed / figure-heavy | B (MinerU) | 0.99 | 30.1 min | $0.00 |

All four documents were routed directly to Strategy B and succeeded there, so **Strategy A and Strategy C were not exercised in the logged run**; their escalation paths are covered by unit tests. The scanned Audit Report is the slowest because every page goes through OCR. Confidence here is MinerU's own weighted signal score (see below), not a measured accuracy.

### Confidence score
`confidence = 0.4·completeness + 0.3·layout_consistency + 0.2·structural_fidelity + 0.1·ocr_quality`, each in [0, 1]. The weights were set by judgement and have not been calibrated against labelled data (see Section 6).

### Budget guard (Strategy C)
`src/strategies/vision.py` estimates the cost of the first batch before calling the vision model and raises `BudgetExceededError` if it exceeds the per-document cap ($0.05). During processing it stops before any batch that would cross the cap, returns the pages already extracted as a `PartialExtractionResult`, and sets `requires_human_review`.

### Scaling estimate (not measured)
Using the estimator's own assumptions in `src/strategies/vision.py` (GPT-4o-mini at $0.15 / $0.60 per million input/output tokens, ~2,000 input and ~500 output tokens per page), vision costs about **$0.0006 per page**. For 1,000 documents of 100 pages: vision-first ≈ **$60**; local-first with ~5% of documents escalating to vision ≈ **$3**. The trade-off is time: local MinerU took 3–30 minutes per document on the development machine.

Note that a 100-page document costs about $0.06 by this estimate, which is above the $0.05 per-document cap, so Strategy C would stop after roughly 80 pages and return a partial result flagged for review. The cap should scale with page count if long documents are expected to reach Strategy C.

---

## 5. Extraction & Retrieval Quality

### What has been measured
*   Extraction confidence per document (table above).
*   Chunking rules and provenance are enforced by `ChunkValidator` and covered by the test suite (`pytest`, 125 tests).

### What has not yet been measured
*   **OCR accuracy** (e.g. word error rate against hand-typed pages).
*   **Table structure accuracy** against hand-checked tables.
*   **Retrieval quality.** `scripts/evaluate_retrieval.py` compares vector-only, PageIndex-only and hybrid retrieval on a hand-labelled question set (`eval/retrieval_questions.json`, reporting hit@k, hit@1 and MRR). The question set still needs to be written; results will be saved to `.refinery/eval/retrieval_results.json`.

---

## 6. Failure Analysis & Iterative Refinement

### Case 1: Silent MinerU fallback (during development)
*   **Symptom**: Strategy B kept producing low-confidence results and escalating; the ledger showed confidence around 0.63.
*   **Cause**: MinerU's OCR model weights were not installed, so it fell back silently instead of failing loudly.
*   **Fix**: installed the missing weights. In the committed run, MinerU reaches 0.85–0.99 confidence on all four documents. (The 0.63 "before" value was observed during development and is not in the committed ledger.)

### Post-submission review findings
A later review of the code and artifacts found the following; fixes are in the commit history.

| Finding | Evidence | Status |
| :--- | :--- | :--- |
| **Column detector over-triggers.** It counts every gap > 20px between word start positions across the whole page, so indentation and table cells look like columns. All four documents were labelled multi-column, which is why none were tried with Strategy A. | `.refinery/profiles/*.json`: `detected_text_columns = 3` for every document | Open: cluster word positions per line and tune on hand-labelled pages |
| **Image-only cover pages count as "scanned"**, so the mostly-digital CBE report is labelled `mixed`. | CBE profile: pages 1–2 scored 0.27–0.29 | Open: ignore cover pages or treat image-only pages as neutral |
| **Duplicate chunk hashes broke indexing.** Identical blocks produce identical `content_hash`es and ChromaDB rejects the whole batch. The committed vector index contains only one of the four documents. | Reproduced by `scripts/evaluate_retrieval.py` | Fixed: exact duplicates dropped before ingest; regression test added |
| **PageIndex navigation was a placeholder** returning hard-coded section IDs that matched no chunks, so PageIndex-guided search always returned nothing. | Old `pageindex_navigate_node` | Fixed: queries the real PageIndex, falls back to global search |
| **SQL lookup built queries with string formatting** (injectable). | Old `structured_query_node` | Fixed: bound parameters plus a read-only SQLite authorizer; tests added |
| **Section IDs restart per document** (`section_0`, …), so they collide when several documents share an index. | `ChunkingEngine` numbering | Worked around in the evaluation index; open in the main pipeline |

### Remaining Limitations
*   Extremely low-resolution scans (< 150 DPI) and stamps overlapping table cells.
*   The vision budget guard can stop very long, complex documents before they finish (partial result, flagged for review).
*   Query routing uses a keyword list; questions are misrouted when wording doesn't match it.
*   SQL query translation matches only the last word of the question against fact names.
*   Confidence weights and escalation thresholds are not calibrated.

---

## 7. Query Processing & Agentic Retrieval

The query agent is a LangGraph state graph (`build_app` in `src/agents/query_agent.py`) with a typed `AgentState`.

```mermaid
graph TD
    UserQuery[User Query] --> Classifier[Keyword Classifier]
    Classifier -->|Quantitative| SQL[FactTable lookup, parameterised]
    Classifier -->|Conceptual| PIN[PageIndex: top-3 sections]
    PIN --> VS[Vector search in those sections]
    VS -. nothing found .-> GLOBAL[Global vector search]
    SQL --> Synthesis[Answer synthesis]
    VS --> Synthesis
    GLOBAL --> Synthesis
    Synthesis -->|no provenance| Refuse[Refuse to answer]
    Synthesis -->|provenance| Final[Answer + citations]
```

`ClaimAuditor` (`src/agents/audit_mode.py`) can then ask an LLM whether a claim is supported by the cited text; if the call or JSON parsing fails it falls back to an exact-substring check.

---

## 8. Semantic Chunking

### Chunk rules
1.  **Table integrity**: table chunks must be markdown tables; when a table is too large it is split by rows and the header is repeated in every piece.
2.  **Header propagation**: each chunk records the section it belongs to.
3.  **List integrity**: lists are split only at item boundaries.
4.  **Context preservation**: continuation chunks carry a `[Context: …]` prefix.
5.  **Spatial provenance**: bounding boxes are normalised to [0, 1] with `x0 ≤ x1`, `y0 ≤ y1`, and page references are required.

Cross-references such as "see Table 3" are linked to the matching chunk when found and otherwise flagged as dangling.

### PageIndex Tree
Sections are nested into a tree from their IDs (`section_1.1` → `section_1`). Each node stores a title, summary, page span, `key_entities` and `data_types_present`. Summaries come from an LLM (via OpenRouter) when an API key is available.

---

## 9. Conclusion

The refinery shows that a local-first design (rule-based triage, layout-aware local extraction, and a budget-capped paid fallback) can process a mixed corpus of digital and scanned financial documents at zero model cost, with every chunk traceable to a page and bounding box. The main open work is measurement: a labelled retrieval set, OCR accuracy checks, and calibrating the triage and confidence thresholds, starting with the column detector.
