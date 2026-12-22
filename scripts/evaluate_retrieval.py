#!/usr/bin/env python3
"""Retrieval evaluation: does PageIndex-guided search find the right page?

Compares three retrieval methods on a hand-labelled question set:

  vector_only     plain top-k vector search over all chunks (baseline)
  pageindex_only  pick top sections from the PageIndex, search only inside them
  hybrid          HybridRetriever: PageIndex results merged with global results

A question counts as a hit@k if any of the top-k chunks comes from the
expected document AND one of the expected pages.

Usage
-----
  # 1. Write questions in eval/retrieval_questions.json (see eval/README.md).
  #    To read a page's extracted text while writing them:
  PYTHONPATH=src python scripts/evaluate_retrieval.py --show-page "CBE ANNUAL REPORT 2023-24.pdf" 73

  # 2. Run (first run builds a fresh index under .refinery/eval_index/):
  PYTHONPATH=src python scripts/evaluate_retrieval.py --k 5

  # Optional: LLM section summaries for the PageIndex (needs OPENROUTER_API_KEY);
  # default is extractive summaries (section title + first words), which is
  # free and deterministic.
  PYTHONPATH=src python scripts/evaluate_retrieval.py --rebuild --llm-summaries
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agents.chunker import ChunkingEngine  # noqa: E402
from agents.indexer import PageIndexBuilder, PageIndexNode  # noqa: E402
from config import PipelineConfig  # noqa: E402
from indexing.query import HybridRetriever  # noqa: E402
from indexing.vector_store import RefineryVectorStore  # noqa: E402
from models.extracted_document import ExtractedDocument  # noqa: E402
from models.ldu import LogicalDocumentUnit  # noqa: E402

EXTRACTED_DIR = ROOT / ".refinery" / "extracted"
PROFILES_DIR = ROOT / ".refinery" / "profiles"
INDEX_DIR = ROOT / ".refinery" / "eval_index"
RESULTS_PATH = ROOT / ".refinery" / "eval" / "retrieval_results.json"
DEFAULT_QUESTIONS = ROOT / "eval" / "retrieval_questions.json"
BATCH = 1000


def word_tokenizer(text: str) -> int:
    return len(text.split())


# --- Corpus ------------------------------------------------------------------

def load_corpus() -> dict[str, ExtractedDocument]:
    """Map file name -> ExtractedDocument for every extraction on disk."""
    corpus = {}
    for path in sorted(EXTRACTED_DIR.glob("*.json")):
        doc_hash = path.stem
        profile = PROFILES_DIR / f"{doc_hash}.json"
        name = json.loads(profile.read_text())["file_name"] if profile.exists() else f"{doc_hash}.pdf"
        data = json.loads(path.read_text())
        corpus[name] = ExtractedDocument.model_validate(data["document"])
    return corpus


def show_page(corpus: dict[str, ExtractedDocument], doc_name: str, page_no: int) -> None:
    doc = corpus.get(doc_name)
    if doc is None:
        sys.exit(f"Unknown document {doc_name!r}. Available: {sorted(corpus)}")
    page = next((p for p in doc.pages if p.page_number == page_no), None)
    if page is None:
        sys.exit(f"{doc_name} has no page {page_no}.")
    print(f"=== {doc_name}, page {page_no} ===\n")
    for block in sorted(page.text_blocks, key=lambda b: b.reading_order):
        print(block.text.strip(), "\n")
    for table in page.tables:
        print(table.markdown, "\n")


# --- Index -------------------------------------------------------------------

def extractive_nodes(ldus: list[LogicalDocumentUnit]) -> list[PageIndexNode]:
    """Free, deterministic PageIndex: title = section header, summary = first 60 words."""
    sections: dict[str, dict[str, Any]] = {}
    for ldu in ldus:
        sid = ldu.parent_section
        if not sid:
            continue
        s = sections.setdefault(sid, {"title": None, "text": [], "pages": set()})
        if ldu.chunk_type == "header" and s["title"] is None:
            s["title"] = ldu.content
        s["text"].append(ldu.content)
        s["pages"].update(ldu.page_refs)
    return [
        PageIndexNode(
            section_id=sid,
            title=s["title"] or "Untitled section",
            summary=" ".join(" ".join(s["text"]).split()[:60]),
            page_start=min(s["pages"]),
            page_end=max(s["pages"]),
        )
        for sid, s in sections.items()
    ]


def flatten(nodes: list[PageIndexNode]) -> list[PageIndexNode]:
    out = []
    for n in nodes:
        out.append(n)
        out.extend(flatten(n.child_sections))
    return out


def build_index(corpus: dict[str, ExtractedDocument], llm_summaries: bool) -> dict[str, Any]:
    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    store = RefineryVectorStore(PipelineConfig(VECTOR_DB_PATH=str(INDEX_DIR)))
    engine = ChunkingEngine(tokenizer_fn=word_tokenizer)
    builder = PageIndexBuilder(api_key=os.getenv("OPENROUTER_API_KEY", "")) if llm_summaries else None
    stats = {"documents": {}, "summary_mode": "llm" if llm_summaries else "extractive"}

    for i, (name, doc) in enumerate(corpus.items()):
        ldus = engine.process_document(doc)
        for ldu in ldus:
            ldu.metadata.document_name = name
            # ChunkingEngine numbers sections per document (section_0, ...),
            # so prefix with a document index to keep IDs unique corpus-wide.
            if ldu.parent_section:
                ldu.parent_section = f"d{i}:{ldu.parent_section}"

        nodes = builder.build_index(ldus) if builder else []
        if builder and not nodes:
            sys.exit("LLM PageIndex build returned nothing (missing key or API error).")
        nodes = flatten(nodes) if nodes else extractive_nodes(ldus)

        for start in range(0, len(ldus), BATCH):
            store.ingest_ldus(ldus[start:start + BATCH])
        for start in range(0, len(nodes), BATCH):
            store.ingest_page_index(nodes[start:start + BATCH])
        stats["documents"][name] = {"chunks": len(ldus), "sections": len(nodes)}
        print(f"  indexed {name}: {len(ldus)} chunks, {len(nodes)} sections")

    (INDEX_DIR / "build_info.json").write_text(json.dumps(stats, indent=2))
    return stats


# --- Evaluation --------------------------------------------------------------

def load_questions(path: Path) -> list[dict[str, Any]]:
    questions = json.loads(path.read_text())
    problems = []
    for i, q in enumerate(questions):
        if "TODO" in json.dumps(q):
            problems.append(f"#{i}: still contains TODO")
        if not q.get("question") or not q.get("document") or not q.get("expected_pages"):
            problems.append(f"#{i}: needs question, document and expected_pages")
    if problems:
        sys.exit("Fix the question file first (see eval/README.md):\n  " + "\n  ".join(problems))
    return questions


def first_hit_rank(results: list[dict], q: dict) -> int | None:
    expected = set(q["expected_pages"])
    for rank, r in enumerate(results, start=1):
        meta = r["metadata"]
        if meta.get("document_name") != q["document"]:
            continue
        pages = set(json.loads(meta.get("page_refs", "[]")))
        if pages & expected:
            return rank
    return None


def run_methods(store: RefineryVectorStore, query: str, k: int) -> dict[str, list[dict]]:
    sections = store.query_page_index(query, top_k=3)
    section_ids = [s["id"] for s in sections]
    pageindex_only = store.query_ldus(query, section_ids=section_ids, top_k=k) if section_ids else []
    return {
        "vector_only": HybridRetriever(store).retrieve_global_only(query, top_k=k),
        "pageindex_only": pageindex_only,
        "hybrid": HybridRetriever(store).retrieve(query, top_section_k=3, top_chunk_k=k)[:k],
    }


def evaluate(questions: list[dict], k: int) -> dict[str, Any]:
    store = RefineryVectorStore(PipelineConfig(VECTOR_DB_PATH=str(INDEX_DIR)))
    methods = ["vector_only", "pageindex_only", "hybrid"]
    per_question = []
    for q in questions:
        results = run_methods(store, q["question"], k)
        ranks = {m: first_hit_rank(results[m], q) for m in methods}
        per_question.append({"question": q["question"], "document": q["document"],
                             "expected_pages": q["expected_pages"], "first_hit_rank": ranks})

    summary = {}
    n = len(questions)
    for m in methods:
        ranks = [row["first_hit_rank"][m] for row in per_question]
        summary[m] = {
            f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
            "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        }
    return {"summary": summary, "per_question": per_question}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rebuild", action="store_true", help="rebuild the eval index from .refinery/extracted")
    ap.add_argument("--llm-summaries", action="store_true", help="use LLM PageIndex summaries (needs API key)")
    ap.add_argument("--show-page", nargs=2, metavar=("DOCUMENT", "PAGE"), help="print a page's extracted text")
    args = ap.parse_args()

    corpus = load_corpus()
    if args.show_page:
        show_page(corpus, args.show_page[0], int(args.show_page[1]))
        return

    questions = load_questions(args.questions)

    if args.rebuild or not (INDEX_DIR / "build_info.json").exists():
        print("Building evaluation index...")
        build_info = build_index(corpus, args.llm_summaries)
    else:
        build_info = json.loads((INDEX_DIR / "build_info.json").read_text())

    report = evaluate(questions, args.k)
    report["config"] = {
        "k": args.k,
        "n_questions": len(questions),
        "embedding_model": PipelineConfig().EMBEDDING_MODEL,
        "summary_mode": build_info["summary_mode"],
        "index": build_info["documents"],
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    print(f"\n{len(questions)} questions, k={args.k}, PageIndex summaries: {build_info['summary_mode']}\n")
    print(f"{'method':<16}{'hit@' + str(args.k):>8}{'hit@1':>8}{'MRR':>8}")
    for m, s in report["summary"].items():
        print(f"{m:<16}{s[f'hit@{args.k}']:>8.2f}{s['hit@1']:>8.2f}{s['mrr']:>8.2f}")
    misses = [r for r in report["per_question"] if r["first_hit_rank"]["hybrid"] is None]
    if misses:
        print(f"\nMissed by hybrid ({len(misses)}):")
        for r in misses:
            print(f"  - {r['question']}  [{r['document']} p.{r['expected_pages']}]")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
