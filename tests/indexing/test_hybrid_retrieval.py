"""Real ChromaDB + embedding round trip. Downloads all-MiniLM-L6-v2 on first run."""

import pytest

from agents.indexer import PageIndexNode
from config import PipelineConfig
from indexing.query import HybridRetriever
from indexing.vector_store import RefineryVectorStore
from models.ldu import BoundingBox, LDUMetadata, LogicalDocumentUnit

pytestmark = pytest.mark.slow


def _ldu(content: str, section: str, h: str, page: int = 1) -> LogicalDocumentUnit:
    return LogicalDocumentUnit(
        content=content,
        chunk_type="text",
        page_refs=[page],
        bounding_box=BoundingBox(x0=0, y0=0, x1=1, y1=1),
        parent_section=section,
        token_count=len(content.split()),
        content_hash=h,
        metadata=LDUMetadata(document_name="doc.pdf"),
    )


@pytest.fixture
def store(tmp_path):
    return RefineryVectorStore(PipelineConfig(VECTOR_DB_PATH=str(tmp_path)))


def test_ingestion_and_retrieval(store):
    store.ingest_ldus([
        _ldu("The quarterly revenue reached $50M in Q2.", "sec_1", "h1"),
        _ldu("Our primary focus is safety procedures and risk management.", "sec_2", "h2", page=2),
    ])
    results = store.query_ldus(query="financial revenue", top_k=1)
    assert [r["id"] for r in results] == ["h1"]
    assert results[0]["metadata"]["page_refs"] == "[1]"


def test_section_filter_restricts_search(store):
    store.ingest_ldus([
        _ldu("The quarterly revenue reached $50M in Q2.", "sec_1", "h1"),
        _ldu("Revenue from safety equipment was small.", "sec_2", "h2"),
    ])
    results = store.query_ldus(query="revenue", section_ids=["sec_2"], top_k=5)
    assert [r["id"] for r in results] == ["h2"]


def test_hybrid_retriever_uses_pageindex(store):
    store.ingest_ldus([
        _ldu("Financial earnings detail goes here.", "sec_1", "h1"),
        _ldu("Staff training schedule for the year.", "sec_2", "h2"),
    ])
    store.ingest_page_index([
        PageIndexNode(section_id="sec_1", title="Financial Quarter Review",
                      summary="Q3 financial earnings and revenue streams."),
        PageIndexNode(section_id="sec_2", title="Human Resources",
                      summary="Training and staffing."),
    ])
    results = HybridRetriever(store).retrieve(query="earnings", top_section_k=1, top_chunk_k=1)
    assert results[0]["id"] == "h1"
    assert results[0]["metadata"]["parent_section"] == "sec_1"


def test_duplicate_chunks_do_not_break_ingest(store):
    # Same content_hash twice used to make Chroma reject the whole batch.
    dup = _ldu("Repeated header block.", "sec_1", "same_hash")
    store.ingest_ldus([dup, dup, _ldu("Other text.", "sec_1", "h2")])
    assert store.chunks_collection.count() == 2
