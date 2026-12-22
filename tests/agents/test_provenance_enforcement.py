from unittest.mock import MagicMock

import pytest

from agents.query_agent import (
    REFUSAL,
    AgentState,
    build_app,
    run_query,
    semantic_search_node,
    structured_query_node,
    synthesize_answer,
)
from indexing.fact_table import Fact, FactTableStore


def _state(q: str = "What is the revenue?", **kw) -> AgentState:
    return AgentState(query=q, original_query=q, **kw)


@pytest.fixture
def fact_table(tmp_path):
    ft = FactTableStore(db_path=str(tmp_path / "facts.db"))
    ft.ingest_facts("report.pdf", "Cover", "ldu_hash_abc123", [Fact(entity="report_year", value="2022")])
    return ft


def test_no_provenance_means_refusal():
    """Anti-hallucination guardrail: retrieved text without citations is never returned."""
    state = synthesize_answer(_state(retrieved_context="Revenue was $5M", provenance_links=[]))
    assert state.final_answer == REFUSAL
    assert state.failure_mode is True
    assert "$5M" not in state.final_answer


def test_answer_carries_citations():
    links = [{"content_hash": "hash1234567890", "document_name": "Doc1", "page_number": 7}]
    state = synthesize_answer(_state(retrieved_context="Revenue was $5M", provenance_links=links))
    assert "Revenue was $5M" in state.final_answer
    assert "Doc1 (p.7)" in state.final_answer
    assert state.failure_mode is False


def test_sql_fact_cites_its_source_chunk(fact_table):
    state = structured_query_node(_state("What is the report_year?"), fact_table)
    assert "2022" in state.retrieved_context
    assert state.provenance_links[0]["content_hash"] == "ldu_hash_abc123"
    assert state.provenance_links[0]["document_name"] == "report.pdf"


def test_sql_injection_in_question_is_inert(fact_table):
    # The question text is bound as a parameter, so this cannot change the query.
    state = structured_query_node(_state("x' OR '1'='1"), fact_table)
    assert state.provenance_links == []
    state = structured_query_node(_state("year'; DROP TABLE facts; --"), fact_table)
    assert fact_table.query("SELECT COUNT(*) AS n FROM facts")[0]["n"] == 1


def test_search_falls_back_to_global_when_sections_miss():
    vs = MagicMock()
    hit = {"document": "text", "metadata": {"content_hash": "h1", "page_refs": "[3]",
                                            "bounding_box": "[0.1, 0.2, 0.3, 0.4]",
                                            "document_name": "d.pdf"}}
    vs.query_ldus.side_effect = [[], [hit]]  # section-restricted: nothing; global: hit
    state = semantic_search_node(_state(target_sections=["sec_9"]), vs)
    assert vs.query_ldus.call_count == 2
    assert state.provenance_links[0]["page_number"] == 3
    assert state.provenance_links[0]["bbox"] == [0.1, 0.2, 0.3, 0.4]


def test_metadata_is_parsed_without_eval():
    vs = MagicMock()
    hostile = {"document": "t", "metadata": {"content_hash": "h", "page_refs": "__import__('os')",
                                             "bounding_box": "[1, 2"}}
    vs.query_ldus.return_value = [hostile]
    state = semantic_search_node(_state(), vs)
    assert state.provenance_links[0]["page_number"] == 1  # safe default
    assert state.provenance_links[0]["bbox"] == [0, 0, 0, 0]


def test_graph_routes_end_to_end(fact_table):
    vs = MagicMock()
    vs.query_page_index.return_value = [{"id": "section_1"}]
    vs.query_ldus.return_value = [{"document": "Prepared by the FTA.", "metadata": {
        "content_hash": "h2", "page_refs": "[2]", "bounding_box": "[0, 0, 1, 1]",
        "document_name": "survey.pdf"}}]
    app = build_app(vs, fact_table)

    quant = run_query(app, "What is the report_year?")
    assert quant.classification == "quantitative"
    assert "2022" in quant.final_answer

    concept = run_query(app, "Who prepared the report?")
    assert concept.classification == "conceptual"
    assert concept.target_sections == ["section_1"]
    assert "survey.pdf (p.2)" in concept.final_answer
