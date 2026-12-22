"""LangGraph query agent: classify -> (SQL | PageIndex -> vector search) -> cited answer.

Build a runnable graph with :func:`build_app`, passing the backends in.
Every node is also a plain function so it can be unit-tested on its own.
"""

import ast
import logging
import re
from functools import partial
from typing import Any, Dict, List, Literal, Optional

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from indexing.fact_table import FactTableStore
from indexing.vector_store import RefineryVectorStore

logger = logging.getLogger(__name__)

# Keyword heuristic for routing. Deliberately simple and transparent; it is a
# known limitation (see README) and the first thing to replace with an LLM or
# a trained classifier once there is a labelled set of queries to measure on.
QUANT_KEYWORDS = (
    "total", "sum", "average", "revenue", "cost", "margin", "%", "$",
    "q1", "q2", "q3", "q4", "year", "count", "number", "how many", "how much",
)

REFUSAL = "I'm sorry, I cannot verify this answer with source citations."


class AgentState(BaseModel):
    query: str
    original_query: str
    classification: Optional[Literal["quantitative", "conceptual"]] = None
    target_sections: List[str] = Field(default_factory=list)
    retrieved_context: str = ""
    provenance_links: List[Dict[str, Any]] = Field(default_factory=list)
    final_answer: str = ""
    failure_mode: bool = False


def _parse_list(raw: Any, default: list) -> list:
    """Parse a list that ChromaDB metadata stored as a string, e.g. "[1, 2]".

    Uses ast.literal_eval, which only accepts Python literals, never eval().
    """
    if isinstance(raw, list):
        return raw
    try:
        value = ast.literal_eval(raw)
        return list(value) if isinstance(value, (list, tuple)) else default
    except (ValueError, SyntaxError, TypeError):
        return default


# --- Nodes -------------------------------------------------------------------

def classify_query(state: AgentState) -> AgentState:
    q = state.query.lower()
    is_quant = any(k in q for k in QUANT_KEYWORDS)
    state.classification = "quantitative" if is_quant else "conceptual"
    return state


def pageindex_navigate_node(
    state: AgentState, vector_store: RefineryVectorStore, top_k: int = 3
) -> AgentState:
    """Pick the most relevant sections by searching the PageIndex summaries.

    Leaves target_sections empty (meaning: search globally) if the PageIndex
    is empty or unavailable.
    """
    try:
        sections = vector_store.query_page_index(state.query, top_k=top_k)
        state.target_sections = [s["id"] for s in sections]
    except Exception as e:  # empty collection, embedding failure, ...
        logger.warning("PageIndex navigation failed, falling back to global search: %s", e)
        state.target_sections = []
    return state


def semantic_search_node(
    state: AgentState, vector_store: RefineryVectorStore, top_k: int = 2
) -> AgentState:
    """Vector search over LDUs, restricted to target_sections when set.

    Falls back to a global search if the section-restricted search finds
    nothing, so a bad PageIndex hop cannot silently drop the answer.
    """
    results = vector_store.query_ldus(
        query=state.query, section_ids=state.target_sections or None, top_k=top_k
    )
    if not results and state.target_sections:
        results = vector_store.query_ldus(query=state.query, section_ids=None, top_k=top_k)

    context_parts = []
    links = []
    for res in results:
        meta = res["metadata"]
        context_parts.append(res["document"])
        pages = _parse_list(meta.get("page_refs"), [1])
        links.append({
            "document_name": meta.get("document_name", "Unknown"),
            "page_number": int(pages[0]) if pages else 1,
            "bbox": _parse_list(meta.get("bounding_box"), [0, 0, 0, 0]),
            "content_hash": meta["content_hash"],
        })

    state.retrieved_context = "\n\n".join(context_parts)
    state.provenance_links = links
    return state


def structured_query_node(state: AgentState, fact_table: FactTableStore) -> AgentState:
    """Look up a numeric fact in the FactTable.

    Query translation is a placeholder: it matches the last word of the
    question against fact entities. The value is passed as a bound parameter,
    so user text never becomes SQL.
    """
    words = re.findall(r"\w+", state.query)
    if not words:
        state.retrieved_context = "Numerical lookup yielded no results."
        return state
    term = words[-1]
    try:
        rows = fact_table.query(
            "SELECT value, unit, document_name, source_hash FROM facts "
            "WHERE entity LIKE ? LIMIT 1",
            (f"%{term}%",),
        )
    except Exception as e:
        logger.error("FactTable lookup failed: %s", e)
        state.retrieved_context = "Numerical lookup failed."
        return state

    if rows:
        row = rows[0]
        unit = f" {row['unit']}" if row.get("unit") else ""
        state.retrieved_context = f"SQL Result: {row['value']}{unit}"
        # source_hash is the content_hash of the LDU the fact was extracted
        # from, so the citation resolves to the exact source chunk. The facts
        # table does not store page numbers; resolve them via the hash.
        state.provenance_links = [{
            "document_name": row["document_name"],
            "page_number": None,
            "bbox": None,
            "content_hash": row["source_hash"],
        }]
    else:
        state.retrieved_context = "Numerical lookup yielded no results."
    return state


def synthesize_answer(state: AgentState) -> AgentState:
    """Final node. No provenance -> refuse instead of answering."""
    if not state.provenance_links:
        state.final_answer = REFUSAL
        state.failure_mode = True
        return state

    def cite(i: int, p: Dict[str, Any]) -> str:
        page = f" (p.{p['page_number']})" if p.get("page_number") else ""
        return f"[{i}] {p['document_name']}{page} #{p['content_hash'][:12]}"

    citations = "\n".join(cite(i + 1, p) for i, p in enumerate(state.provenance_links))
    state.final_answer = f"{state.retrieved_context}\n\nSources:\n{citations}"
    return state


def route_by_query_type(state: AgentState) -> Literal["structured", "navigational"]:
    return "structured" if state.classification == "quantitative" else "navigational"


# --- Graph -------------------------------------------------------------------

def build_app(vector_store: RefineryVectorStore, fact_table: FactTableStore):
    """Compile the query graph with its backends bound in."""
    workflow = StateGraph(AgentState)
    workflow.add_node("classifier", classify_query)
    workflow.add_node("navigate", partial(pageindex_navigate_node, vector_store=vector_store))
    workflow.add_node("search", partial(semantic_search_node, vector_store=vector_store))
    workflow.add_node("sql_query", partial(structured_query_node, fact_table=fact_table))
    workflow.add_node("synthesize", synthesize_answer)

    workflow.add_edge(START, "classifier")
    workflow.add_conditional_edges(
        "classifier",
        route_by_query_type,
        {"structured": "sql_query", "navigational": "navigate"},
    )
    workflow.add_edge("navigate", "search")
    workflow.add_edge("search", "synthesize")
    workflow.add_edge("sql_query", "synthesize")
    workflow.add_edge("synthesize", END)
    return workflow.compile()


def run_query(app, query: str) -> AgentState:
    """Run one query through a compiled graph and return the final state."""
    result = app.invoke(AgentState(query=query, original_query=query))
    return result if isinstance(result, AgentState) else AgentState(**result)
