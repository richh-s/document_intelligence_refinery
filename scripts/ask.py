#!/usr/bin/env python3
"""
Refinery Query CLI: Ask questions to your processed document corpus.
Usage: PYTHONPATH=src python scripts/ask.py "Who prepared the report?"
"""

import sys
import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from agents.query_agent import build_app, run_query
from agents.audit_mode import ClaimAuditor
from indexing.vector_store import RefineryVectorStore
from indexing.fact_table import FactTableStore

# Load environment variables (OPENROUTER_API_KEY)
load_dotenv()

def main():
    if len(sys.argv) < 2:
        print("Usage: PYTHONPATH=src python scripts/ask.py \"Your question here\"")
        sys.exit(1)

    query = sys.argv[1]
    
    # Initialize backends
    vs = RefineryVectorStore()
    ft = FactTableStore(".refinery/facts.db")
    
    print(f"\n🧠 Thinking about: '{query}'...")
    
    # Run the LangGraph agent: classify -> (SQL | PageIndex -> vector) -> cited answer
    app = build_app(vs, ft)
    state = run_query(app, query)
    print(f"Route: {state.classification}")

    # Output result
    print("\n" + "="*50)
    print(f"🤖 ANSWER:\n{state.final_answer}")
    print("="*50)
    
    # Run Audit if API key exists
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key and state.retrieved_context:
        print("\n🔍 AUDIT CHECK...")
        auditor = ClaimAuditor(api_key=api_key)
        # Format context for auditor
        context = []
        if state.provenance_links:
            context = [{"hash": p["content_hash"], "text": state.retrieved_context} for p in state.provenance_links]
        else:
            context = [{"hash": "unknown", "text": state.retrieved_context}]
            
        audit_result = auditor.verify_claim(state.final_answer, context)
        print(f"Status: {audit_result.status}")
        print(f"Reasoning: {audit_result.reasoning}")
    
    print("\n")

if __name__ == "__main__":
    main()
