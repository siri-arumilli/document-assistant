"""Question 8 — Multi-Tool Chains.

Run this to see Claude chain search_documents() -> analyze_image() -> final
answer within a single question, without any hardcoded routing telling it to.

Usage:
    python test_multi_tool_chain.py

Requires documents/test_revenue_report.pdf (included) to already be ingested
into Postgres — upload it once via `streamlit run app.py` if `documents`
table doesn't have it yet.
"""

from __future__ import annotations

import logging

from agent import run_agent
from config import config
from loaders import get_loader

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

DOCUMENT_PATH = "documents/test_revenue_report.pdf"
QUESTION = (
    "What does the text say about the revenue trend across the quarters, "
    "and does the chart on page 2 support that?"
)


def main() -> None:
    with open(DOCUMENT_PATH, "rb") as f:
        file_bytes = f.read()

    loader = get_loader(DOCUMENT_PATH.split("/")[-1], config.max_file_size_mb, config.max_pages_per_document)
    result = loader.load(DOCUMENT_PATH.split("/")[-1], file_bytes)

    print(f"QUESTION: {QUESTION}\n")

    answer = run_agent(QUESTION, document_name=result.document, images=result.images)

    print("=== TOOL CALLS (in order) ===")
    for i, call in enumerate(answer.tool_calls, start=1):
        print(f"{i}. {call.tool_name}({call.tool_input})")
        print(f"   -> {call.result_summary[:200]}")
        print()

    print("=== FINAL ANSWER ===")
    print(f"(source_type={answer.source_type})")
    print(answer.answer)

    print("\n=== CHECK ===")
    tool_names = [c.tool_name for c in answer.tool_calls]
    if "search_documents" in tool_names and "analyze_image" in tool_names:
        print("PASS: both search_documents and analyze_image were called.")
    else:
        print(f"FAIL: expected both tools called, got: {tool_names}")


if __name__ == "__main__":
    main()
