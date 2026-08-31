"""Bonus 1 (gated) — Web Search Fallback behind a session toggle.

Exercises run_agent's `web_search_enabled` flag — the same flag the sidebar
toggle in app.py drives:

  PART 1  doc questions,  web OFF  -> source_type = text
  PART 2  web questions,  web OFF  -> source_type = not_found  (the tool is
                                      never offered, so Claude cannot use it)
  PART 3  web questions,  web ON   -> source_type = web, with source URLs

Usage:
    python test_web_search_fallback.py

Requires the document below to already be ingested into Postgres (upload it
once via `streamlit run app.py`).
"""

from __future__ import annotations

import logging

from agent import run_agent
from db.connection import get_connection

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

DOCUMENT_NAME = "Siri_Arumilli_Resume_2026-2.pdf"

DOC_QUESTIONS = [
    "What university did this person attend and when did they graduate?",
    "What programming languages and tools are listed in the skills section?",
    "What measurable impact did they have as a Teaching Assistant at UIC?",
    "What accuracy did the Random Forest model reach in the NBA Shot Analysis project?",
    "Where does this person currently work and what is their job title?",
]

WEB_QUESTIONS = [
    "Who is the current mayor of Chicago?",
    "What is the capital city of Australia?",
    "In what year was Python 3.0 first released?",
    "Who are the co-founders of Anthropic?",
    "How far from Earth does the James Webb Space Telescope orbit?",
]


def _load_images(document_name: str) -> list:
    from loaders.base_loader import ImageUnit

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT document_name, format, page_or_slide, image_reference, image_ext, image_data "
                "FROM images WHERE document_name = %s",
                (document_name,),
            )
            rows = cur.fetchall()

    seen: dict[str, ImageUnit] = {}
    for doc, fmt, page, ref, ext, data in rows:
        seen.setdefault(
            ref, ImageUnit(document=doc, page_or_slide=page, image_reference=ref, ext=ext, data=bytes(data))
        )
    return list(seen.values())


def _run(label: str, questions: list[str], images: list, web_search_enabled: bool, expected: str) -> int:
    print(f"\n{'=' * 78}\n{label}\n{'=' * 78}")
    failures = 0
    for q in questions:
        answer = run_agent(q, document_name=DOCUMENT_NAME, images=images, web_search_enabled=web_search_enabled)
        chain = " -> ".join(c.tool_name for c in answer.tool_calls) or "(none)"
        ok = answer.source_type == expected
        failures += 0 if ok else 1
        print(f"\n[{'PASS' if ok else 'FAIL'}] Q: {q}")
        print(f"   source_type : {answer.source_type}  (expected {expected})")
        print(f"   confidence  : {answer.confidence:.2f}")
        print(f"   tool chain  : {chain}")
        print(f"   answer      : {answer.answer.strip()[:300]}")
        if answer.sources:
            for s in answer.sources:
                loc = f" p{s.page_or_slide}" if s.page_or_slide is not None else ""
                print(f"     source: [{s.document}{loc}] {s.reference}")
    return failures


def main() -> None:
    images = _load_images(DOCUMENT_NAME)
    print(f"Document under test: {DOCUMENT_NAME}  ({len(images)} images)")

    failures = 0
    failures += _run("PART 1 — doc questions, web OFF (expect: text)", DOC_QUESTIONS, images, False, "text")
    failures += _run("PART 2 — web questions, web OFF (expect: not_found)", WEB_QUESTIONS, images, False, "not_found")
    failures += _run("PART 3 — web questions, web ON (expect: web + URLs)", WEB_QUESTIONS, images, True, "web")

    print(f"\n{'=' * 78}")
    print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
