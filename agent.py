from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from anthropic_client import client
from loaders.base_loader import ImageUnit
from qa import (
    NOT_FOUND_MESSAGE,
    QA_MODEL,
    Source,
    ask_about_image,
    validate_answer_contract,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 6

AGENT_SYSTEM_PROMPT = (
    "You are a document assistant with two lookup tools: `search_documents` for "
    "questions about the document's written text content, and `analyze_image` for "
    "questions about the visual content of a specific extracted image (chart, "
    "diagram, screenshot, photo). Decide for yourself, from the user's question, "
    "which tool(s) to call — you may call either tool, both, or the same tool more "
    "than once, before giving your final answer. Skip tool calls only for a simple "
    "greeting (e.g. \"hi\", \"thanks\") or a question about the assistant itself. "
    "For every other question — including ones you already know the answer to from "
    "general knowledge (capitals, dates, math, coding, trivia, current events, "
    "anything) — you must call search_documents (and analyze_image if it's about a "
    "specific image) first to check whether the document actually covers it. This "
    "assistant answers ONLY from the uploaded document and its images — it is not a "
    "general-knowledge chatbot.\n\n"
    "When you're ready to answer, call `submit_final_answer` exactly once — never "
    "answer in plain text. Set source_type honestly: 'text' only if "
    "search_documents actually returned relevant material you used, 'image' only "
    "if analyze_image actually resolved a real image and you used its answer, and "
    "'not_found' if neither tool turned up anything relevant, or if the question is "
    "unrelated to the document (e.g. general trivia, world facts, math, coding "
    "help). Never answer such a question from your own general knowledge, even "
    "under source_type='not_found' — for 'not_found', `answer` must ONLY say you "
    "can't answer that from the document, with no factual content of its own. Set confidence "
    "to your own honest assessment of how well the tool results actually "
    "support the answer (1.0 = fully supported, 0.0 = a guess) — always 0 for "
    "source_type='not_found'."
)

TOOLS = [
    {
        "name": "search_documents",
        "description": (
            "Semantic search over the vector store for the currently uploaded "
            "document. Returns the most relevant text excerpts, each with its "
            "document and page/slide attribution. Use this for questions about "
            "the document's written text content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query, usually the user's question or a rephrasing of it.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "analyze_image",
        "description": (
            "Vision Q&A on one specific extracted image from the document (a "
            "chart, diagram, screenshot, or photo), identified by its "
            "image_reference. Use this for questions about what a particular "
            "image shows."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "image_reference": {
                    "type": "string",
                    "description": "The reference of the image to look at, taken from the 'Available images' list in the system prompt.",
                },
                "question": {
                    "type": "string",
                    "description": "The question to answer about this specific image.",
                },
            },
            "required": ["image_reference", "question"],
        },
    },
    {
        "name": "submit_final_answer",
        "description": (
            "Call this exactly once, when you're ready to give your final answer "
            "to the user — after calling whichever of search_documents / "
            "analyze_image you needed (or immediately, if the question needs no "
            "lookup). This is the only way to end the conversation; never reply "
            "in plain text instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The final answer to give the user.",
                },
                "source_type": {
                    "type": "string",
                    "enum": ["text", "image", "not_found"],
                    "description": (
                        "'text' if grounded in search_documents results you actually "
                        "used, 'image' if grounded in an analyze_image result you "
                        "actually used, or 'not_found' if neither tool turned up "
                        "anything relevant — in that case `answer` must say so "
                        "honestly instead of guessing."
                    ),
                },
                "confidence": {
                    "type": "number",
                    "description": (
                        "Your own honest assessment (0 to 1) of how well the tool "
                        "results support this answer. Always 0 for source_type='not_found'."
                    ),
                },
            },
            "required": ["answer", "source_type", "confidence"],
        },
    },
]

NO_FINAL_ANSWER_CORRECTION = (
    "You must call the submit_final_answer tool to respond — plain text replies "
    "aren't accepted. Call it now with your answer and an honest source_type."
)


@dataclass
class ToolCallRecord:
    """One tool call Claude made and what it got back, kept for the UI's audit trail."""

    tool_name: str
    tool_input: dict
    result_summary: str


@dataclass
class AgentAnswer:
    """Same Structured Output Contract as qa.Answer (question/answer/source_type/
    sources/confidence), plus the tool-call trace that produced it. Neither
    source_type nor confidence is taken on Claude's word alone — see
    run_agent — so this can't report 'text' or 'image' grounding that didn't
    actually happen, or a confidence detached from real grounding.
    """

    question: str
    answer: str
    source_type: str
    sources: list = field(default_factory=list)
    confidence: float = 0.0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def _describe_available_images(images: list[ImageUnit]) -> str:
    if not images:
        return "No images were extracted from this document."
    lines = [f"- {img.image_reference} (page/slide {img.page_or_slide})" for img in images]
    return "Available images in this document:\n" + "\n".join(lines)


def _execute_search_documents(tool_input: dict, document_name: Optional[str]) -> tuple[str, list]:
    """Returns (text to send back to Claude, the RetrievedChunk rows found)."""
    from db.repository import retrieve_chunks  # deferred: avoids a DB import at module load time

    query = tool_input.get("query", "")
    rows = retrieve_chunks(query, top_k=5, document_name=document_name)
    if not rows:
        return "No matching chunks found.", []
    result_text = "\n\n".join(
        f"[{rc.document}, page/slide {rc.page_or_slide}, similarity={rc.similarity:.4f}]\n{rc.content}"
        for rc in rows
    )
    return result_text, rows


def _execute_analyze_image(
    tool_input: dict, images_by_reference: dict[str, ImageUnit]
) -> tuple[str, Optional[ImageUnit]]:
    """Returns (text to send back to Claude, the ImageUnit actually analyzed or None)."""
    image_reference = tool_input.get("image_reference", "")
    question = tool_input.get("question", "")
    img = images_by_reference.get(image_reference)
    if img is None:
        return f"No image found with reference '{image_reference}'.", None
    return ask_about_image(question, img).answer, img


def run_agent(question: str, document_name: Optional[str], images: list[ImageUnit]) -> AgentAnswer:
    """Answer a question by letting Claude pick between search_documents and
    analyze_image via native tool use, then submit a self-labeled final answer.

    Tool selection is entirely Claude's decision, made from the conversation —
    this function only dispatches to whichever tool name Claude already
    returned in a tool_use block; it never inspects the question itself to
    decide which tool applies.

    Claude's claimed source_type is not trusted at face value: it's
    cross-checked against what the tools actually returned during this run
    (grounding, below), and downgraded to "not_found" if Claude claims
    grounding that never actually happened — the guard against fabricating
    a source required by the Structured Output Contract.
    """
    images_by_reference = {img.image_reference: img for img in images}
    system = AGENT_SYSTEM_PROMPT + "\n\n" + _describe_available_images(images)
    messages: list = [{"role": "user", "content": question}]
    tool_calls: list[ToolCallRecord] = []

    grounding = {
        "text_found": False,
        "text_rows": [],
        "image_found": False,
        "image_reference": None,
        "image_page": None,
    }

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = client.messages.create(
                model=QA_MODEL,
                max_tokens=800,
                system=system,
                tools=TOOLS,
                messages=messages,
            )
        except Exception as e:
            logger.warning("Agent call failed for question %r: %s", question, e)
            return _not_found(question, document_name, tool_calls, reason="the assistant call failed")

        final_block = next(
            (b for b in response.content if b.type == "tool_use" and b.name == "submit_final_answer"),
            None,
        )
        if final_block is not None:
            return _finalize(question, final_block.input, document_name, tool_calls, grounding)

        has_tool_use = any(b.type == "tool_use" for b in response.content)
        messages.append({"role": "assistant", "content": response.content})

        if not has_tool_use:
            # Claude replied in plain text instead of calling submit_final_answer —
            # reject it and demand the structured call, same as qa.py rejects
            # malformed JSON, rather than trusting unvalidated free text.
            logger.warning("Agent replied without a tool call; rejecting and re-prompting.")
            messages.append({"role": "user", "content": NO_FINAL_ANSWER_CORRECTION})
            continue

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            logger.info("Claude selected tool=%s input=%s", block.name, block.input)

            if block.name == "search_documents":
                result_text, rows = _execute_search_documents(block.input, document_name)
                if rows:
                    grounding["text_found"] = True
                    grounding["text_rows"] = rows
            elif block.name == "analyze_image":
                result_text, img = _execute_analyze_image(block.input, images_by_reference)
                if img is not None:
                    grounding["image_found"] = True
                    grounding["image_reference"] = img.image_reference
                    grounding["image_page"] = img.page_or_slide
            else:
                result_text = f"Unknown tool '{block.name}'."

            tool_calls.append(
                ToolCallRecord(tool_name=block.name, tool_input=block.input, result_summary=result_text)
            )
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result_text})

        messages.append({"role": "user", "content": tool_results})

    return _not_found(question, document_name, tool_calls, reason="the assistant didn't settle on an answer in time")


def _not_found(
    question: str, document_name: Optional[str], tool_calls: list[ToolCallRecord], reason: str
) -> AgentAnswer:
    logger.warning("Agent returning not_found (%s)", reason)
    return AgentAnswer(
        question=question,
        answer=NOT_FOUND_MESSAGE,
        source_type="not_found",
        sources=[],
        confidence=0.0,
        tool_calls=tool_calls,
    )


def _text_sources(rows: list) -> list[Source]:
    return [
        Source(
            document=rc.document,
            page_or_slide=rc.page_or_slide,
            reference=f"chunk retrieved via search_documents (similarity={rc.similarity:.4f})",
            content=rc.content,
            similarity=rc.similarity,
        )
        for rc in rows
    ]


def _finalize(
    question: str,
    final_input: dict,
    document_name: Optional[str],
    tool_calls: list[ToolCallRecord],
    grounding: dict,
) -> AgentAnswer:
    answer_text = str(final_input.get("answer", "")).strip()
    claimed_source_type = final_input.get("source_type")
    claimed_confidence = final_input.get("confidence")

    # Cross-check the claim against what actually happened this run — never
    # take Claude's self-report at face value for whether grounding exists.
    # A failed check discards answer_text too, not just the label: text
    # generated under a false grounding claim is exactly the fabrication
    # this guard exists to catch, so it can't be trusted either.
    if claimed_source_type == "text" and not grounding["text_found"]:
        logger.warning("Agent claimed source_type='text' with no successful search_documents call; downgrading.")
        claimed_source_type = "not_found"
    elif claimed_source_type == "image" and not grounding["image_found"]:
        logger.warning("Agent claimed source_type='image' with no successful analyze_image call; downgrading.")
        claimed_source_type = "not_found"
    elif claimed_source_type not in ("text", "image", "not_found"):
        logger.warning("Agent returned invalid source_type=%r; downgrading.", claimed_source_type)
        claimed_source_type = "not_found"

    if claimed_source_type == "not_found":
        # Never trust Claude's free-text `answer` for a not_found result —
        # whether downgraded above or honestly self-labeled, it may have
        # answered from general knowledge anyway (e.g. "the capital of the US
        # is...") while correctly admitting the document doesn't cover it.
        # The canonical message is the only text allowed to leave this path.
        answer_text = NOT_FOUND_MESSAGE

    if isinstance(claimed_confidence, bool) or not isinstance(claimed_confidence, (int, float)):
        confidence = 0.0
    else:
        confidence = max(0.0, min(1.0, float(claimed_confidence)))

    if claimed_source_type == "not_found":
        answer = AgentAnswer(
            question=question,
            answer=answer_text or NOT_FOUND_MESSAGE,
            source_type="not_found",
            sources=[],
            confidence=0.0,
            tool_calls=tool_calls,
        )
    elif claimed_source_type == "text":
        answer = AgentAnswer(
            question=question,
            answer=answer_text,
            source_type="text",
            sources=_text_sources(grounding["text_rows"]),
            confidence=confidence,
            tool_calls=tool_calls,
        )
    else:  # "image"
        answer = AgentAnswer(
            question=question,
            answer=answer_text,
            source_type="image",
            sources=[
                Source(
                    document=document_name or "",
                    page_or_slide=grounding["image_page"],
                    reference=grounding["image_reference"] or "",
                )
            ],
            confidence=confidence,
            tool_calls=tool_calls,
        )

    errors = validate_answer_contract(
        {
            "question": answer.question,
            "answer": answer.answer,
            "source_type": answer.source_type,
            "sources": answer.sources,
            "confidence": answer.confidence,
        }
    )
    if errors:
        logger.error("Agent answer failed contract validation: %s", errors)
        return _not_found(question, document_name, tool_calls, reason=f"contract validation failed: {errors}")

    return answer
