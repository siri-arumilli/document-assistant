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

MAX_TOOL_ROUNDS = 8

# --- Tool definitions -------------------------------------------------------
#
# The web_search tool is registered per-request, not always. run_agent takes a
# `web_search_enabled` flag (driven by the sidebar toggle in app.py); when it's
# False the WEB_SEARCH_TOOL dict is never put in the `tools` list sent to
# Claude, so Claude has no web_search tool to call — the gate is the absence of
# the tool, not a system-prompt instruction. The system prompt and the
# submit_final_answer source_type enum are built to match (no 'web' option when
# the tool isn't offered).

SEARCH_DOCUMENTS_TOOL = {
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
}

ANALYZE_IMAGE_TOOL = {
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
}

WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": (
        "Search the public web and get back a short answer with its source "
        "URLs. Use this as a fallback when search_documents / analyze_image "
        "don't turn up anything relevant to the question — not when the "
        "document already answers it."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The web search query — usually the user's question, focused for search.",
            },
        },
        "required": ["query"],
    },
}


def _submit_final_answer_tool(web_search_enabled: bool) -> dict:
    source_types = ["text", "image", "web", "not_found"] if web_search_enabled else ["text", "image", "not_found"]
    web_clause = (
        "'web' if grounded in web_search results (with real source URLs), " if web_search_enabled else ""
    )
    return {
        "name": "submit_final_answer",
        "description": (
            "Call this exactly once, when you're ready to give your final answer "
            "to the user — after calling whichever lookup tools you needed (or "
            "immediately, if the question needs no lookup). This is the only way "
            "to end the conversation; never reply in plain text instead."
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
                    "enum": source_types,
                    "description": (
                        "'text' if grounded in search_documents results you actually "
                        "used, 'image' if grounded in an analyze_image result you "
                        "actually used, " + web_clause + "or 'not_found' if no "
                        "available tool turned up anything relevant, in which case "
                        "`answer` must say so honestly instead of guessing."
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
    }


# if web search is enabled, then we append the web search tool to the tools array
# which gets sent to claude in the message
def _build_tools(web_search_enabled: bool) -> list[dict]:
    """The tools list for one request. web_search is included only when the
    session toggle is on — when off it is physically absent, so Claude cannot
    call it regardless of what the prompt says."""
    tools = [SEARCH_DOCUMENTS_TOOL, ANALYZE_IMAGE_TOOL]
    if web_search_enabled:
        tools.append(WEB_SEARCH_TOOL)
    tools.append(_submit_final_answer_tool(web_search_enabled))
    return tools


# Here, we check if web search is enabled, and if it is we follow an order where claude 
# will first try to answer the question using the content of the documents,
# but if there is no information that relates, THEN it will call the web search
def _build_system_prompt(images: list[ImageUnit], web_search_enabled: bool) -> str:
    if web_search_enabled:
        tools_sentence = (
            "You are a document assistant with three lookup tools: `search_documents` "
            "for questions about the document's written text content, `analyze_image` "
            "for questions about the visual content of a specific extracted image "
            "(chart, diagram, screenshot, photo), and `web_search` for looking "
            "things up on the public web."
        )
        no_knowledge_clause = (
            " Never answer from your own trained knowledge without a tool: "
            "`web_search` is the ONLY way you may bring in facts that aren't in the "
            "document."
        )
    else:
        tools_sentence = (
            "You are a document assistant with two lookup tools: `search_documents` "
            "for questions about the document's written text content, and "
            "`analyze_image` for questions about the visual content of a specific "
            "extracted image (chart, diagram, screenshot, photo)."
        )
        no_knowledge_clause = (
            " You have no web access. If the document and its images don't cover "
            "the question, you cannot answer it — say so, and never fill the gap "
            "from your own general knowledge."
        )

    parts = [
        tools_sentence
        + " Decide for yourself, from the user's question, which tool(s) to call — "
        "you may call any of them, more than once, before giving your final "
        "answer. Skip tool calls only for a simple greeting (e.g. \"hi\", "
        "\"thanks\") or a question about the assistant itself.",
        "Order of operations. For every real question — including ones you already "
        "know the answer to from general knowledge (capitals, dates, math, coding, "
        "trivia, current events, anything) — you must FIRST call `search_documents` "
        "(and `analyze_image` if it's about a specific image) to check whether the "
        "uploaded document actually covers it." + no_knowledge_clause,
    ]

    if web_search_enabled:
        parts.append(
            "When to fall back to `web_search`: only after `search_documents` / "
            "`analyze_image` come back with nothing relevant, or with weak, "
            "low-similarity, off-topic matches that don't actually support a "
            "confident answer. Then call `web_search` with a focused query and "
            "answer from what it returns instead of giving up. Do NOT call "
            "`web_search` when the document already answers the question well."
        )

    source_type_lines = [
        "When you're ready to answer, call `submit_final_answer` exactly once — "
        "never answer in plain text. Set source_type honestly:",
        "- 'text'  — grounded in relevant `search_documents` material you actually used.",
        "- 'image' — grounded in an `analyze_image` result you actually used.",
    ]
    if web_search_enabled:
        source_type_lines.append(
            "- 'web'   — grounded in `web_search` results. `answer` must reflect "
            "those results, and you must cite real source URLs from the search."
        )
    source_type_lines.append(
        "- 'not_found' — no available tool turned up anything usable. `answer` "
        "must ONLY say you couldn't find an answer, with no factual content of "
        "its own — never fill it in from general knowledge."
    )
    source_type_lines.append(
        "Set confidence to your own honest assessment of how well the tool "
        "results actually support the answer (1.0 = fully supported, 0.0 = a "
        "guess) — always 0 for source_type='not_found'."
    )
    parts.append("\n".join(source_type_lines))

    return "\n\n".join(parts) + "\n\n" + _describe_available_images(images)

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
    run_agent — so this can't report 'text', 'image', or 'web' grounding that
    didn't actually happen, or a confidence detached from real grounding.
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


# execute the web search and returns its text and url source
def _execute_web_search(tool_input: dict) -> tuple[str, list[str]]:
    """Returns (text to send back to Claude, the source URLs found)."""
    from web_search import web_search  # deferred: keeps the web-search path lazy

    query = tool_input.get("query", "")
    answer_text, urls = web_search(query)
    if not answer_text and not urls:
        return "Web search returned no usable results.", []
    note = ("\n\nSources:\n" + "\n".join(f"- {u}" for u in urls)) if urls else ""
    return (answer_text or "No answer text was produced by the web search.") + note, urls


def run_agent(
    question: str,
    document_name: Optional[str],
    images: list[ImageUnit],
    web_search_enabled: bool = False,
) -> AgentAnswer:
    """Answer a question by letting Claude pick between search_documents,
    analyze_image, and (only when web_search_enabled) web_search via native
    tool use, then submit a self-labeled final answer.

    web_search_enabled is the session toggle from the UI. When it's False the
    web_search tool is never included in the request, so Claude has no ability
    to search the web — a question the document can't answer comes back as
    source_type="not_found", never a web-derived or fabricated answer.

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
    system = _build_system_prompt(images, web_search_enabled)
    tools = _build_tools(web_search_enabled)
    messages: list = [{"role": "user", "content": question}]
    tool_calls: list[ToolCallRecord] = []

    grounding = {
        "text_found": False,
        "text_rows": [],
        "image_found": False,
        "image_reference": None,
        "image_page": None,
        "web_found": False,
        "web_urls": [],
    }

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = client.messages.create(
                model=QA_MODEL,
                max_tokens=800,
                system=system,
                tools=tools,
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
            elif block.name == "web_search":
                result_text, urls = _execute_web_search(block.input)
                if urls:
                    grounding["web_found"] = True
                    grounding["web_urls"] = urls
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


def _web_sources(urls: list[str]) -> list[Source]:
    from urllib.parse import urlparse

    sources = []
    for url in urls:
        netloc = urlparse(url).netloc or url
        sources.append(
            Source(
                document=netloc,
                page_or_slide=None,
                reference=url,
            )
        )
    return sources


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
    elif claimed_source_type == "web" and not grounding["web_found"]:
        logger.warning("Agent claimed source_type='web' with no web_search result carrying source URLs; downgrading.")
        claimed_source_type = "not_found"
    elif claimed_source_type not in ("text", "image", "web", "not_found"):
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
    elif claimed_source_type == "web":
        answer = AgentAnswer(
            question=question,
            answer=answer_text,
            source_type="web",
            sources=_web_sources(grounding["web_urls"]),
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
