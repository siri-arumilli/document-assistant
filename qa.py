from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from anthropic_client import IMAGE_MEDIA_TYPES, client
from loaders.base_loader import ImageUnit

logger = logging.getLogger(__name__)

QA_MODEL = "claude-sonnet-5"
MAX_JSON_ATTEMPTS = 3

TEXT_SYSTEM_PROMPT = (
    "You are a document assistant. Answer the user's question using only the "
    "information in the provided excerpts. If the excerpts don't contain enough "
    "information to answer confidently, say so explicitly instead of guessing."
)

JSON_ANSWER_INSTRUCTION = (
    'Respond with ONLY a single valid JSON object of the exact form '
    '{"answer": "<your answer text>", "confidence": <number between 0 and 1>} '
    "— no markdown code fences, no text before or after the JSON, and no other "
    "keys. confidence is your own honest assessment of how well the provided "
    "material actually supports this answer (1.0 = fully supported, 0.0 = a "
    "pure guess)."
)


class InvalidJSONResponse(Exception):
    """Claude's response couldn't be parsed into the Structured Output Contract,
    even after retries — or an assembled Answer failed contract validation."""


NOT_FOUND_MESSAGE = (
    "I couldn't find anything relevant to this question in the document's text "
    "or images, so I don't have a grounded answer to give you."
)


@dataclass
class Source:
    """One citation backing an Answer — a retrieved text chunk or an analyzed
    image. content/similarity are only meaningful for text chunks; left None
    for an image source.
    """

    document: str
    page_or_slide: Optional[int]
    reference: str
    content: Optional[str] = None
    similarity: Optional[float] = None


@dataclass
class Answer:
    """Structured output contract for question-answering, shared across source types.

    source_type distinguishes where the answer was grounded ("text", "image",
    "web" when it fell back to a web search, or "not_found" when nothing turned
    up anything relevant), so a caller can
    trace and render each response consistently regardless of how it was
    produced. confidence is Claude's own assessment of how well `sources`
    supports `answer` — always 0.0 when source_type="not_found".
    """

    question: str
    answer: str
    source_type: str
    sources: list = field(default_factory=list)
    confidence: float = 0.0


def validate_answer_contract(data: dict) -> list[str]:
    """Validate a dict against the Structured Output Contract (the Answer
    shape above). Returns a list of violations — empty means valid. Applied
    to every response this module produces, regardless of source_type, as
    the last checkpoint before it leaves qa.py.
    """
    errors = []

    def require(field_name: str, expected_types) -> None:
        if field_name not in data:
            errors.append(f"missing required field '{field_name}'")
        elif not isinstance(data[field_name], expected_types):
            errors.append(
                f"field '{field_name}' must be {expected_types}, got {type(data[field_name]).__name__}"
            )

    require("question", str)
    require("answer", str)
    require("source_type", str)
    require("sources", list)
    require("confidence", (int, float))

    if isinstance(data.get("source_type"), str) and data["source_type"] not in ("text", "image", "web", "not_found"):
        errors.append(f"source_type must be 'text', 'image', 'web', or 'not_found', got {data['source_type']!r}")
    if isinstance(data.get("question"), str) and not data["question"].strip():
        errors.append("question must not be empty")
    if isinstance(data.get("answer"), str) and not data["answer"].strip():
        errors.append("answer must not be empty")

    confidence = data.get("confidence")
    if isinstance(confidence, bool):
        errors.append("confidence must be a number, not a boolean")
    elif isinstance(confidence, (int, float)) and not (0.0 <= float(confidence) <= 1.0):
        errors.append(f"confidence must be between 0 and 1, got {confidence}")

    return errors


def _finalize_answer(**kwargs) -> Answer:
    """Build an Answer and enforce the Structured Output Contract on it before
    handing it back. Every field here is Python-constructed rather than
    parsed from Claude's own JSON, so this should never fail in practice —
    but it's the hard guarantee that no response leaves this module out of
    contract, rather than a hope that every call site got it right.
    """
    if kwargs.get("source_type") == "not_found":
        # A confidence value only means something relative to sources that
        # were actually used; force it to 0 rather than trust a stray value
        # through an error path, so "not_found" never carries false confidence.
        kwargs["confidence"] = 0.0

    answer = Answer(**kwargs)
    errors = validate_answer_contract(asdict(answer))
    if errors:
        logger.error("Answer failed contract validation: %s", errors)
        raise InvalidJSONResponse(f"Assembled answer violates the Structured Output Contract: {errors}")
    return answer


def _extract_json_object(text: str) -> str:
    """Best-effort repair before parsing: strip a ```json ... ``` fence or
    surrounding prose so a model that wraps its JSON in commentary still
    parses, instead of failing on the first well-formed-but-decorated reply.
    """
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return text


def _call_claude_for_json_answer(*, system: str, messages: list, max_tokens: int) -> tuple[str, float]:
    """Ask Claude for a JSON-only reply and return the validated (answer,
    confidence) pair. Any response that isn't valid JSON, or is valid JSON
    missing a non-empty 'answer' string or a 'confidence' number in [0, 1],
    is rejected and Claude is asked again with an explicit correction — up
    to MAX_JSON_ATTEMPTS — instead of being passed through.
    """
    conversation = list(messages)
    last_error = "unknown error"

    for attempt in range(1, MAX_JSON_ATTEMPTS + 1):
        response = client.messages.create(
            model=QA_MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=conversation,
        )
        raw_text = "".join(b.text for b in response.content if b.type == "text").strip()

        try:
            payload = json.loads(_extract_json_object(raw_text))
        except json.JSONDecodeError as e:
            last_error = f"invalid JSON ({e})"
        else:
            answer_ok = isinstance(payload, dict) and isinstance(payload.get("answer"), str) and payload["answer"].strip()
            confidence = payload.get("confidence") if isinstance(payload, dict) else None
            confidence_ok = (
                not isinstance(confidence, bool) and isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0
            )
            if answer_ok and confidence_ok:
                return payload["answer"].strip(), float(confidence)
            if not answer_ok:
                last_error = f"JSON missing a non-empty string 'answer' field, got: {payload!r}"
            else:
                last_error = f"JSON 'confidence' must be a number between 0 and 1, got: {confidence!r}"

        logger.warning(
            "Rejected Claude response (attempt %d/%d): %s — raw: %r",
            attempt, MAX_JSON_ATTEMPTS, last_error, raw_text[:200],
        )
        # Repair: tell Claude exactly what was wrong and ask again, rather
        # than silently resending the original prompt and hoping.
        conversation.append({"role": "assistant", "content": raw_text})
        conversation.append({
            "role": "user",
            "content": f"That response was rejected: {last_error}. {JSON_ANSWER_INSTRUCTION}",
        })

    raise InvalidJSONResponse(
        f"Claude failed to produce valid JSON after {MAX_JSON_ATTEMPTS} attempts: {last_error}"
    )


def ask_about_image(question: str, img: ImageUnit) -> Answer:
    """Answer a question about a single image via Claude's Vision-capable Messages API."""
    image_source = Source(document=img.document, page_or_slide=img.page_or_slide, reference=img.image_reference)

    media_type = IMAGE_MEDIA_TYPES.get(img.ext.lower())
    if media_type is None:
        return _finalize_answer(
            question=question,
            answer="This image format isn't supported for visual Q&A.",
            source_type="image",
            sources=[image_source],
            confidence=0.0,
        )

    system = (
        "You are answering a question about a single image using only what's "
        "visible in it. If the image doesn't contain enough information to "
        "answer, say so explicitly rather than guessing. "
    ) + JSON_ANSWER_INSTRUCTION
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": base64.b64encode(img.data).decode("ascii"),
                    },
                },
                {"type": "text", "text": f"Question: {question}"},
            ],
        }
    ]

    try:
        answer_text, confidence = _call_claude_for_json_answer(system=system, messages=messages, max_tokens=500)
    except InvalidJSONResponse as e:
        logger.warning("Vision Q&A JSON validation failed for %s: %s", img.image_reference, e)
        answer_text, confidence = "Sorry, I couldn't get a valid answer for this image right now.", 0.0
    except Exception as e:
        logger.warning("Vision Q&A failed for %s: %s", img.image_reference, e)
        answer_text, confidence = "Sorry, I couldn't get an answer for this image right now.", 0.0

    return _finalize_answer(
        question=question,
        answer=answer_text,
        source_type="image",
        sources=[image_source],
        confidence=confidence,
    )


def ask_about_text(question: str, document_name: Optional[str] = None, top_k: int = 5) -> Answer:
    """Answer a question via pgvector retrieval over chunks + Claude generation.

    Retrieval and embedding live in db.repository / embeddings.py (reused from
    the Level 2/3 RAG pipeline); this just adds the generation step and wraps
    the result in the shared Answer contract with source_type="text".
    """
    from db.repository import retrieve_chunks  # deferred: avoids a DB import at module load time

    rows = retrieve_chunks(question, top_k=top_k, document_name=document_name)
    if not rows:
        # No chunks at all for this document — nothing to ground an answer in,
        # so say so plainly (source_type="not_found") rather than guessing.
        return _finalize_answer(
            question=question,
            answer=NOT_FOUND_MESSAGE,
            source_type="not_found",
            sources=[],
            confidence=0.0,
        )

    # Source attribution (Question 6): log every chunk that's about to feed
    # the answer, not just the top one, so retrieval is traceable even when
    # a caller doesn't render the retrieved_chunks list in a UI.
    for rc in rows:
        logger.info(
            "retrieved chunk: document=%s format=%s page_or_slide=%s similarity=%.4f",
            rc.document, rc.format, rc.page_or_slide, rc.similarity,
        )

    context = "\n\n".join(
        f"[Source: {rc.document}, page/slide {rc.page_or_slide}]\n{rc.content}" for rc in rows
    )

    try:
        answer_text, confidence = _call_claude_for_json_answer(
            system=TEXT_SYSTEM_PROMPT + " " + JSON_ANSWER_INSTRUCTION,
            messages=[
                {"role": "user", "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}"}
            ],
            max_tokens=500,
        )
    except InvalidJSONResponse as e:
        logger.warning("Text Q&A JSON validation failed for question %r: %s", question, e)
        answer_text, confidence = "Sorry, I couldn't get a valid answer right now.", 0.0
    except Exception as e:
        logger.warning("Text Q&A failed for question %r: %s", question, e)
        answer_text, confidence = "Sorry, I couldn't get an answer right now.", 0.0

    sources = [
        Source(
            document=rc.document,
            page_or_slide=rc.page_or_slide,
            reference=f"chunk retrieved via pgvector (similarity={rc.similarity:.4f})",
            content=rc.content,
            similarity=rc.similarity,
        )
        for rc in rows
    ]
    return _finalize_answer(
        question=question,
        answer=answer_text,
        source_type="text",
        sources=sources,
        confidence=confidence,
    )
