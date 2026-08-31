from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from datetime import datetime

import streamlit as st

from agent import run_agent
from captioning import caption_image
from config import config
from db.repository import insert_chunks, insert_document, insert_images
from loaders import get_loader
from loaders.base_loader import ImageUnit, LoaderError
from qa import ask_about_image
from utils import chunk_text_units

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Document & Image Intelligence Assistant", layout="wide", page_icon="📄")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

st.session_state.setdefault("document", None)       # dict describing the current ingested document, or None
st.session_state.setdefault("chat_history", [])      # list of turn dicts, oldest first
st.session_state.setdefault("upload_epoch", 0)        # bumped by "Clear Session" to reset the uploader widget
st.session_state.setdefault("_last_uploaded_hash", None)
st.session_state.setdefault("web_search_enabled", False)  # session-only toggle; gates the web_search tool at request-build time


# ---------------------------------------------------------------------------
# Upload handling
# ---------------------------------------------------------------------------

def _process_upload(filename: str, file_bytes: bytes, file_hash: str) -> None:
    """Load, validate, and (if accepted) embed + persist an uploaded file.

    Every failure mode here is shown inline in the sidebar rather than
    raised: an unsupported/corrupt file or a size/page-limit rejection stops
    at the loader; a database failure still keeps the document usable for
    image Q&A, just without text search.
    """
    size_mb = len(file_bytes) / (1024 * 1024)

    try:
        loader = get_loader(filename, config.max_file_size_mb, config.max_pages_per_document)
        result = loader.load(filename, file_bytes)
    except LoaderError as e:
        logger.warning("Rejected '%s': %s", filename, e)
        st.sidebar.error(f"Rejected '{filename}': {e}")
        return

    if not result.accepted:
        st.sidebar.error(f"Rejected '{filename}': {result.reject_reason}")
        return

    pages = [u.page_or_slide for u in result.text_units] + [
        i.page_or_slide for i in result.images if i.page_or_slide is not None
    ]
    page_count = max(pages) if pages else None
    chunks = chunk_text_units(result.text_units, result.format)

    document_id = None
    db_error = None
    try:
        with st.spinner("Embedding chunks and saving to Postgres..."):
            document_id = insert_document(result, page_count=page_count)
            insert_chunks(document_id, chunks)
            insert_images(document_id, result.images, result.format)
    except Exception as e:
        logger.exception("Database error while ingesting '%s'", filename)
        db_error = str(e)

    st.session_state.document = {
        "result": result,
        "document_id": document_id,
        "chunks": chunks,
        "file_hash": file_hash,
        "size_mb": size_mb,
        "page_count": page_count,
        "db_error": db_error,
    }
    st.session_state.chat_history = []

    st.sidebar.success(
        f"Accepted '{filename}' ({result.format}, {page_count or 0} pages/slides, {size_mb:.1f} MB) — "
        f"{len(result.text_units)} text units, {len(result.images)} images."
    )
    if db_error:
        st.sidebar.warning(
            f"Saved in-session but the database write failed: {db_error}. "
            "Text search won't find anything until the database is reachable again; "
            "image Q&A still works."
        )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _confidence_badge(confidence: float, source_type: str) -> None:
    if source_type == "not_found":
        st.badge("Not found in document", icon="🚫", color="gray")
    elif confidence >= 0.7:
        st.badge(f"High confidence ({confidence:.2f})", icon="✅", color="green")
    elif confidence >= 0.4:
        st.badge(f"Medium confidence ({confidence:.2f})", icon="⚠️", color="orange")
    else:
        st.badge(f"Low confidence ({confidence:.2f})", icon="❗", color="red")


def _render_sources(sources: list[dict], images_by_ref: dict[str, ImageUnit]) -> None:
    if not sources:
        st.caption("No sources — this answer wasn't grounded in the document.")
        return

    for s in sources:
        doc = s.get("document") or "(unknown document)"
        page = s.get("page_or_slide")
        similarity = s.get("similarity")
        reference = s.get("reference")
        content = s.get("content")

        is_web = isinstance(reference, str) and reference.startswith(("http://", "https://"))
        header = f"**{doc}** — page/slide {page}" if page is not None else f"**{doc}**"
        if similarity is not None:
            header += f"  ·  similarity {similarity:.3f}"
        st.markdown(header)
        if reference:
            st.markdown(f"[{reference}]({reference})") if is_web else st.caption(reference)
        if content:
            preview = content[:300] + ("..." if len(content) > 300 else "")
            st.text(preview)

        img = images_by_ref.get(reference) if reference else None
        if img is not None:
            st.image(img.data, width=160)
        st.divider()


def _turn_to_markdown(turn: dict) -> str:
    lines = [
        f"# Question\n\n{turn['question']}\n",
        f"## Answer\n\n{turn['answer']}\n",
        f"**Source type:** {turn['source_type']}  \n**Confidence:** {turn['confidence']:.2f}\n",
    ]
    if turn.get("sources"):
        lines.append("## Sources\n")
        for s in turn["sources"]:
            page = s.get("page_or_slide")
            loc = f"p{page}" if page is not None else "n/a"
            lines.append(f"- **{s.get('document')}** ({loc}) — {s.get('reference')}")
    if turn.get("error"):
        lines.append(f"\n## Error\n\n{turn['error']}\n")
    return "\n".join(lines)


def _export_buttons(turn: dict, key_suffix: str) -> None:
    md = _turn_to_markdown(turn)
    js = json.dumps(turn, indent=2, ensure_ascii=False, default=str)
    col1, col2 = st.columns(2)
    col1.download_button(
        "⬇️ Export Markdown", data=md, file_name=f"answer_{key_suffix}.md",
        mime="text/markdown", key=f"md_{key_suffix}", use_container_width=True,
    )
    col2.download_button(
        "⬇️ Export JSON", data=js, file_name=f"answer_{key_suffix}.json",
        mime="application/json", key=f"json_{key_suffix}", use_container_width=True,
    )


def render_turn(turn: dict, images_by_ref: dict[str, ImageUnit], key_suffix: str) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])

    with st.chat_message("assistant"):
        if turn.get("error"):
            st.error(f"Something went wrong answering this question: {turn['error']}")
        if turn["source_type"] == "not_found":
            st.warning(turn["answer"])
        else:
            st.write(turn["answer"])

        badge_col, meta_col = st.columns([1, 3])
        with badge_col:
            _confidence_badge(turn["confidence"], turn["source_type"])
        with meta_col:
            caption = f"source: {turn['source_type']}"
            if turn.get("asked_at"):
                caption += f"  ·  asked {turn['asked_at']}"
            st.caption(caption)

        if turn.get("tool_calls"):
            with st.expander(f"Tools Claude called ({len(turn['tool_calls'])})"):
                for call in turn["tool_calls"]:
                    st.markdown(f"**{call['tool_name']}**`({call['tool_input']})`")
                    st.text(call["result_summary"])

        with st.expander(f"Sources ({len(turn.get('sources') or [])})"):
            _render_sources(turn.get("sources") or [], images_by_ref)

        with st.expander("Raw structured output (JSON)"):
            st.json(turn)

        _export_buttons(turn, key_suffix)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "PDF, DOC, DOCX, PPT, or PPTX — one at a time",
        type=["pdf", "doc", "docx", "ppt", "pptx"],
        key=f"uploader_{st.session_state.upload_epoch}",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        if st.session_state._last_uploaded_hash != file_hash:
            _process_upload(uploaded_file.name, file_bytes, file_hash)
            st.session_state._last_uploaded_hash = file_hash

    st.divider()
    st.subheader("Current Document")
    doc = st.session_state.document
    if doc is None:
        st.caption("No document uploaded yet.")
    else:
        r = doc["result"]
        st.write(f"**File:** {r.document}")
        st.write(f"**Format:** {r.format}")
        st.write(f"**Pages/slides:** {doc['page_count'] if doc['page_count'] is not None else 'n/a'}")
        st.write(f"**Size:** {doc['size_mb']:.2f} MB")
        st.caption(f"{len(r.text_units)} text units · {len(r.images)} images")
        if doc["document_id"] is not None:
            st.caption(f"document_id={doc['document_id']} (indexed in Postgres)")
        if doc["db_error"]:
            st.warning(f"Database unavailable: {doc['db_error']}")

    st.divider()
    st.subheader("Tools")
    st.toggle(
        "Enable Web Search",
        key="web_search_enabled",
        help=(
            "Off by default. When off, Claude is never given the web_search tool, "
            "so it cannot search the web — questions the document can't answer come "
            "back as 'not found'. Flip it any time; it takes effect on your next question."
        ),
    )
    if st.session_state.web_search_enabled:
        st.caption("🌐 Web search is **on** — Claude may fall back to the web when the document falls short.")
    else:
        st.caption("🔒 Web search is **off** — answers come only from the uploaded document and its images.")

    st.divider()
    if st.button("🗑️ Clear Session", use_container_width=True):
        st.session_state.document = None
        st.session_state.chat_history = []
        st.session_state._last_uploaded_hash = None
        st.session_state.upload_epoch += 1
        st.rerun()


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("Document & Image Intelligence Assistant")

tab_chat, tab_images = st.tabs(["💬 Chat", "🖼️ Extracted Images"])

doc = st.session_state.document
images_by_ref = {img.image_reference: img for img in doc["result"].images} if doc else {}

with tab_chat:
    if doc is None:
        st.info("Upload a document in the sidebar to get started.")
    else:
        st.caption(
            "Claude decides for itself whether to search the document's text, "
            "analyze a specific image, or both, via native tool use — plus the "
            "web, but only when web search is toggled on in the sidebar."
        )
        for idx, turn in enumerate(st.session_state.chat_history):
            render_turn(turn, images_by_ref, key_suffix=f"hist{idx}")

    web_on = st.session_state.web_search_enabled
    st.caption(f"Web search: **{'On' if web_on else 'Off'}**  ·  toggle it in the sidebar")

    prompt = st.chat_input(
        "Ask a question about the document..." if doc is not None else "Upload a document first",
        disabled=doc is None,
    )

    if prompt and doc is not None:
        try:
            with st.spinner("Thinking..."):
                agent_answer = run_agent(
                    prompt,
                    document_name=doc["result"].document,
                    images=doc["result"].images,
                    web_search_enabled=st.session_state.web_search_enabled,
                )
            turn = asdict(agent_answer)
            turn["asked_at"] = datetime.now().isoformat(timespec="seconds")
        except Exception as e:
            logger.exception("Agent call failed for question %r", prompt)
            st.error(f"The assistant hit an error answering that question: {e}")
            turn = {
                "question": prompt,
                "answer": "Something went wrong while answering this question.",
                "source_type": "not_found",
                "sources": [],
                "confidence": 0.0,
                "tool_calls": [],
                "asked_at": datetime.now().isoformat(timespec="seconds"),
                "error": f"{type(e).__name__}: {e}",
            }

        st.session_state.chat_history.append(turn)
        render_turn(turn, images_by_ref, key_suffix=f"hist{len(st.session_state.chat_history) - 1}")

with tab_images:
    if doc is None:
        st.info("Upload a document in the sidebar to see its extracted images.")
    elif not doc["result"].images:
        st.write("No images were extracted from this document.")
    else:
        st.caption("Click an image's \"Ask\" button to ask a question about that specific image.")
        images = doc["result"].images
        cols = st.columns(3)
        for i, img in enumerate(images):
            with cols[i % 3]:
                st.image(img.data, caption=f"{img.image_reference} (p{img.page_or_slide})", use_container_width=True)

                if st.button("Generate caption", key=f"cap_{i}", use_container_width=True):
                    try:
                        with st.spinner("Captioning..."):
                            caption = caption_image(img.data, img.ext)
                        st.caption(f"*{caption}*")
                    except Exception as e:
                        logger.exception("Captioning failed for %s", img.image_reference)
                        st.error(f"Captioning failed: {e}")

                with st.form(key=f"imgform_{i}", clear_on_submit=True):
                    q = st.text_input(
                        "Ask about this image", key=f"imgq_{i}",
                        label_visibility="collapsed", placeholder="Ask about this image...",
                    )
                    submitted = st.form_submit_button("Ask", use_container_width=True)

                if submitted and q:
                    try:
                        with st.spinner("Looking at the image..."):
                            answer = ask_about_image(q, img)
                        turn = asdict(answer)
                        turn["asked_at"] = datetime.now().isoformat(timespec="seconds")
                    except Exception as e:
                        logger.exception("Image Q&A failed for %s", img.image_reference)
                        st.error(f"Couldn't answer that question: {e}")
                        turn = {
                            "question": q,
                            "answer": "Something went wrong while answering this question.",
                            "source_type": "not_found",
                            "sources": [],
                            "confidence": 0.0,
                            "asked_at": datetime.now().isoformat(timespec="seconds"),
                            "error": f"{type(e).__name__}: {e}",
                        }

                    st.session_state.chat_history.append(turn)
                    st.success(turn["answer"][:150] + ("..." if len(turn["answer"]) > 150 else ""))
                    _confidence_badge(turn["confidence"], turn["source_type"])
                    st.caption("Full details (sources, JSON, export) added to the Chat tab.")
                st.divider()
