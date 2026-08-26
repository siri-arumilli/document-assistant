from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from db.connection import get_connection
from embeddings import embed_texts
from loaders.base_loader import ImageUnit, LoadResult
from utils import Chunk

# pgvector's <=> ordering always returns the top_k *closest* rows, even when
# every chunk is semantically unrelated to the query (e.g. a trivia question
# against a revenue report) — there's no floor built into "ORDER BY ... LIMIT
# k". Without this cutoff, an off-topic question would still come back with
# "results" and let a caller claim it's grounded in the document. Calibrated
# against this project's own test documents with all-MiniLM-L6-v2: on-topic
# questions scored 0.27-0.60 cosine similarity, off-topic ones scored -0.02
# to 0.16 — 0.2 sits in the gap between them.
MIN_SIMILARITY = 0.2


@dataclass
class RetrievedChunk:
    """Source attribution for one retrieved chunk (Question 6): every chunk
    surfaced by retrieve_chunks carries enough to cite it — document, format,
    page/slide, and a similarity score — regardless of how the caller uses it
    (shown in the UI, logged, or both)."""

    document: str
    format: str
    page_or_slide: Optional[int]
    content: str
    similarity: float


def insert_document(result: LoadResult, page_count: Optional[int] = None) -> int:
    """Insert one row into documents and return its id."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (filename, format, accepted, reject_reason, page_count)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (result.document, result.format, result.accepted, result.reject_reason, page_count),
            )
            document_id = cur.fetchone()[0]
        conn.commit()
    return document_id


def insert_chunks(document_id: int, chunks: list[Chunk]) -> None:
    """Embed every chunk's text and store (content, embedding) rows for it."""
    if not chunks:
        return

    vectors = embed_texts([c.text for c in chunks])

    with get_connection() as conn:
        with conn.cursor() as cur:
            for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
                cur.execute(
                    """
                    INSERT INTO chunks
                        (document_id, document_name, format, page_or_slide, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, chunk.document, chunk.format, chunk.page_or_slide, index, chunk.text, vector),
                )
        conn.commit()


def insert_images(document_id: int, images: list[ImageUnit], format: str) -> None:
    if not images:
        return

    with get_connection() as conn:
        with conn.cursor() as cur:
            for img in images:
                cur.execute(
                    """
                    INSERT INTO images
                        (document_id, document_name, format, page_or_slide, image_reference, image_ext, image_data)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, img.document, format, img.page_or_slide, img.image_reference, img.ext, img.data),
                )
        conn.commit()


def retrieve_chunks(question: str, top_k: int = 5, document_name: Optional[str] = None) -> list[RetrievedChunk]:
    """Embed the question and return the top_k most similar chunks via pgvector cosine search."""
    query_embedding = embed_texts([question])[0]

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Explicit ::vector cast: bare %s binds as a numeric[] array param,
            # and `vector <=> numeric[]` has no operator overload — the cast
            # is what lets Postgres apply pgvector's float8[]->vector cast.
            if document_name:
                cur.execute(
                    """
                    SELECT document_name, format, page_or_slide, content, embedding <=> %s::vector AS distance
                    FROM chunks
                    WHERE embedding IS NOT NULL AND document_name = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, document_name, query_embedding, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT document_name, format, page_or_slide, content, embedding <=> %s::vector AS distance
                    FROM chunks
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, top_k),
                )
            rows = cur.fetchall()

    # pgvector's <=> is cosine distance = 1 - cosine similarity (embeddings are
    # normalized in embeddings.py), so similarity is a direct, cheap conversion.
    candidates = [
        RetrievedChunk(document=doc, format=fmt, page_or_slide=page, content=content, similarity=1 - distance)
        for doc, fmt, page, content, distance in rows
    ]
    # Drop anything below the relevance floor rather than handing a caller
    # its "closest" rows regardless of whether they're actually on-topic —
    # see MIN_SIMILARITY above.
    return [rc for rc in candidates if rc.similarity >= MIN_SIMILARITY]
