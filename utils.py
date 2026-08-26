from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from loaders.base_loader import TextUnit

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


@dataclass
class Chunk:
    document: str
    format: str
    page_or_slide: int
    text: str


def chunk_text_units(
    text_units: Iterable[TextUnit],
    document_format: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk each text unit independently so every chunk keeps its exact page/slide number."""
    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for unit in text_units:
        text = unit.text
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(
                Chunk(
                    document=unit.document,
                    format=document_format,
                    page_or_slide=unit.page_or_slide,
                    text=text[start:end],
                )
            )
            if end >= len(text):
                break
            start += step

    return chunks
