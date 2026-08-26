from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


class LoaderError(Exception):
    """Raised for unsupported or corrupt files; callers should catch this and skip the file."""


@dataclass
class TextUnit:
    document: str
    page_or_slide: int
    text: str


@dataclass
class ImageUnit:
    document: str
    page_or_slide: Optional[int]
    image_reference: str
    data: bytes
    ext: str


@dataclass
class LoadResult:
    document: str
    format: str
    accepted: bool
    reject_reason: Optional[str] = None
    text_units: list[TextUnit] = field(default_factory=list)
    images: list[ImageUnit] = field(default_factory=list)


class BaseLoader:
    """Shared interface for all format loaders: size/page limit checks + a load() contract."""

    format_name = "unknown"

    def __init__(self, max_file_size_mb: float, max_pages: int):
        self.max_file_size_mb = max_file_size_mb
        self.max_pages = max_pages

    def check_size(self, file_bytes: bytes) -> Optional[str]:
        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > self.max_file_size_mb:
            return (
                f"File is {size_mb:.1f}MB, which exceeds the "
                f"{self.max_file_size_mb}MB limit (MAX_FILE_SIZE_MB)."
            )
        return None

    def check_page_count(self, page_count: int) -> Optional[str]:
        if page_count > self.max_pages:
            return (
                f"Document has {page_count} pages/slides, which exceeds the "
                f"{self.max_pages}-page limit (MAX_PAGES_PER_DOCUMENT)."
            )
        return None

    def load(self, filename: str, file_bytes: bytes) -> LoadResult:
        raise NotImplementedError
