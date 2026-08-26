from __future__ import annotations

from pathlib import Path

from loaders.base_loader import BaseLoader, ImageUnit, LoaderError, LoadResult, TextUnit
from loaders.docx_loader import DocxLoader
from loaders.pdf_loader import PDFLoader
from loaders.pptx_loader import PptxLoader

_EXTENSION_TO_LOADER = {
    ".pdf": PDFLoader,
    ".docx": DocxLoader,
    ".doc": DocxLoader,
    ".pptx": PptxLoader,
    ".ppt": PptxLoader,
}


def get_loader(filename: str, max_file_size_mb: float, max_pages: int) -> BaseLoader:
    ext = Path(filename).suffix.lower()
    loader_cls = _EXTENSION_TO_LOADER.get(ext)
    if loader_cls is None:
        raise LoaderError(f"Unsupported file extension '{ext}'.")
    return loader_cls(max_file_size_mb=max_file_size_mb, max_pages=max_pages)


__all__ = [
    "get_loader",
    "BaseLoader",
    "LoaderError",
    "LoadResult",
    "TextUnit",
    "ImageUnit",
]
