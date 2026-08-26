from __future__ import annotations

import io
import logging
from pathlib import Path

from docx import Document

from loaders.base_loader import BaseLoader, ImageUnit, LoaderError, LoadResult, TextUnit
from loaders.legacy_convert import convert_to_modern_format

logger = logging.getLogger(__name__)

# python-docx only reads the .docx (OOXML/zip) format. Legacy binary .doc files
# are converted to .docx via LibreOffice first (see legacy_convert.py).
WORDS_PER_PAGE = 500


class DocxLoader(BaseLoader):
    format_name = "DOCX"

    def load(self, filename: str, file_bytes: bytes) -> LoadResult:
        size_error = self.check_size(file_bytes)
        if size_error:
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=size_error)

        if Path(filename).suffix.lower() == ".doc":
            file_bytes = convert_to_modern_format(filename, file_bytes, "docx")

        try:
            doc = Document(io.BytesIO(file_bytes))
        except Exception as e:
            logger.warning("Failed to open Word file '%s': %s", filename, e)
            raise LoaderError(f"Unsupported or corrupt Word file: {e}") from e

        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        total_words = sum(len(p.split()) for p in paragraphs)
        estimated_pages = max(1, -(-total_words // WORDS_PER_PAGE))  # ceil division

        page_error = self.check_page_count(estimated_pages)
        if page_error:
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=page_error)

        text_units: list[TextUnit] = []
        page_number = 1
        buffer: list[str] = []
        word_count = 0
        for para in paragraphs:
            buffer.append(para)
            word_count += len(para.split())
            if word_count >= WORDS_PER_PAGE:
                text_units.append(TextUnit(document=filename, page_or_slide=page_number, text="\n".join(buffer)))
                buffer = []
                word_count = 0
                page_number += 1
        if buffer:
            text_units.append(TextUnit(document=filename, page_or_slide=page_number, text="\n".join(buffer)))

        images: list[ImageUnit] = []
        image_index = 0
        for rel in doc.part.rels.values():
            if "image" not in rel.reltype:
                continue
            image_index += 1
            try:
                blob = rel.target_part.blob
                ext = rel.target_part.content_type.split("/")[-1]
            except Exception as e:
                logger.warning("Skipping unreadable image in '%s': %s", filename, e)
                continue

            images.append(
                ImageUnit(
                    document=filename,
                    page_or_slide=None,
                    image_reference=f"{filename}-img{image_index}",
                    data=blob,
                    ext=ext,
                )
            )

        return LoadResult(
            document=filename,
            format=self.format_name,
            accepted=True,
            text_units=text_units,
            images=images,
        )
