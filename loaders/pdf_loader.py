from __future__ import annotations

import logging

import fitz  # PyMuPDF

from loaders.base_loader import BaseLoader, ImageUnit, LoaderError, LoadResult, TextUnit

logger = logging.getLogger(__name__)


class PDFLoader(BaseLoader):
    format_name = "PDF"

    def load(self, filename: str, file_bytes: bytes) -> LoadResult:
        size_error = self.check_size(file_bytes)
        if size_error:
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=size_error)

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as e:
            logger.warning("Failed to open PDF '%s': %s", filename, e)
            raise LoaderError(f"Corrupt or unreadable PDF: {e}") from e

        page_count = doc.page_count
        page_error = self.check_page_count(page_count)
        if page_error:
            doc.close()
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=page_error)

        text_units: list[TextUnit] = []
        images: list[ImageUnit] = []

        for page_index in range(page_count):
            page = doc.load_page(page_index)
            page_number = page_index + 1

            text = page.get_text().strip()
            if text:
                text_units.append(TextUnit(document=filename, page_or_slide=page_number, text=text))

            for image_index, img in enumerate(page.get_images(full=True), start=1):
                xref = img[0]
                try:
                    base_image = doc.extract_image(xref)
                except Exception as e:
                    logger.warning(
                        "Skipping unreadable image (xref=%s) on page %s of '%s': %s",
                        xref, page_number, filename, e,
                    )
                    continue

                images.append(
                    ImageUnit(
                        document=filename,
                        page_or_slide=page_number,
                        image_reference=f"{filename}-p{page_number}-img{image_index}",
                        data=base_image["image"],
                        ext=base_image["ext"],
                    )
                )

        doc.close()
        return LoadResult(
            document=filename,
            format=self.format_name,
            accepted=True,
            text_units=text_units,
            images=images,
        )
