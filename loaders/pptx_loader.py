from __future__ import annotations

import io
import logging
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from loaders.base_loader import BaseLoader, ImageUnit, LoaderError, LoadResult, TextUnit
from loaders.legacy_convert import convert_to_modern_format

logger = logging.getLogger(__name__)

# python-pptx only reads the .pptx (OOXML/zip) format. Legacy binary .ppt files
# are converted to .pptx via LibreOffice first (see legacy_convert.py).


class PptxLoader(BaseLoader):
    format_name = "PPTX"

    def load(self, filename: str, file_bytes: bytes) -> LoadResult:
        size_error = self.check_size(file_bytes)
        if size_error:
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=size_error)

        if Path(filename).suffix.lower() == ".ppt":
            file_bytes = convert_to_modern_format(filename, file_bytes, "pptx")

        try:
            prs = Presentation(io.BytesIO(file_bytes))
        except Exception as e:
            logger.warning("Failed to open PowerPoint file '%s': %s", filename, e)
            raise LoaderError(f"Unsupported or corrupt PowerPoint file: {e}") from e

        slide_count = len(prs.slides)
        page_error = self.check_page_count(slide_count)
        if page_error:
            return LoadResult(document=filename, format=self.format_name, accepted=False, reject_reason=page_error)

        text_units: list[TextUnit] = []
        images: list[ImageUnit] = []

        for slide_index, slide in enumerate(prs.slides, start=1):
            texts: list[str] = []
            image_index = 0
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    texts.append(shape.text_frame.text.strip())

                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    image_index += 1
                    try:
                        image = shape.image
                    except Exception as e:
                        logger.warning(
                            "Skipping unreadable image on slide %s of '%s': %s",
                            slide_index, filename, e,
                        )
                        continue

                    images.append(
                        ImageUnit(
                            document=filename,
                            page_or_slide=slide_index,
                            image_reference=f"{filename}-s{slide_index}-img{image_index}",
                            data=image.blob,
                            ext=image.ext,
                        )
                    )

            if texts:
                text_units.append(TextUnit(document=filename, page_or_slide=slide_index, text="\n".join(texts)))

        return LoadResult(
            document=filename,
            format=self.format_name,
            accepted=True,
            text_units=text_units,
            images=images,
        )
