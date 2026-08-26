from __future__ import annotations

import base64
import logging

import streamlit as st

from anthropic_client import IMAGE_MEDIA_TYPES, client

logger = logging.getLogger(__name__)

CAPTION_MODEL = "claude-haiku-4-5-20251001"


@st.cache_data(show_spinner=False)
def caption_image(data: bytes, ext: str) -> str:
    """Caption one image with Claude Vision.

    Cached on (data, ext) so an identical image is never billed twice, even
    across Streamlit reruns (the whole script reruns on every interaction)
    or repeat views of the catalogue. Called lazily, on demand, from the UI
    rather than eagerly during ingestion — see app.py for the rationale.
    """
    media_type = IMAGE_MEDIA_TYPES.get(ext.lower())
    if media_type is None:
        return "(caption unavailable — unsupported image format)"

    try:
        response = client.messages.create(
            model=CAPTION_MODEL,
            max_tokens=60,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": base64.b64encode(data).decode("ascii"),
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "Caption this image in one short, plain sentence "
                                "(max ~15 words) suitable for a document catalogue entry."
                            ),
                        },
                    ],
                }
            ],
        )
        return response.content[0].text.strip()
    except Exception as e:
        logger.warning("Vision captioning failed: %s", e)
        return "(caption unavailable)"
