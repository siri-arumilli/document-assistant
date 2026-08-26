from __future__ import annotations

import anthropic

from config import config

# Single shared client so every caller (captioning, image Q&A, ...) reuses
# one connection instead of constructing its own.
client = anthropic.Anthropic(api_key=config.anthropic_api_key)

IMAGE_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}
