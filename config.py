import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str
    database_url: str
    web_search_api_key: str
    max_file_size_mb: float
    max_pages_per_document: int


def _fail(message: str) -> None:
    sys.stderr.write(f"Configuration error: {message}\n")
    raise SystemExit(1)


def load_config() -> Config:
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    database_url = os.getenv("DATABASE_URL", "").strip()

    if not anthropic_api_key:
        _fail("ANTHROPIC_API_KEY is missing. Set it in your .env file.")
    if not database_url:
        _fail("DATABASE_URL is missing. Set it in your .env file.")

    try:
        max_file_size_mb = float(os.getenv("MAX_FILE_SIZE_MB", "20"))
    except ValueError:
        _fail("MAX_FILE_SIZE_MB must be a number.")

    try:
        max_pages_per_document = int(os.getenv("MAX_PAGES_PER_DOCUMENT", "20"))
    except ValueError:
        _fail("MAX_PAGES_PER_DOCUMENT must be an integer.")

    return Config(
        anthropic_api_key=anthropic_api_key,
        database_url=database_url,
        web_search_api_key=os.getenv("WEB_SEARCH_API_KEY", "").strip(),
        max_file_size_mb=max_file_size_mb,
        max_pages_per_document=max_pages_per_document,
    )


# Single source of truth: every loader reads limits from this instance
# instead of re-hardcoding 20MB / 20 pages.
config = load_config()
