"""Bonus 1 — Web Search Fallback.

A thin wrapper around Anthropic's built-in `web_search` server tool, billed
through the same ANTHROPIC_API_KEY as every other call in this project (no
separate provider or key). `web_search()` runs one focused lookup and returns
the answer text plus the source URLs Claude actually relied on, so the agent
can surface them under source_type="web".

A third-party provider (Tavily / Serper / Bing) is a possible alternative — it
would read WEB_SEARCH_API_KEY from config and replace the body of
`web_search()` — but the default here needs no extra signup.
"""

from __future__ import annotations

import logging

from anthropic_client import client
from qa import QA_MODEL

logger = logging.getLogger(__name__)

# The dynamic-filtering variant (web_search_20260209) is available on
# claude-sonnet-5; the basic variant is the portable fallback. We try the
# newer one first and fall back on a validation error from the API.
WEB_SEARCH_TOOL_TYPES = ("web_search_20260209", "web_search_20250305")
MAX_WEB_SEARCHES = 5
MAX_PAUSE_ROUNDS = 4

WEB_SEARCH_SYSTEM_PROMPT = (
    "You are a web research assistant. Use the web_search tool to find current, "
    "authoritative information answering the user's question, then give a "
    "concise, factual answer grounded in what the search returned. If the "
    "results don't support a confident answer, say so plainly instead of "
    "guessing."
)


def _extract(response, answer_parts: list[str], cited_urls: list[str], result_urls: list[str]) -> None:
    """Pull answer text and URLs out of one response's content blocks."""
    answer_parts.clear()
    for block in response.content:
        if block.type == "text":
            answer_parts.append(block.text)
            for cite in getattr(block, "citations", None) or []:
                url = getattr(cite, "url", None)
                if url and url not in cited_urls:
                    cited_urls.append(url)
        elif block.type == "web_search_tool_result":
            content = block.content
            if isinstance(content, list):
                for item in content:
                    url = getattr(item, "url", None)
                    if url and url not in result_urls:
                        result_urls.append(url)
            else:
                logger.warning(
                    "web_search returned an error: %s",
                    getattr(content, "error_code", content),
                )


def web_search(query: str) -> tuple[str, list[str]]:
    """Run an Anthropic web-search-backed lookup for `query`.

    Returns (answer_text, source_urls). source_urls is deduped in first-seen
    order, taken from the citations Claude attached to its answer and falling
    back to every URL the search itself returned. An empty answer and empty
    URL list together mean the search turned up nothing usable.
    """
    last_error: Exception | None = None

    for tool_type in WEB_SEARCH_TOOL_TYPES:
        tool = {"type": tool_type, "name": "web_search", "max_uses": MAX_WEB_SEARCHES}
        messages: list = [{"role": "user", "content": query}]
        answer_parts: list[str] = []
        cited_urls: list[str] = []
        result_urls: list[str] = []

        try:
            for _ in range(MAX_PAUSE_ROUNDS):
                response = client.messages.create(
                    model=QA_MODEL,
                    max_tokens=1024,
                    system=WEB_SEARCH_SYSTEM_PROMPT,
                    messages=messages,
                    tools=[tool],
                )
                _extract(response, answer_parts, cited_urls, result_urls)
                if response.stop_reason == "pause_turn":
                    messages.append({"role": "assistant", "content": response.content})
                    continue
                break
        except Exception as e:  # noqa: BLE001 — try the next tool variant, then give up
            last_error = e
            logger.warning("web_search with tool_type=%s failed: %s", tool_type, e)
            continue

        answer_text = "\n".join(p.strip() for p in answer_parts if p.strip()).strip()
        # Prefer the URLs Claude actually cited; otherwise fall back to the top
        # few result URLs so "sources" stays a short, useful list.
        return answer_text, (cited_urls or result_urls[:5])

    logger.error("web_search failed for all tool variants: %s", last_error)
    return "", []
