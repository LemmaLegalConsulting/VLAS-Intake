"""Known tool markup boundaries shared by recovery and the TTS safety filter."""

import re

_TOOL_TAG_NAMES = ("tool_call", "function", "function_call", "start_function_call")
_TOOL_TAG = re.compile(
    rf"<(?P<prefix>/?\|?)(?P<name>{'|'.join(_TOOL_TAG_NAMES)})"
    r"(?=[\s=>|/]|$)",
    re.IGNORECASE,
)
_TOOL_PREFIXES = tuple(
    f"<{prefix}{name}" for prefix in ("", "/", "|") for name in _TOOL_TAG_NAMES
)


def find_tool_markup_start(text: str, *, final: bool = False) -> int | None:
    """Hold ambiguous suffixes until the next chunk establishes a tag or prose."""
    match = _TOOL_TAG.search(text)
    start = match.start() if match else None
    suffix_start = text.rfind("<")
    if suffix_start >= 0:
        suffix = text[suffix_start:].lower()
        # At end of response a lone angle bracket is ordinary text, but a
        # truncated known tag name must not reach speech.
        if (not final or suffix not in {"<", "</", "<|"}) and any(
            prefix.startswith(suffix) for prefix in _TOOL_PREFIXES
        ):
            start = min(start, suffix_start) if start is not None else suffix_start
    return start


class ToolMarkupSanitizer:
    """Stream prose while suppressing known tool spans, including incomplete ones.

    Incomplete tags are buffered. Once a tool span opens, its body
    is discarded until the matching close; an unclosed span lasts to turn end.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._open_tags: list[str] = []

    def feed(self, text: str, *, final: bool = False) -> str:
        text = self._pending + text
        self._pending = ""
        output: list[str] = []
        while text:
            start = find_tool_markup_start(text, final=final)
            if start is None:
                if not self._open_tags:
                    output.append(text)
                break
            if not self._open_tags:
                output.append(text[:start])
            text = text[start:]
            match = _TOOL_TAG.match(text)
            if match is None:
                if not final:
                    self._pending = text
                break
            end = text.find(">", match.end())
            if end < 0:
                if not final:
                    self._pending = text
                break
            name = match["name"].lower()
            closing = "/" in match["prefix"] or text[match.end() : end].strip() == "|"
            if closing:
                if name in self._open_tags:
                    # A close for an outer span also discards malformed inner spans.
                    index = len(self._open_tags) - 1 - self._open_tags[::-1].index(name)
                    del self._open_tags[index:]
            elif not text[:end].endswith("/"):
                self._open_tags.append(name)
            text = text[end + 1 :]
        if final:
            self._pending = ""
            self._open_tags.clear()
        return "".join(output)
