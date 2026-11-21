"""Structural response validation for model-owned intake, not semantic repair.

Hold one bounded model response until its stream has completed successfully.
Neither truncated prose nor partial tool calls can reach output/dispatch. The
caller-facing service owns bounded retry and language-specific technical fallback.
"""

import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from openai.types.chat import ChatCompletionChunk

# PIPECAT_TOOL_STREAM_WORKAROUND TODO(remove): see the module's deletion checklist.
from intake_bot.pipecat_tool_stream_workaround import normalize_tool_stream
from intake_bot.tool_markup import find_tool_markup_start


class UnusableLLMResponseError(RuntimeError):
    """A completed inference produced no usable, complete response."""


def parse_json_tool_markup(text: str) -> tuple[str, dict[str, Any]] | None:
    """Decode a transport envelope only; preserve every argument's JSON type."""
    match = re.fullmatch(
        r"<tool_call>\s*(\{.*\})\s*</tool_call>", text.strip(), re.DOTALL
    )
    inline = re.fullmatch(
        r"<\|tool_call>\s*call:([A-Za-z_]\w*)\s*(\{.*\})\s*<tool_call\|>",
        text.strip(),
        re.DOTALL,
    )
    if match is not None:
        encoded = match.group(1)
    elif inline is not None:
        encoded = inline.group(2)
    else:
        return None
    try:
        payload = json.loads(encoded)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if inline is not None:
        return inline.group(1), payload
    function = payload.get("function", payload)
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    arguments = function.get("arguments")
    if isinstance(name, str) and isinstance(arguments, dict):
        return name, arguments
    return None


async def validated_response_stream(
    stream: AsyncIterator[ChatCompletionChunk],
    *,
    observe_text: Callable[[str], None],
) -> AsyncIterator[ChatCompletionChunk]:
    chunks = []
    text = []
    has_text = False
    has_tools = False
    finish_reason = None
    async for chunk in normalize_tool_stream(stream):
        chunks.append(chunk)
        for choice in chunk.choices or []:
            if choice.delta:
                if choice.delta.content:
                    text.append(choice.delta.content)
                    observe_text(choice.delta.content)
                has_text = has_text or bool((choice.delta.content or "").strip())
                has_tools = has_tools or bool(choice.delta.tool_calls)
            finish_reason = choice.finish_reason or finish_reason
    if has_tools and find_tool_markup_start("".join(text), final=True) is not None:
        raise UnusableLLMResponseError("mixed_native_and_markup")
    if finish_reason not in {"stop", "tool_calls"}:
        raise UnusableLLMResponseError("incomplete_response")
    if not has_text and not has_tools:
        raise UnusableLLMResponseError("empty_response")
    for chunk in chunks:
        yield chunk
