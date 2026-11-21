"""PIPECAT_TOOL_STREAM_WORKAROUND: temporary streamed tool-call compatibility.

Pipecat 1.16.0 assumes dense, sequential tool indices and overwrites IDs on name
continuations. Support only one choice, one tool per delta, stable nonnegative
SDK integer indices, unique IDs, and sequential (not interleaved) complete calls.
Text/usage stay streaming; original chunks stay untouched. SDK coercion before
this seam cannot be detected here.

Remove this module and its bot.py/all_llm_response.py hooks when a released upstream fix passes the
raw sentinels in tests/test_pipecat_tool_stream_upstream.py AND application tests.
Plan/deletion checklist: docs/pipecat-tool-stream-workaround.md
Upstream: https://github.com/pipecat-ai/pipecat/pull/5342
          https://github.com/pipecat-ai/pipecat/pull/6306
"""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version

from loguru import logger
from openai.types.chat import ChatCompletionChunk


@cache
def _warn_active() -> None:
    logger.warning(
        "PIPECAT_TOOL_STREAM_WORKAROUND active for pipecat-ai={}; "
        "review/remove after upstream fixes: docs/pipecat-tool-stream-workaround.md",
        version("pipecat-ai"),
    )


class UnsupportedToolStreamError(ValueError):
    """A structural incompatibility; the reason contains no provider payload."""

    response_id: str | None = None


@dataclass
class _Call:
    dense_index: int
    id: str
    name: str = ""
    arguments: str = ""

    def validate(self) -> None:
        if not self.name:
            raise UnsupportedToolStreamError("missing_function_name")
        try:
            arguments = json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            # Never allow Pipecat's parse-error log to echo raw argument values.
            raise UnsupportedToolStreamError("invalid_arguments_json") from None
        if not isinstance(arguments, dict):
            raise UnsupportedToolStreamError("invalid_arguments_object")


async def normalize_tool_stream(
    stream: AsyncIterator[ChatCompletionChunk],
) -> AsyncIterator[ChatCompletionChunk]:
    """Normalize supported calls or raise before the parser can dispatch any.

    This relies on Pipecat buffering all calls until successful iterator
    exhaustion. Late-rejection pipeline tests must keep verifying that assumption
    on upgrades. Cancellation/SDK errors propagate without accepting partial calls.
    """
    _warn_active()
    calls: dict[int, _Call] = {}
    ids: set[str] = set()
    finish_reason: str | None = None
    response_id: str | None = None
    iterator = stream.__aiter__()
    try:
        async for chunk in iterator:
            response_id = chunk.id
            if len(chunk.choices or []) > 1:
                raise UnsupportedToolStreamError("multiple_choices")
            choice = chunk.choices[0] if chunk.choices else None
            if choice is not None:
                if type(choice.index) is not int or choice.index != 0:
                    raise UnsupportedToolStreamError("unsupported_choice")
                if getattr(choice, "message", None):
                    raise UnsupportedToolStreamError("nonstreaming_message")
                if not choice.delta:
                    raise UnsupportedToolStreamError("missing_delta")
                if choice.delta.function_call:
                    raise UnsupportedToolStreamError("legacy_function_call")
                if finish_reason and (choice.delta.tool_calls or choice.delta.content):
                    raise UnsupportedToolStreamError("fragment_after_finish")
                if choice.finish_reason:
                    if finish_reason and choice.finish_reason != finish_reason:
                        raise UnsupportedToolStreamError("conflicting_finish_reason")
                    finish_reason = choice.finish_reason
            tools = choice.delta.tool_calls if choice else None
            if choice is not None and tools:
                if choice.delta.content:
                    raise UnsupportedToolStreamError("mixed_content_and_tools")
                if len(tools) != 1:
                    raise UnsupportedToolStreamError("multiple_tools")
                tool = tools[0]
                index = getattr(tool, "index", None)
                if type(index) is not int or index < 0:
                    raise UnsupportedToolStreamError("invalid_index")
                if tool.id is not None and not isinstance(tool.id, str):
                    raise UnsupportedToolStreamError("invalid_call_id")
                if index not in calls:
                    if not tool.id:
                        raise UnsupportedToolStreamError("missing_call_id")
                    if tool.id in ids:
                        raise UnsupportedToolStreamError("duplicate_call_id")
                    calls[index] = _Call(len(calls), tool.id)
                    ids.add(tool.id)
                call = calls[index]
                if call.dense_index != len(calls) - 1:
                    raise UnsupportedToolStreamError("interleaved_calls")
                if tool.id and tool.id != call.id:
                    raise UnsupportedToolStreamError("conflicting_call_id")
                if tool.function:
                    for value in (tool.function.name, tool.function.arguments):
                        if value is not None and not isinstance(value, str):
                            raise UnsupportedToolStreamError(
                                "invalid_function_fragment"
                            )
                    call.name += tool.function.name or ""
                    call.arguments += tool.function.arguments or ""
                normalized_tool = tool.model_copy(
                    update={"index": call.dense_index, "id": call.id}
                )
                delta = choice.delta.model_copy(
                    update={"tool_calls": [normalized_tool]}
                )
                normalized_choice = choice.model_copy(update={"delta": delta})
                chunk = chunk.model_copy(update={"choices": [normalized_choice]})
            yield chunk
        if finish_reason == "tool_calls" and not calls:
            raise UnsupportedToolStreamError("empty_tool_response")
        if calls and finish_reason != "tool_calls":
            raise UnsupportedToolStreamError("incomplete_tool_response")
        for call in calls.values():
            call.validate()
    except UnsupportedToolStreamError as error:
        error.response_id = response_id
        raise
    finally:
        try:
            if hasattr(iterator, "aclose"):
                await iterator.aclose()
        finally:
            if hasattr(stream, "close"):
                await stream.close()
            elif stream is not iterator and hasattr(stream, "aclose"):
                await stream.aclose()
