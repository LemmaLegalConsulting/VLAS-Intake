"""Observe OpenAI-compatible streams without logging caller or argument values."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from loguru import logger
from openai import AsyncStream
from openai.types.chat import ChatCompletionChunk


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _function_metadata(function: Any) -> dict[str, Any]:
    arguments = _field(function, "arguments")
    return {
        "name": _field(function, "name"),
        "argument_chars": len(arguments) if isinstance(arguments, str) else 0,
    }


def _tool_metadata(tool: Any) -> dict[str, Any]:
    return {
        "index": _field(tool, "index"),
        "has_id": bool(_field(tool, "id")),
        **_function_metadata(_field(tool, "function")),
    }


async def log_llm_response(
    stream: AsyncStream[ChatCompletionChunk] | AsyncIterator[ChatCompletionChunk],
    *,
    call_id: str,
    model: str,
) -> AsyncIterator[ChatCompletionChunk]:
    """Log tool-bearing/finish chunks before parsing, then a response summary.

    Chunks pass through unchanged. IDs are recorded only as presence flags;
    content and arguments are counted, never logged. Both the iterator and the
    underlying HTTP stream are closed even when inference is interrupted.
    """
    identity = {
        "call_id": call_id,
        "request_id": uuid.uuid4().hex[:12],
        "model": model,
    }
    summary: dict[str, Any] = {
        "chunks": 0,
        "content_chars": 0,
        "tool_call_fragments": 0,
        "missing_tool_indices": 0,
        "legacy_function_call_fragments": 0,
        "message_tool_call_fragments": 0,
        "finish_reasons": [],
    }
    status = "interrupted"
    iterator = stream.__aiter__()
    try:
        async for chunk in iterator:
            summary["chunks"] += 1
            for choice in chunk.choices or []:
                delta = choice.delta
                tools = [
                    _tool_metadata(tool) for tool in _field(delta, "tool_calls") or []
                ]
                legacy = _field(delta, "function_call")
                message_tools = [
                    _tool_metadata(tool)
                    for tool in _field(_field(choice, "message"), "tool_calls") or []
                ]
                content = _field(delta, "content")
                content_chars = len(content) if isinstance(content, str) else 0
                summary["content_chars"] += content_chars
                summary["tool_call_fragments"] += len(tools)
                summary["missing_tool_indices"] += sum(
                    tool["index"] is None for tool in tools
                )
                summary["legacy_function_call_fragments"] += int(legacy is not None)
                summary["message_tool_call_fragments"] += len(message_tools)
                if choice.finish_reason:
                    summary["finish_reasons"].append(choice.finish_reason)
                if tools or legacy is not None or message_tools or choice.finish_reason:
                    record = {
                        **identity,
                        "event": "chunk",
                        "chunk": summary["chunks"],
                        "choice_index": choice.index,
                        "finish_reason": choice.finish_reason,
                        "content_chars": content_chars,
                        "tool_calls": tools,
                        "legacy_function_call": (
                            _function_metadata(legacy) if legacy is not None else None
                        ),
                        "message_tool_calls": message_tools,
                    }
                    logger.info(
                        "llm_response_metadata {}",
                        json.dumps(record, separators=(",", ":")),
                    )
            yield chunk
        status = "complete"
    except Exception:
        status = "error"
        raise
    finally:
        try:
            if hasattr(iterator, "aclose"):
                await iterator.aclose()
        finally:
            try:
                if hasattr(stream, "close"):
                    await stream.close()
                elif stream is not iterator and hasattr(stream, "aclose"):
                    await stream.aclose()
            finally:
                logger.info(
                    "llm_response_metadata {}",
                    json.dumps(
                        {**identity, "event": "end", "status": status, **summary},
                        separators=(",", ":"),
                    ),
                )
