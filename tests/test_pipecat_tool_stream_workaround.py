"""PIPECAT_TOOL_STREAM_WORKAROUND: removable adapter contract tests."""

import asyncio
import os
import subprocess
import sys
from importlib.metadata import version

import pytest
from loguru import logger
from openai.types.chat import ChatCompletionChunk

from intake_bot.pipecat_tool_stream_workaround import (
    UnsupportedToolStreamError,
    normalize_tool_stream,
)
from intake_bot.utils.llm_response_logging import log_llm_response
from tests.fixtures.tool_stream import chunk, replay_client, tool


def test_workaround_activation_is_obvious_but_only_warns_once_per_process():
    code = """
import asyncio
from openai.types.chat import ChatCompletionChunk
from intake_bot.pipecat_tool_stream_workaround import normalize_tool_stream
async def source():
    yield ChatCompletionChunk.model_validate({"id":"test","object":"chat.completion.chunk","created":0,"model":"test","choices":[]})
async def main():
    for _ in range(2):
        _ = [item async for item in normalize_tool_stream(source())]
asyncio.run(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
    )
    assert result.stderr.count("PIPECAT_TOOL_STREAM_WORKAROUND") == 1
    assert version("pipecat-ai") in result.stderr
    assert "docs/phonellm-tool-stream-compatibility-plan.md" in result.stderr


@pytest.mark.asyncio
async def test_metadata_observer_sees_original_indices_without_argument_or_id_values():
    logs = []
    sink = logger.add(
        lambda message: logs.append(str(message)),
        filter=lambda record: "llm_response_metadata" in record["message"],
    )
    try:
        async with replay_client(
            [
                chunk(
                    {
                        "tool_calls": [
                            tool(
                                7,
                                id="opaque-sensitive-id",
                                name="record_value",
                                arguments='{"value":"PRIVATE_VALUE"}',
                            )
                        ]
                    }
                ),
                chunk(finish_reason="tool_calls"),
            ]
        ) as (api, _):
            stream = await api.chat.completions.create(
                model="synthetic", messages=[], stream=True
            )
            result = [
                item
                async for item in normalize_tool_stream(
                    log_llm_response(stream, call_id="synthetic", model="synthetic")
                )
            ]
    finally:
        logger.remove(sink)
    assert result[0].choices[0].delta.tool_calls[0].index == 0
    assert '"index":7' in "".join(logs)
    assert "PRIVATE_VALUE" not in "".join(logs)
    assert "opaque-sensitive-id" not in "".join(logs)


async def normalize_events(events):
    async with replay_client(events) as (api, _):
        stream = await api.chat.completions.create(
            model="synthetic", messages=[], stream=True
        )
        return [item async for item in normalize_tool_stream(stream)]


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [None, -1, True, 1.5, "2"])
async def test_invalid_indices_are_rejected_not_coerced(index):
    # The interface receives SDK models. Some SDK versions coerce wire bools or
    # numeric strings before this seam; construct the invalid model explicitly.
    item = ChatCompletionChunk.model_validate(
        chunk({"tool_calls": [tool(0, id="call", name="record_value", arguments="{}")]})
    )
    item.choices[0].delta.tool_calls[0].index = index

    async def source():
        yield item

    with pytest.raises(UnsupportedToolStreamError, match="invalid_index"):
        _ = [item async for item in normalize_tool_stream(source())]


@pytest.mark.asyncio
async def test_multiple_tools_in_one_delta_are_not_silently_dropped():
    with pytest.raises(UnsupportedToolStreamError, match="multiple_tools"):
        await normalize_events(
            [
                chunk(
                    {
                        "tool_calls": [
                            tool(2, id="first", name="one"),
                            tool(7, id="second", name="two"),
                        ]
                    }
                ),
                chunk(finish_reason="tool_calls"),
            ]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fragments", "reason"),
    [
        ([tool(2, name="record_value", arguments="{}")], "missing_call_id"),
        (
            [tool(2, id="first", name="record_"), tool(2, id="other", name="value")],
            "conflicting_call_id",
        ),
        (
            [tool(2, id="first", name="one"), tool(7, id="first", name="two")],
            "duplicate_call_id",
        ),
    ],
)
async def test_ambiguous_call_identity_is_rejected(fragments, reason):
    with pytest.raises(UnsupportedToolStreamError, match=reason):
        await normalize_events(
            [
                *[chunk({"tool_calls": [fragment]}) for fragment in fragments],
                chunk(finish_reason="tool_calls"),
            ]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "reason"),
    [
        (
            chunk(choices=[{"index": 0, "delta": {}}, {"index": 1, "delta": {}}]),
            "multiple_choices",
        ),
        (chunk(choices=[{"index": 1, "delta": {}}]), "unsupported_choice"),
        (
            chunk(
                {
                    "content": "Acknowledgment",
                    "tool_calls": [tool(2, id="call", name="one")],
                }
            ),
            "mixed_content_and_tools",
        ),
        (
            chunk({"function_call": {"name": "one", "arguments": "{}"}}),
            "legacy_function_call",
        ),
        (
            chunk({"tool_calls": [{"id": "call", "function": {"name": "one"}}]}),
            "invalid_index",
        ),
    ],
)
async def test_unsupported_shapes_are_visible_errors(event, reason):
    with pytest.raises(UnsupportedToolStreamError, match=reason):
        await normalize_events([event, chunk(finish_reason="tool_calls")])


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [None, "stop", "length", "content_filter"])
async def test_tool_response_requires_normal_tool_completion(finish):
    events = [chunk({"tool_calls": [tool(2, id="call", name="one", arguments="{}")]})]
    if finish is not None:
        events.append(chunk(finish_reason=finish))
    with pytest.raises(UnsupportedToolStreamError, match="incomplete_tool_response"):
        await normalize_events(events)


@pytest.mark.asyncio
async def test_fragments_after_completion_are_rejected_but_repeated_finish_is_safe():
    events = [
        chunk({"tool_calls": [tool(2, id="call", name="one", arguments="{}")]}),
        chunk(finish_reason="tool_calls"),
    ]
    assert (
        len(await normalize_events(events + [chunk(finish_reason="tool_calls")])) == 3
    )
    with pytest.raises(UnsupportedToolStreamError, match="fragment_after_finish"):
        await normalize_events(
            events + [chunk({"tool_calls": [tool(2, arguments=" ")]})]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "reason"),
    [
        (None, "{}", "missing_function_name"),
        ("one", "{private broken arguments", "invalid_arguments_json"),
        ("one", "[]", "invalid_arguments_object"),
    ],
)
async def test_incomplete_or_malformed_call_cannot_be_silently_skipped(
    name, arguments, reason
):
    with pytest.raises(UnsupportedToolStreamError, match=reason):
        await normalize_events(
            [
                chunk(
                    {"tool_calls": [tool(2, id="call", name=name, arguments=arguments)]}
                ),
                chunk(finish_reason="tool_calls"),
            ]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["success", "rejection", "sdk_error", "early_close", "cancellation"]
)
async def test_stream_and_iterator_are_closed_on_every_exit(ending):
    ready = asyncio.Event()

    class Source:
        iterator_closed = False
        stream_closed = False

        def __aiter__(self):
            async def iterate():
                try:
                    yield ChatCompletionChunk.model_validate(
                        chunk(
                            {
                                "tool_calls": [
                                    tool(2, id="call", name="one", arguments="{}")
                                ]
                            }
                        )
                    )
                    ready.set()
                    if ending == "sdk_error":
                        raise RuntimeError("synthetic SDK failure")
                    if ending == "cancellation":
                        await asyncio.Event().wait()
                    if ending != "rejection":
                        yield ChatCompletionChunk.model_validate(
                            chunk(finish_reason="tool_calls")
                        )
                finally:
                    self.iterator_closed = True

            return iterate()

        async def close(self):
            self.stream_closed = True

    source = Source()
    normalized = normalize_tool_stream(source)

    async def consume():
        return [item async for item in normalized]

    if ending == "early_close":
        await anext(normalized)
        await normalized.aclose()
    elif ending == "cancellation":
        task = asyncio.create_task(consume())
        await asyncio.wait_for(ready.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif ending == "sdk_error":
        with pytest.raises(RuntimeError, match="synthetic SDK failure"):
            await consume()
    elif ending == "rejection":
        with pytest.raises(
            UnsupportedToolStreamError, match="incomplete_tool_response"
        ):
            await consume()
    else:
        await consume()
    assert source.iterator_closed
    assert source.stream_closed


@pytest.mark.asyncio
async def test_mappings_reset_between_responses_and_concurrent_conversations():
    async def response(index, identity):
        result = await normalize_events(
            [
                chunk(
                    {
                        "tool_calls": [
                            tool(index, id=identity, name="one", arguments="{}")
                        ]
                    }
                ),
                chunk(finish_reason="tool_calls"),
            ]
        )
        normalized = result[0].choices[0].delta.tool_calls[0]
        return normalized.index, normalized.id

    assert await asyncio.gather(response(7, "first"), response(2, "second")) == [
        (0, "first"),
        (0, "second"),
    ]
    assert await response(7, "third") == (0, "third")


@pytest.mark.asyncio
async def test_id_only_header_and_empty_arguments_keep_provider_identity():
    result = await normalize_events(
        [
            chunk({"tool_calls": [tool(7, id="provider-id")]}),
            chunk({"tool_calls": [tool(7, name="one")]}),
            chunk(finish_reason="tool_calls"),
        ]
    )
    assert result[1].choices[0].delta.tool_calls[0].id == "provider-id"
    assert result[1].choices[0].delta.tool_calls[0].index == 0


@pytest.mark.asyncio
async def test_rejection_contains_only_structural_reason_and_response_identity():
    with pytest.raises(UnsupportedToolStreamError) as caught:
        await normalize_events(
            [
                chunk(
                    {
                        "tool_calls": [
                            tool(
                                7,
                                id="private-call-id",
                                name="one",
                                arguments="{PRIVATE_ARGUMENT",
                            )
                        ]
                    }
                ),
                chunk(finish_reason="tool_calls"),
            ]
        )
    assert str(caught.value) == "invalid_arguments_json"
    assert caught.value.response_id == "synthetic-response"
    assert "PRIVATE_ARGUMENT" not in str(caught.value)
    assert "private-call-id" not in str(caught.value)


@pytest.mark.asyncio
async def test_sparse_sequential_calls_are_copied_without_changing_original_metadata():
    events = [
        chunk({"content": "Acknowledgment. "}),
        chunk({"tool_calls": [tool(2, id="first", name="record_", arguments="{")]}),
        chunk({"tool_calls": [tool(2, name="value", arguments='"value":1}')]}),
        chunk(
            {
                "tool_calls": [
                    tool(7, id="second", name="record_value", arguments='{"value":2}')
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
        chunk(
            choices=[],
            usage={"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
        ),
    ]
    async with replay_client(events) as (api, _):
        stream = await api.chat.completions.create(
            model="synthetic", messages=[], stream=True
        )
        original = []
        snapshots = []

        async def observe():
            async for item in stream:
                original.append(item)
                snapshots.append(item.model_dump())
                yield item

        result = [item async for item in normalize_tool_stream(observe())]
        await stream.close()

    assert [item.model_dump() for item in original] == snapshots
    tools = [
        item.choices[0].delta.tool_calls[0]
        for item in result
        if item.choices and item.choices[0].delta.tool_calls
    ]
    assert [(item.index, item.id) for item in tools] == [
        (0, "first"),
        (0, "first"),
        (1, "second"),
    ]
    assert result[0] is original[0]
    assert result[-1] is original[-1]
    assert result[-2].choices[0].finish_reason == "tool_calls"
    assert result[-1].usage.total_tokens == 13
    assert [item.function.arguments for item in tools] == [
        "{",
        '"value":1}',
        '{"value":2}',
    ]
