"""PIPECAT_TOOL_STREAM_WORKAROUND: raw installed-Pipecat removal sentinels.

Never wrap the SDK stream here. XPASS must fail the ordinary suite so dependency
upgrades prompt review/removal, not invisibly leave our workaround in place.
https://github.com/pipecat-ai/pipecat/pull/5342
https://github.com/pipecat-ai/pipecat/pull/6306
Deletion checklist: docs/phonellm-tool-stream-compatibility-plan.md
"""

import pytest
from pipecat.services.openai.llm import OpenAILLMService

from tests.fixtures.tool_stream import run_recording_turn, tool_response


class KnownSparseIndexRegression(AssertionError):
    pass


class KnownCallIdRegression(AssertionError):
    pass


async def raw_turn(index=0, *, split_name=False):
    llm = OpenAILLMService(
        api_key="test-key", base_url="http://127.0.0.1:9/v1", run_in_parallel=False
    )
    return await run_recording_turn(
        llm,
        tool_response(
            index, name="record_value", arguments={"value": 41}, split_name=split_name
        ),
    )


@pytest.mark.asyncio
async def test_raw_canonical_control_records_value_with_original_id():
    turn, dispatched, messages, requests = await raw_turn()
    assert turn.state["values"] == [41]
    assert [call.tool_call_id for call in dispatched] == ["call-synthetic"]
    assert len(requests) == 2
    assert [m["tool_call_id"] for m in messages if m.get("role") == "tool"] == [
        "call-synthetic"
    ]


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    raises=KnownSparseIndexRegression,
    reason="PIPECAT_TOOL_STREAM_WORKAROUND: upstream behavior changed: review/remove the local workaround (https://github.com/pipecat-ai/pipecat/pull/5342)",
)
async def test_raw_fragmented_index_two_records_value():
    turn, dispatched, messages, requests = await raw_turn(2)
    if (
        not dispatched
        and "values" not in turn.state
        and turn.assistant_text == ("Thank you. ",)
        and len(requests) == 1
        and not any(m.get("tool_calls") for m in messages)
    ):
        raise KnownSparseIndexRegression(
            "Pipecat silently discards fragmented index-2 call"
        )
    assert turn.state["values"] == [41]
    assert [call.tool_call_id for call in dispatched] == ["call-synthetic"]
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    raises=KnownCallIdRegression,
    reason="PIPECAT_TOOL_STREAM_WORKAROUND: upstream behavior changed: review/remove the local workaround (https://github.com/pipecat-ai/pipecat/pull/6306)",
)
async def test_raw_fragmented_name_keeps_original_id_in_dispatch_and_context():
    turn, dispatched, messages, requests = await raw_turn(split_name=True)
    assert turn.state["values"] == [41]
    assert [call.function_name for call in dispatched] == ["record_value"]
    assert len(requests) == 2
    assistant_ids = [
        call["id"] for message in messages for call in message.get("tool_calls", [])
    ]
    result_ids = [
        message["tool_call_id"] for message in messages if message.get("role") == "tool"
    ]
    if [call.tool_call_id for call in dispatched] == [
        None
    ] and assistant_ids == result_ids == [None]:
        raise KnownCallIdRegression(
            "Pipecat overwrites the initial ID on name continuation"
        )
    assert (
        [call.tool_call_id for call in dispatched]
        == assistant_ids
        == result_ids
        == ["call-synthetic"]
    )
