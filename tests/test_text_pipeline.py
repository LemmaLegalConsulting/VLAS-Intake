import asyncio
import json
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.flows.types import FlowsDirectFunctionWrapper, FlowsFunctionSchema
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

from intake_bot.bot import AllLLMService, PhoneLLMService
from intake_bot.nodes.nodes import (
    NodeDependencies,
    node_income_source,
    node_income_who_receives,
    node_record_address,
    node_record_domestic_violence,
    node_record_household_composition,
    node_record_language,
    node_record_name,
    node_record_names,
    node_record_phone_number,
    node_record_phone_type,
    node_record_service_area,
    node_start,
    record_household_composition,
)
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
    TextSession,
)
from tests.fixtures.text_scenarios import (
    SERVICE_AREA_EXPECTED_STATE,
    SERVICE_AREA_TURN,
)
from tests.fixtures.tool_stream import (
    chunk,
    replay_client,
    run_recording_turn,
    tool,
    tool_response,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aliases",
    [[], [{"first": "Avery", "last": "Sample", "type": "Maiden Name"}]],
)
async def test_alternate_name_tool_advertises_fields_and_advances_to_address(aliases):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    opening = [
        chunk({"content": "Have you used another name?"}),
        chunk(finish_reason="stop"),
    ]
    recorded = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        0,
                        id="alias",
                        name="record_names",
                        arguments=json.dumps({"names": aliases}),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    address = [
        chunk({"content": "What is your mailing address?"}),
        chunk(finish_reason="stop"),
    ]
    async with replay_client(opening, recorded, address) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_names()) as session:
            await session.start()
            turn = await session.send_user_turn(
                "Avery Sample, my maiden name." if aliases else "No."
            )

    schema = next(
        t["function"]["parameters"]
        for t in requests[1]["tools"]
        if t["function"]["name"] == "record_names"
    )
    assert schema["required"] == ["names"]
    names = schema["properties"]["names"]
    assert names["type"] == "array" and names.get("minItems", 0) == 0
    item = names["items"]
    assert item["type"] == "object" and item["additionalProperties"] is False
    assert set(item["required"]) == {"first", "last", "type"}
    assert set(item["properties"]) == {"first", "middle", "last", "suffix", "type"}
    assert set(item["properties"]["type"]["enum"]) == {
        "Former Name",
        "Maiden Name",
        "Nickname",
        "Legal Name",
        "Other",
    }
    assert turn.error is None
    assert turn.current_node == "record_address"
    assert [
        {key: name[key] for key in ("first", "last", "type")}
        for name in turn.state["names"]["names"]
    ] == aliases


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1, 2, 7])
@pytest.mark.parametrize("split_name", [False, True])
async def test_phone_llm_streamed_name_is_saved_once_and_advances(index, split_name):
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    async with replay_client(tool_response(index, split_name=split_name)) as (
        api,
        requests,
    ):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            await session.start()
            turn = await session.send_user_turn("Yes, that is correct.")

    assert len(requests) == 1  # The real SDK/inherited assembler handled this turn.
    assert [call.tool_call_id for call in dispatched] == ["call-synthetic"]
    assert turn.current_node == "record_service_area"
    assert len(turn.state["names"]["names"]) == 1
    assert turn.state["names"]["names"][0]["first"] == "Avery"
    assert "Thank you." in "".join(turn.assistant_text)
    assert any("city or county" in text.lower() for text in turn.assistant_text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "interleaving",
        "multiple_tools",
        "conflicting_id",
        "missing_index",
        "truncated",
        "invalid_json",
        "markup",
        "empty_tool_finish",
        "empty_tool_finish_markup",
    ],
)
async def test_phone_llm_rejects_unsupported_stream_without_saving_any_name(failure):
    events = tool_response(2)
    if failure == "interleaving":
        events = events[:-1] + [
            chunk(
                {
                    "tool_calls": [
                        tool(
                            7,
                            id="second",
                            name="record_name",
                            arguments='{"first":"Other","middle":"","last":"Example"}',
                        )
                    ]
                }
            ),
            chunk({"tool_calls": [tool(2, arguments=" ")]}),
            chunk(finish_reason="tool_calls"),
        ]
    elif failure == "multiple_tools":
        events[2] = chunk(
            {
                "tool_calls": [
                    tool(2, arguments="{}"),
                    tool(7, id="second", name="record_name"),
                ]
            }
        )
    elif failure == "conflicting_id":
        events[2] = chunk({"tool_calls": [tool(2, id="different", arguments="{}")]})
    elif failure == "missing_index":
        events[2] = chunk({"tool_calls": [tool(None, arguments="{}")]})
    elif failure in {"empty_tool_finish", "empty_tool_finish_markup"}:
        events = [events[0], events[-1]]
        if failure == "empty_tool_finish_markup":
            events.insert(
                1,
                chunk(
                    {
                        "content": '<|tool_call>call:record_name{"first":"Markup","middle":"","last":"Example"}<tool_call|>'
                    }
                ),
            )
    elif failure == "truncated":
        events = events[:-1]
    elif failure == "invalid_json":
        events[2] = chunk(
            {"tool_calls": [tool(2, arguments="{broken private arguments")]}
        )
    elif failure == "markup":
        events.insert(
            1,
            chunk(
                {
                    "content": '<|tool_call>call:record_name{"first":"Markup","middle":"","last":"Example"}<tool_call|>'
                }
            ),
        )
        events = events[:-1]  # A rejected response must not recover its valid markup.
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    async with replay_client(events) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            initial = await session.start()
            turn = await session.send_user_turn("Yes, correct.")

    assert len(requests) == 1
    assert dispatched == []
    assert turn.current_node == "record_name"
    assert turn.state == initial.state
    assert turn.assistant_text == ("Thank you. " + initial.assistant_text[0],)


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [(2, 7), (7, 2)])
async def test_phone_llm_sequential_calls_keep_ids_and_execute_exactly_once(indices):
    events = [chunk({"content": "Acknowledgment. "})]
    for index, identity, value in zip(indices, ["first", "second"], [11, 22]):
        events.append(chunk({"tool_calls": [tool(index, id=identity, name="record_")]}))
        events.append(chunk({"tool_calls": [tool(index, name="value")]}))
        for character in json.dumps({"value": value}):
            events.append(chunk({"tool_calls": [tool(index, arguments=character)]}))
    events.append(chunk(finish_reason="tool_calls"))
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    turn, dispatched, messages, requests = await run_recording_turn(
        llm, events, followups=2
    )

    assert turn.state["values"] == [11, 22]
    assert [call.tool_call_id for call in dispatched] == ["first", "second"]
    assistant_ids = [
        call["id"] for message in messages for call in message.get("tool_calls", [])
    ]
    result_ids = [
        message["tool_call_id"] for message in messages if message.get("role") == "tool"
    ]
    assert assistant_ids == result_ids == ["first", "second"]
    # The inherited sequential handler policy requests a continuation per call.
    assert len(requests) == 3
    assert "Values recorded." in "".join(turn.assistant_text)


@pytest.mark.asyncio
async def test_phone_llm_cancellation_closes_http_stream_without_dispatching_partial_call():
    ready = asyncio.Event()

    class HoldingToolStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for event in tool_response(2)[:-1]:
                yield ("data: " + json.dumps(event) + "\n\n").encode()
            ready.set()
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    source = HoldingToolStream()
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    async with replay_client(source) as (api, _):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            initial = await session.start()
            pending = asyncio.create_task(session.send_user_turn("Yes, correct."))
            try:
                await asyncio.wait_for(ready.wait(), timeout=2)
                await session.close()
                assert source.closed  # Before the SDK/client context managers close.
                assert dispatched == []
                assert session.flow_manager.state == initial.state
                assert session.flow_manager.current_node == "record_name"
            finally:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid_name", "unknown_tool"])
async def test_phone_llm_schema_or_unknown_tool_error_never_claims_saved_name(failure):
    events = tool_response(
        2,
        name="unadvertised" if failure == "unknown_tool" else "record_name",
        arguments={"first": "", "middle": "", "last": "Example"},
    )
    followup = [
        chunk({"content": "Please give your first and last name."}),
        chunk(finish_reason="stop"),
    ]
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(events, followup) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_name(), flush_timeout_secs=1
        ) as session:
            initial = await session.start()
            turn = await session.send_user_turn("Yes, correct.")
    assert turn.current_node == "record_name"
    assert turn.state == initial.state
    assert len(requests) == 2
    results = [
        message for message in requests[1]["messages"] if message.get("role") == "tool"
    ]
    assert len(results) == 1
    assert '"status": "success"' not in results[0]["content"]
    assert "Please give your first and last name." in "".join(turn.assistant_text)


@pytest.mark.asyncio
async def test_all_llm_batch_tool_calls_produce_one_continuation_after_both_results():
    events = [
        chunk(
            {
                "tool_calls": [
                    tool(0, id="first", name="record_value", arguments='{"value":11}')
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    tool(1, id="second", name="record_value", arguments='{"value":22}')
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    turn, _, _, requests = await run_recording_turn(llm, events, followups=2)
    assert turn.state["values"] == [11, 22]
    assert turn.assistant_text == ("Values recorded.",)
    assert len(requests) == 2
    tool_results = [m for m in requests[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_results) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("edge_value", [11, 22])
async def test_all_llm_batch_transitions_once_after_every_sibling_result(edge_value):
    next_node = {
        "name": "after_batch",
        "task_messages": [{"role": "user", "content": "Ask the next question."}],
        "functions": [],
    }

    async def record_value(args, flow_manager):
        flow_manager.state.setdefault("values", []).append(args["value"])
        return {"status": "success"}, next_node if args["value"] == edge_value else None

    initial = {
        "name": "batch_values",
        "respond_immediately": False,
        "task_messages": [{"role": "user", "content": "Record the values."}],
        "functions": [
            FlowsFunctionSchema(
                name="record_value",
                description="Record a value.",
                properties={"value": {"type": "integer"}},
                required=["value"],
                handler=record_value,
            )
        ],
    }
    events = [
        chunk(
            {
                "tool_calls": [
                    tool(0, id="first", name="record_value", arguments='{"value":11}')
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    tool(1, id="second", name="record_value", arguments='{"value":22}')
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        events, [chunk({"content": "What is next?"}), chunk(finish_reason="stop")]
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=initial, flush_timeout_secs=1
        ) as session:
            await session.start()
            turn = await session.send_user_turn("Record 11 and 22.")
    assert turn.state["values"] == [11, 22]
    assert turn.current_node == "after_batch"
    assert turn.assistant_text == ("What is next?",)
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_text_session_retains_uncommitted_stream_after_model_timeout_without_speaking_it():
    class PartialStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                "data: " + json.dumps(chunk({"content": "Please tell me"})) + "\n\n"
            ).encode()
            await asyncio.Event().wait()

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(PartialStream()) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_name(), flush_timeout_secs=0.1
        ) as session:
            with pytest.raises(TimeoutError):
                await session.start()
            assert session.assistant_transcript == ()
            assert session.uncommitted_assistant_text == "Please tell me"


@pytest.mark.asyncio
async def test_tool_continuation_without_transition_does_not_wait_for_transition_timeout():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    started = asyncio.get_running_loop().time()
    turn, _, _, _ = await run_recording_turn(
        llm, tool_response(name="record_value", arguments={"value": 42})[1:]
    )
    assert turn.assistant_text == ("Values recorded.",)
    assert asyncio.get_running_loop().time() - started < 0.7


@pytest.mark.asyncio
async def test_tool_only_turn_waits_for_slow_model_continuation():
    class SlowTextStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.15)
            for event in [
                chunk({"content": "Values recorded."}),
                chunk(finish_reason="stop"),
            ]:
                yield ("data: " + json.dumps(event) + "\n\n").encode()
            yield b"data: [DONE]\n\n"

    async def record_value(args, flow_manager):
        flow_manager.state["value"] = args["value"]
        return {"status": "success"}

    node = {
        "name": "record_values",
        "respond_immediately": False,
        "task_messages": [{"role": "system", "content": "Record the value."}],
        "functions": [
            FlowsFunctionSchema(
                name="record_value",
                description="Record a value.",
                properties={"value": {"type": "integer"}},
                required=["value"],
                handler=record_value,
            )
        ],
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    events = tool_response(name="record_value", arguments={"value": 42})[1:]
    async with replay_client(events, SlowTextStream()) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node, flush_timeout_secs=1
        ) as session:
            await session.start()
            turn = await session.send_user_turn("42")
    assert turn.assistant_text == ("Values recorded.",)
    assert turn.state["value"] == 42


class FakeValidator:
    async def check_service_area(self, *, location: str) -> dict[str, Any]:
        assert location == SERVICE_AREA_TURN
        return {
            "outcome": "exact_match",
            "location": "Amelia County",
            "is_eligible": True,
            "fips_code": 51007,
        }


class DelayedValidator(FakeValidator):
    async def check_service_area(self, *, location: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return await super().check_service_area(location=location)


class ConversationalServiceAreaValidator:
    def __init__(self):
        self.calls: list[str] = []

    async def check_service_area(self, *, location: str) -> dict[str, Any]:
        self.calls.append(location)
        normalized = location.strip().casefold()
        if normalized == "amelia":
            return {
                "outcome": "suggested",
                "canonical_name": "Amelia County",
                "fips": None,
                "is_eligible": None,
                "candidates": ["Amelia County"],
                "match_type": "bare_name",
            }
        if normalized == "amelia county":
            return {
                "outcome": "exact_match",
                "canonical_name": "Amelia County",
                "fips": 51007,
                "is_eligible": True,
                "candidates": [],
                "match_type": "canonical",
            }
        return {
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }


class NonWaitingScriptedLLMService(ScriptedLLMService):
    async def run_function_calls(self, function_calls):
        from pipecat.services.llm_service import LLMService

        await LLMService.run_function_calls(self, function_calls)


@dataclass
class FakeSMS:
    is_configured: bool = False

    async def send(self, phone_number: str, message: str) -> dict[str, Any]:
        raise AssertionError("SMS should not be used in this test")


@pytest.mark.asyncio
async def test_scripted_llm_rejects_out_of_pipeline_inference_with_response_schema():
    llm = ScriptedLLMService([])

    with pytest.raises(NotImplementedError, match="only supports pipeline inference"):
        await llm.run_inference(LLMContext(), response_schema={"type": "object"})


@pytest.mark.asyncio
async def test_text_session_runs_flow_function_and_returns_next_prompt():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What city or county did this happen in?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_service_area",
                    arguments={"location": SERVICE_AREA_TURN},
                )
            ),
            ScriptedLLMResponse(text="What legal issue do you need help with?"),
        ]
    )
    dependencies = NodeDependencies(
        validator=FakeValidator(),
        sms_service=FakeSMS(),
    )

    async with TextSession(
        llm=llm,
        node_dependencies=dependencies,
        initial_node=node_record_service_area(),
        call_id="text-test-1",
    ) as session:
        initial = await session.start()
        turn = await session.send_user_turn(SERVICE_AREA_TURN)
    assert initial.assistant_text == ("What city or county did this happen in?",)
    assert turn.state["service_area"] == SERVICE_AREA_EXPECTED_STATE
    assert turn.current_node is not None
    assert turn.assistant_text
    assert "record_service_area" in llm.calls[0].tool_names


@pytest.mark.asyncio
async def test_text_session_rebinds_same_tool_name_after_node_transition():
    async def second_handler(args, flow_manager):
        flow_manager.state["handled_by"].append("second")
        return {"status": "success"}

    second_node = {
        "name": "second",
        "task_messages": [{"role": "system", "content": "Record the next value."}],
        "functions": [
            FlowsFunctionSchema(
                name="record_value",
                description="Record a value.",
                properties={},
                required=[],
                handler=second_handler,
            )
        ],
    }

    async def first_handler(args, flow_manager):
        flow_manager.state["handled_by"] = ["first"]
        return {"status": "success"}, second_node

    first_node = {
        "name": "first",
        "respond_immediately": False,
        "task_messages": [{"role": "system", "content": "Record a value."}],
        "functions": [
            FlowsFunctionSchema(
                name="record_value",
                description="Record a value.",
                properties={},
                required=[],
                handler=first_handler,
            )
        ],
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(name="record_value", arguments={})
            ),
            ScriptedLLMResponse(text="What is the next value?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(name="record_value", arguments={})
            ),
            ScriptedLLMResponse(text="Both values recorded."),
        ]
    )

    async with TextSession(llm=llm, initial_node=first_node) as session:
        await session.start()
        first_turn = await session.send_user_turn("First value")
        second_turn = await session.send_user_turn("Second value")

    assert first_turn.current_node == "second"
    assert second_turn.state["handled_by"] == ["first", "second"]
    assert second_turn.assistant_text == ("Both values recorded.",)


@pytest.mark.asyncio
async def test_text_session_waits_for_delayed_function_transition():
    llm = NonWaitingScriptedLLMService(
        [
            ScriptedLLMResponse(text="What city or county did this happen in?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_service_area",
                    arguments={"location": SERVICE_AREA_TURN},
                )
            ),
            ScriptedLLMResponse(text="What legal issue do you need help with?"),
        ]
    )
    dependencies = NodeDependencies(
        validator=DelayedValidator(),
        sms_service=FakeSMS(),
    )

    async with TextSession(
        llm=llm,
        node_dependencies=dependencies,
        initial_node=node_record_service_area(),
        call_id="text-test-delayed",
    ) as session:
        await session.start()
        turn = await session.send_user_turn(SERVICE_AREA_TURN)

    assert turn.assistant_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "args", "reply", "finished", "expected"),
    [
        (
            "record_address",
            {
                "street": "245 Oak Ridge Road",
                "city": "Amelia",
                "state": "Virginia",
                "zip": "23002",
                "county": "Amelia County",
            },
            "Yes, that is correct.",
            True,
            {
                "street": "245 Oak Ridge Road",
                "city": "Amelia",
                "state": "VA",
                "zip": "23002",
                "county": "Amelia",
            },
        ),
        ("record_address", {"city": "Amelia", "county": "Amelia"}, "Yes.", False, None),
        ("record_address", {}, "Yes.", False, None),
        ("skip_mailing_address", {}, "Yes.", False, None),
        (
            "skip_mailing_address",
            {"reason": "declined"},
            "I decline to give it.",
            True,
            None,
        ),
        (
            "skip_mailing_address",
            {"reason": "no_address"},
            "I do not have one.",
            True,
            None,
        ),
    ],
)
async def test_mailing_address_schema_and_completion(
    name, args, reply, finished, expected
):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    opening = [
        chunk({"content": "What is your mailing address?"}),
        chunk(finish_reason="stop"),
    ]
    confirmation = [
        chunk(
            {
                "content": "245 Oak Ridge Road, Amelia, Virginia 23002, Amelia County. Is that correct?"
            }
        ),
        chunk(finish_reason="stop"),
    ]
    submission = [
        chunk(
            {"tool_calls": [tool(id="address", name=name, arguments=json.dumps(args))]}
        ),
        chunk(finish_reason="tool_calls"),
    ]
    repair = [
        chunk({"content": "Could you clarify your address?"}),
        chunk(finish_reason="stop"),
    ]
    confirms = name == "record_address" and bool(args)
    responses = [
        opening,
        *([confirmation] if confirms else []),
        submission,
        *([] if finished else [repair]),
    ]
    async with replay_client(*responses) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_address()) as session:
            await session.start()
            if confirms:
                readback = await session.send_user_turn(
                    "245 Oak Ridge Road, Amelia, Virginia 23002, Amelia County."
                )
                assert "address" not in readback.state
            turn = await session.send_user_turn(reply)
            assert session.finished == finished

    tools = {
        t["function"]["name"]: t["function"]["parameters"] for t in requests[1]["tools"]
    }
    assert set(tools["record_address"]["required"]) == {
        "street",
        "city",
        "state",
        "zip",
        "county",
    }
    assert "street_2" in tools["record_address"]["properties"]
    assert tools["skip_mailing_address"]["required"] == ["reason"]
    assert set(tools["skip_mailing_address"]["properties"]["reason"]["enum"]) == {
        "declined",
        "no_address",
    }
    assert turn.error is None
    if finished:
        assert turn.state["address"].get("address") == expected
    else:
        assert "address" not in turn.state
        assert turn.current_node == "record_address"


@pytest.mark.asyncio
async def test_text_session_returns_when_terminal_node_ends_pipeline():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your mailing address?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_address",
                    arguments={
                        "street": "245 Oak Ridge Road",
                        "city": "Amelia",
                        "state": "Virginia",
                        "zip": "23002",
                        "county": "Amelia",
                    },
                )
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_address(),
        call_id="text-terminal",
    ) as session:
        initial = await session.start()
        turn = await session.send_user_turn(
            "245 Oak Ridge Road, Amelia, Virginia 23002"
        )

    assert initial.assistant_text == ("What is your mailing address?",)
    assert turn.state["address"]["address"]["street"] == "245 Oak Ridge Road"
    assert session.finished


@pytest.mark.asyncio
async def test_text_session_captures_scripted_llm_text():
    llm = ScriptedLLMService([ScriptedLLMResponse(text="Please provide more detail.")])

    async with TextSession(
        llm=llm,
        initial_node=node_record_language(),
        call_id="text-test-2",
    ) as session:
        await session.start()
        turn = await session.send_user_turn("I need help")

    assert turn.assistant_text[-1] == "Please provide more detail."
    assert llm.calls[0].messages


@pytest.mark.asyncio
async def test_phone_llm_uses_registered_tools_when_context_tools_are_missing():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_language"})
    llm.run_function_calls = AsyncMock()

    context = LLMContext(messages=[{"role": "user", "content": "English."}])

    await llm._process_context(context)

    function_calls = llm.run_function_calls.await_args.args[0]
    assert function_calls[0].function_name == "record_language"
    assert function_calls[0].arguments == {"language": "English"}


@pytest.mark.asyncio
async def test_phone_llm_does_not_reuse_previous_turn_on_node_opening(monkeypatch):
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_opening_pending = True
    llm.run_function_calls = AsyncMock()
    seen_contexts: list[LLMContext] = []

    async def capture_context(self, context):
        seen_contexts.append(context)

    monkeypatch.setattr(OpenAILLMService, "_process_context", capture_context)
    context = LLMContext(
        messages=[
            {"role": "developer", "content": "state"},
            {"role": "user", "content": "new instructions"},
            {"role": "assistant", "content": "previous question"},
            {"role": "user", "content": "previous answer"},
        ]
    )

    await llm._process_context(context)

    llm.run_function_calls.assert_not_awaited()
    assert [message["content"] for message in seen_contexts[0].get_messages()] == [
        "state",
        "new instructions",
    ]
    assert getattr(seen_contexts[0].tools, "standard_tools", ()) == ()


@pytest.mark.asyncio
async def test_phone_llm_extracts_household_counts_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_household_composition"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "user",
                    "content": "It is me and my two children, James and Thomas.",
                }
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_household_composition"
    assert function_call.arguments == {
        "number_of_other_adults": 0,
        "number_of_children": 2,
        "known_members": [
            {"name": "James", "relationship": "child"},
            {"name": "Thomas", "relationship": "child"},
        ],
    }


def test_household_composition_tool_schema_describes_known_members():
    schema = FlowsDirectFunctionWrapper(record_household_composition).properties
    known_members = schema["known_members"]["anyOf"][0]

    assert known_members["type"] == "array"
    assert known_members["items"]["properties"] == {
        "name": {"type": "string"},
        "relationship": {"type": "string"},
    }


@pytest.mark.asyncio
async def test_phone_llm_records_confirmed_household_composition_without_remote_inference(
    monkeypatch,
):
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_household_composition"})
    llm.run_function_calls = AsyncMock()
    monkeypatch.setattr(OpenAILLMService, "_process_context", AsyncMock())

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "user",
                    "content": "I live with my 7-year-old daughter Brianna. No other adults.",
                },
                {
                    "role": "assistant",
                    "content": "I have 0 other adults and 1 child in your household. Is that correct?",
                },
                {"role": "user", "content": "Yes, that's correct."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_household_composition"
    assert function_call.arguments == {
        "number_of_other_adults": 0,
        "number_of_children": 1,
        "known_members": [{"name": "Brianna", "relationship": "daughter"}],
    }


@pytest.mark.asyncio
async def test_phone_llm_records_confirmed_household_members_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_household_members"})
    llm.run_function_calls = AsyncMock()
    state = {"household_composition": {"number_of_adults": 1, "number_of_children": 2}}

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {
                    "role": "assistant",
                    "content": (
                        "The household members are Celeste Caroline Campbell (self), "
                        "James Campbell (son), and Thomas Campbell (son). Is that correct?"
                    ),
                },
                {"role": "user", "content": "Yes"},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_household_members"
    assert function_call.arguments == {
        "members": [
            {
                "name": "Celeste Caroline Campbell",
                "relationship": "self",
                "is_caller": True,
            },
            {"name": "James Campbell", "relationship": "son", "is_caller": False},
            {
                "name": "Thomas Campbell",
                "relationship": "son",
                "is_caller": False,
            },
        ]
    }


@pytest.mark.asyncio
async def test_phone_llm_records_confirmed_address_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_address"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "assistant",
                    "content": (
                        "I have your street as 245 Oak Ridge Road, city as Amelia, "
                        "state as Virginia, ZIP code as 23002, and county as Amelia County. "
                        "Is that all correct?"
                    ),
                },
                {"role": "user", "content": "Yes"},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_address"
    assert function_call.arguments == {
        "street": "245 Oak Ridge Road",
        "city": "Amelia",
        "state": "Virginia",
        "zip": "23002",
        "county": "Amelia County",
    }


@pytest.mark.asyncio
async def test_phone_llm_records_confirmed_zero_income_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [
                {"name": "Celeste Caroline Campbell", "is_caller": True},
                {"name": "James Campbell", "is_caller": False},
            ]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {
                    "role": "assistant",
                    "content": "I will record no income for you and James. Is that correct?",
                },
                {"role": "user", "content": "Yes"},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income"
    assert function_call.arguments == {
        "income": {
            "Celeste Caroline Campbell": {
                "No Household Income": {"amount": 0, "period": "Monthly"}
            },
            "James Campbell": {
                "No Household Income": {"amount": 0, "period": "Monthly"}
            },
        }
    }


@pytest.mark.asyncio
async def test_phone_llm_records_empty_asset_category_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_assets_cash_accounts"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(messages=[{"role": "user", "content": "No, I do not."}])
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_assets_cash_accounts"
    assert function_call.arguments == {"assets": []}


@pytest.mark.asyncio
async def test_phone_llm_extracts_cash_asset_amount_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_assets_cash_accounts"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "user",
                    "content": "I have $2,100 in a savings account.",
                }
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_assets_cash_accounts"
    assert function_call.arguments == {"assets": [{"Savings account": 2100}]}


@pytest.mark.asyncio
async def test_phone_llm_retries_case_type_with_original_description():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_case_type"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "assistant",
                    "content": "Could you please describe your legal situation in more detail?",
                },
                {
                    "role": "user",
                    "content": "I need help with reducing my child support payments because I lost my full-time job.",
                },
                {
                    "role": "assistant",
                    "content": "Could you please describe your legal situation in more detail?",
                },
                {"role": "user", "content": "Family."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_case_type"
    assert function_call.arguments == {
        "case_description": (
            "I need help with reducing my child support payments because I lost "
            "my full-time job. Family."
        )
    }


@pytest.mark.asyncio
async def test_phone_llm_completes_adverse_party_unknown_details_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_adverse_parties"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "assistant",
                    "content": (
                        "I need to confirm whether you know a phone number, date of birth, "
                        "or suffix for Tommy Vance. Do you have any of those?"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "No, I do not know a phone number for Tommy Vance, and I do not "
                        "know his date of birth or suffix."
                    ),
                },
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_adverse_parties"
    assert function_call.arguments == {
        "adverse_parties": [{"first": "Tommy", "last": "Vance"}],
        "optional_details_confirmed": True,
    }


@pytest.mark.asyncio
async def test_phone_llm_extracts_positive_income_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [
                {"name": "Victoria Lynn Rodriguez", "is_caller": True},
                {"name": "Michael", "is_caller": False},
                {"name": "Sophie", "is_caller": False},
            ]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {
                    "role": "assistant",
                    "content": "What income or benefits do you receive?",
                },
                {
                    "role": "user",
                    "content": (
                        "Victoria receives $1,200 per month from employment, Victoria "
                        "receives $350 per month in child support, and Michael receives "
                        "$400 per month from employment."
                    ),
                },
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income"
    assert function_call.arguments == {
        "income": {
            "Victoria Lynn Rodriguez": {
                "Employment": {"amount": 1200, "period": "Monthly"},
                "Child Support": {"amount": 350, "period": "Monthly"},
            },
            "Michael": {"Employment": {"amount": 400, "period": "Monthly"}},
            "Sophie": {"No Household Income": {"amount": 0, "period": "Monthly"}},
        }
    }


@pytest.mark.asyncio
async def test_phone_llm_opens_existing_phone_confirmation():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_phone_number("+18665345243"),
        caller_phone_number="+18665345243",
        call_id="text-phone-number-opening",
    ) as session:
        initial = await session.start()

    assert initial.assistant_text == (
        "Please say yes or no. I have your phone number as eight six six, five three four, five two four three. Is that correct?",
    )


@pytest.mark.asyncio
async def test_phone_llm_opens_phone_type_question_with_choices():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_phone_type("+18665345243"),
        caller_phone_number="+18665345243",
        call_id="text-phone-type-opening",
    ) as session:
        initial = await session.start()
        unclear = await session.send_user_turn("I am not sure")

    assert initial.assistant_text == (
        "What type of phone number is this: mobile, home, work, or other?",
    )
    assert unclear.assistant_text == (
        "Please choose one: mobile, home, work, or other.",
    )


@pytest.mark.asyncio
async def test_phone_llm_handles_phone_type_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_phone_type("+18665345243"),
        caller_phone_number="+18665345243",
        call_id="text-phone-type",
    ) as session:
        await session.start()
        turn = await session.send_user_turn("It's a mobile.")

    assert turn.current_node == "record_name"


@pytest.mark.asyncio
async def test_phone_llm_service_area_suggests_bare_name_and_accepts_confirmation():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    validator = ConversationalServiceAreaValidator()
    dependencies = NodeDependencies(validator=validator, sms_service=FakeSMS())

    async with TextSession(
        llm=llm,
        node_dependencies=dependencies,
        initial_node=node_record_service_area(),
        call_id="text-service-area-suggestion",
    ) as session:
        await session.start()
        suggestion = await session.send_user_turn("Amelia")
        confirmed = await session.send_user_turn("Yes")

    assert "Amelia County" in " ".join(suggestion.assistant_text)
    assert suggestion.current_node == "record_service_area"
    assert confirmed.current_node == "record_case_type"
    assert confirmed.state["service_area"]["location"] == "Amelia County"
    assert validator.calls == ["Amelia", "Amelia County"]


@pytest.mark.asyncio
async def test_phone_llm_service_area_stops_retrying_unresolved_locations():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    validator = ConversationalServiceAreaValidator()
    dependencies = NodeDependencies(validator=validator, sms_service=FakeSMS())

    async with TextSession(
        llm=llm,
        node_dependencies=dependencies,
        initial_node=node_record_service_area(),
        call_id="text-service-area-unresolved",
    ) as session:
        await session.start()
        first = await session.send_user_turn("Somewhere else")
        second = await session.send_user_turn("Still somewhere else")
        referral = await session.send_user_turn("by phone")

    assert first.current_node == "record_service_area"
    assert second.current_node == "service_area_unresolved"
    assert "referral information" in " ".join(second.assistant_text).lower()
    assert referral.current_node is not None
    assert session.finished
    assert validator.calls == ["Somewhere else", "Still somewhere else"]


@pytest.mark.asyncio
async def test_phone_llm_handles_boolean_choice_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-phone-boolean",
    ) as session:
        await session.start()
        turn = await session.send_user_turn("No.")

    assert turn.current_node == "record_household_composition"


@pytest.mark.asyncio
async def test_next_node_prompt_comes_from_llm_without_flow_tts():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Are you experiencing or have you experienced domestic violence?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_domestic_violence",
                    arguments={"is_experiencing": False},
                )
            ),
            ScriptedLLMResponse(
                text="Besides you, how many other adults live in your household, and how many children under 18?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-llm-prompt",
    ) as session:
        initial = await session.start()
        turn = await session.send_user_turn("No.")

    assert initial.assistant_text == (
        "Are you experiencing or have you experienced domestic violence?",
    )
    assert turn.current_node == "record_household_composition"
    assert turn.assistant_text == (
        "Besides you, how many other adults live in your household, and how many children under 18?",
    )


@pytest.mark.asyncio
async def test_phone_llm_handles_language_selection_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_start(),
        call_id="text-phone-language",
    ) as session:
        await session.start()
        unclear = await session.send_user_turn("Yeah.")
        selected = await session.send_user_turn("English")

    assert unclear.assistant_text == (
        "Would you like to continue in English or Spanish?",
    )
    assert selected.state["language"] == {"language": "English"}
    assert selected.current_node == "record_phone_number"


@pytest.mark.asyncio
async def test_phone_llm_waits_for_node_context_before_processing_turn():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    context_ready = asyncio.Event()

    async with TextSession(
        llm=llm,
        initial_node=node_start(),
        call_id="text-phone-context-barrier",
    ) as session:
        await session.start()
        llm._flow_context_ready_event = context_ready
        turn_task = asyncio.create_task(session.send_user_turn("Yeah."))
        await asyncio.sleep(0)
        assert not turn_task.done()
        context_ready.set()
        turn = await turn_task

    assert turn.assistant_text == ("Would you like to continue in English or Spanish?",)


@pytest.mark.asyncio
async def test_text_session_handles_language_prompt_and_tts_switch_frames():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_language",
                    arguments={"language": "English"},
                )
            ),
            ScriptedLLMResponse(text="Please provide your phone number."),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_language(),
        call_id="text-test-3",
    ) as session:
        initial = await session.start()
        turn = await session.send_user_turn("English")

    assert len(initial.assistant_text) == 2
    assert turn.state["language"] == {"language": "English"}
    assert turn.assistant_text


@pytest.mark.asyncio
async def test_phone_llm_extracts_guided_income_receivers_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income_who_receives"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [
                {"name": "Victoria Lynn Rodriguez", "is_caller": True},
                {"name": "Michael", "is_caller": False},
                {"name": "Sophie", "is_caller": False},
            ]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {
                    "role": "user",
                    "content": "Victoria and Michael receive income",
                },
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_who_receives"
    assert function_call.arguments == {
        "receivers": ["Victoria Lynn Rodriguez", "Michael"]
    }


@pytest.mark.asyncio
async def test_phone_llm_recognizes_no_one_receives_income():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income_who_receives"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [{"name": "Victoria Rodriguez", "is_caller": True}]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {"role": "user", "content": "No one in my household has income."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_who_receives"
    assert function_call.arguments == {"receivers": [], "no_one_receives": True}


@pytest.mark.asyncio
async def test_phone_llm_extracts_guided_income_packet_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [{"name": "Victoria Rodriguez", "is_caller": True}]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {"role": "user", "content": "I get $1,200 a month from my job."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_source"
    assert function_call.arguments == {
        "category": "Employment",
        "amount": 1200,
        "period": "Monthly",
    }


@pytest.mark.asyncio
async def test_phone_llm_asks_social_security_clarification_before_recording():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    llm.run_function_calls = AsyncMock()
    llm._push_llm_text = AsyncMock()
    state = {
        "household_members": {
            "members": [{"name": "Victoria Rodriguez", "is_caller": True}]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {"role": "user", "content": "I get Social Security, $800 a month."},
            ]
        )
    )

    llm.run_function_calls.assert_not_awaited()
    llm._push_llm_text.assert_awaited_once_with(
        "Is that Social Security retirement, disability, or SSI?"
    )


@pytest.mark.asyncio
async def test_phone_llm_combines_social_security_clarification_answer():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    llm.run_function_calls = AsyncMock()
    state = {
        "household_members": {
            "members": [{"name": "Victoria Rodriguez", "is_caller": True}]
        }
    }

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "developer", "content": json.dumps(state)},
                {"role": "user", "content": "I get Social Security, $800 a month."},
                {
                    "role": "assistant",
                    "content": "Is that Social Security retirement, disability, or SSI?",
                },
                {"role": "user", "content": "Retirement."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_source"
    assert function_call.arguments == {
        "category": "Social Security Retirement",
        "amount": 800,
        "period": "Monthly",
    }


@pytest.mark.asyncio
async def test_phone_llm_handles_guided_boolean_tools_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    for tool_name, argument_name in (
        ("record_income_more", "has_more"),
        ("confirm_income_no_other", "confirmed"),
        ("confirm_income_summary", "confirmed"),
        ("record_assets_presence", "has_countable_assets"),
    ):
        llm._phone_llm_active_tool_names = frozenset({tool_name})
        llm.run_function_calls = AsyncMock()

        await llm._process_context(
            LLMContext(messages=[{"role": "user", "content": "No."}])
        )

        function_call = llm.run_function_calls.await_args.args[0][0]
        assert function_call.function_name == tool_name
        assert function_call.arguments == {argument_name: False}


@pytest.mark.asyncio
async def test_phone_llm_repeats_current_question_without_remote_inference():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-phone-repeat",
    ) as session:
        initial = await session.start()
        repeated = await session.send_user_turn("Can you repeat that?")

    assert repeated.current_node == "record_domestic_violence"
    assert repeated.assistant_text == initial.assistant_text


@pytest.mark.asyncio
async def test_phone_llm_stops_call_when_caller_says_stop():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-phone-stop",
    ) as session:
        await session.start()
        await session.send_user_turn("Stop.")

    assert session.finished


@pytest.mark.asyncio
async def test_phone_llm_opens_guided_income_source_question():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )
    question = (
        "What income or benefits does Michael receive, and how much and how often?"
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_source(question),
        call_id="text-phone-guided-question",
    ) as session:
        initial = await session.start()

    assert initial.assistant_text == (question,)


def test_phone_llm_boolean_value_accepts_confirmation_phrases():
    assert PhoneLLMService._boolean_value("That's correct.") is True
    assert PhoneLLMService._boolean_value("that is right") is True
    assert PhoneLLMService._boolean_value("Yes, that's right.") is True
    assert PhoneLLMService._boolean_value("Confirmed") is True
    assert PhoneLLMService._boolean_value("That's wrong.") is False
    assert PhoneLLMService._boolean_value("That is not right") is False
    assert PhoneLLMService._boolean_value("I am not sure") is None


@pytest.mark.asyncio
async def test_phone_llm_household_opening_does_not_leak_internal_dv_instruction():
    llm = PhoneLLMService(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_household_composition(),
        call_id="text-phone-household-opening",
    ) as session:
        initial = await session.start()

    spoken = " ".join(initial.assistant_text).lower()
    assert "how many other adults" in spoken
    assert "harm" not in spoken
    assert "only if" not in spoken


def _markup_context(*tool_names: str) -> LLMContext:
    schemas = {
        "record_assets_presence": FunctionSchema(
            name="record_assets_presence",
            description="Record whether the household has countable assets.",
            properties={"has_countable_assets": {"type": "boolean"}},
            required=["has_countable_assets"],
        ),
        "record_income_source": FunctionSchema(
            name="record_income_source",
            description="Record one income source.",
            properties={
                "category": {"type": "string"},
                "amount": {"type": "integer"},
                "period": {"type": "string"},
            },
            required=["category", "amount", "period"],
        ),
    }
    return LLMContext(
        messages=[],
        tools=ToolsSchema(
            standard_tools=[schemas[name] for name in tool_names if name in schemas]
        ),
    )


def test_phone_llm_parses_qwen_tool_call_markup():
    context = _markup_context("record_assets_presence")
    text = (
        "<tool_call>\n<function=record_assets_presence>\n"
        "<parameter=has_countable_assets>\nfalse\n</parameter>\n"
        "</function>\n</tool_call>"
    )

    assert PhoneLLMService._parse_streamed_tool_call(text, context) == (
        "record_assets_presence",
        {"has_countable_assets": False},
    )


def test_phone_llm_parses_inline_tool_call_markup():
    context = _markup_context("record_assets_presence")
    text = (
        "<|tool_call>call:record_assets_presence"
        "{has_countable_assets:False}<tool_call|>"
    )

    assert PhoneLLMService._parse_streamed_tool_call(text, context) == (
        "record_assets_presence",
        {"has_countable_assets": False},
    )


def test_phone_llm_parses_inline_tool_call_with_typed_arguments():
    context = _markup_context("record_income_source")
    text = (
        "<|tool_call>call:record_income_source"
        '{category:"Employment",amount:1200,period:"Monthly"}<tool_call|>'
    )

    assert PhoneLLMService._parse_streamed_tool_call(text, context) == (
        "record_income_source",
        {"category": "Employment", "amount": 1200, "period": "Monthly"},
    )


@pytest.mark.asyncio
async def test_phone_llm_holds_back_tool_call_markup_from_tts(monkeypatch):
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    pushed: list[str] = []

    async def capture(self, text):
        pushed.append(text)

    monkeypatch.setattr(OpenAILLMService, "_push_llm_text", capture)
    llm._markup_context = _markup_context("record_assets_presence")

    await llm._push_llm_text("I have that as ")
    await llm._push_llm_text(
        "<|tool_call>call:record_assets_presence"
        "{has_countable_assets:False}<tool_call|>"
    )

    assert pushed == ["I have that as "]


@pytest.mark.asyncio
@pytest.mark.parametrize("split", range(1, 20))
@pytest.mark.parametrize(
    "text",
    [
        (
            "<|tool_call>call:record_assets_presence"
            "{has_countable_assets:False}<tool_call|>"
        ),
        (
            "<function=record_assets_presence>"
            "<parameter=has_countable_assets>false</parameter></function>"
        ),
        (
            '<tool_call>{"name":"record_assets_presence",'
            '"arguments":{"has_countable_assets":false}}</tool_call>'
        ),
    ],
)
async def test_phone_llm_dispatches_recovered_markup_tool_call(
    monkeypatch, split, text
):
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    context = _markup_context("record_assets_presence")
    llm.run_function_calls = AsyncMock()

    async def fake_process(self, ctx):
        await self._push_llm_text(text[:split])
        await self._push_llm_text(text[split:])

    monkeypatch.setattr(OpenAILLMService, "_process_context", fake_process)
    pushed = AsyncMock()
    monkeypatch.setattr(OpenAILLMService, "_push_llm_text", pushed)

    await llm._process_context_with_markup_fallback(context)

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_assets_presence"
    assert function_call.arguments == {"has_countable_assets": False}
    pushed.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "markup",
    [
        "<tool_call>not a real call",
        "<|tool_call>not a real call<tool_call|>",
        "<function=unknown>not a real call</function>",
        "<function_call invalid>not a real call</function_call>",
        "<tool_ca",
        '<tool_call>{"name":"inactive","arguments":{"value":1}}</tool_call>',
    ],
)
async def test_phone_llm_replaces_unparseable_markup_with_repair(monkeypatch, markup):
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": "[Instructions]\n[User Prompt]\nWhat is your name?",
            }
        ],
        tools=[],
    )
    pushed: list[str] = []

    llm.run_function_calls = AsyncMock()

    async def fake_process(self, ctx):
        for fragment in markup:
            await self._push_llm_text(fragment)

    async def capture(self, text):
        pushed.append(text)

    monkeypatch.setattr(OpenAILLMService, "_process_context", fake_process)
    monkeypatch.setattr(OpenAILLMService, "_push_llm_text", capture)

    await llm._process_context_with_markup_fallback(context)

    assert pushed == ["What is your name?"]
    llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
async def test_phone_llm_declines_dv_exclusion_without_remote_inference():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_dv_exclusion"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[{"role": "user", "content": "No, he doesn't live with me."}]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_dv_exclusion"
    assert function_call.arguments == {}


@pytest.mark.asyncio
async def test_domestic_violence_exclusion_keeps_person_out_of_household():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Are you experiencing or have you experienced domestic violence?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_domestic_violence",
                    arguments={"is_experiencing": True},
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Does the person who caused the harm live with you? If so, you "
                    "can tell me their first name or how they are related."
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_dv_exclusion",
                    arguments={
                        "excluded_person_name": "Tommy",
                        "excluded_person_relationship": "brother",
                    },
                )
            ),
            ScriptedLLMResponse(
                text="Besides you, how many other adults live in your household?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_household_composition",
                    arguments={
                        "number_of_other_adults": 0,
                        "number_of_children": 0,
                    },
                )
            ),
            ScriptedLLMResponse(
                text="To confirm, your household has one adult, including you. Is that correct?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_household_composition",
                    arguments={"confirmed": True},
                )
            ),
            ScriptedLLMResponse(text="What income or benefits do you receive?"),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-dv-exclusion",
    ) as session:
        session.flow_manager.state["names"] = {
            "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
        }
        await session.start()
        await session.send_user_turn("Yes")
        await session.send_user_turn("My brother Tommy")
        await session.send_user_turn("Just me")
        turn = await session.send_user_turn("Yes, that's correct")

    assert turn.current_node == "record_income"
    people = turn.state["people"]["people"]
    tommy = next(person for person in people if person["full_name"] == "Tommy")
    assert tommy["roles"] == ["dv_excluded"]
    household_names = [
        member["name"] for member in turn.state["household_members"]["members"]
    ]
    assert household_names == ["Jack Adamson"]


def test_phone_llm_extracts_dv_exclusion_name_and_relationship():
    assert PhoneLLMService._dv_exclusion_value("My brother Tommy") == {
        "excluded_person_name": "Tommy",
        "excluded_person_relationship": "brother",
    }
    assert PhoneLLMService._dv_exclusion_value("my husband") == {
        "excluded_person_relationship": "husband"
    }
    assert PhoneLLMService._dv_exclusion_value("Tommy") == {
        "excluded_person_name": "Tommy"
    }
    assert PhoneLLMService._dv_exclusion_value("Yes") is None


@pytest.mark.asyncio
async def test_phone_llm_records_dv_exclusion_without_remote_inference():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_dv_exclusion"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(messages=[{"role": "user", "content": "My brother Tommy"}])
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_dv_exclusion"
    assert function_call.arguments == {
        "excluded_person_name": "Tommy",
        "excluded_person_relationship": "brother",
    }


def test_phone_llm_household_composition_handles_caller_only_households():
    assert PhoneLLMService._household_composition_value("It's just me") == (0, 0)
    assert PhoneLLMService._household_composition_value("I live alone") == (0, 0)
    assert PhoneLLMService._household_composition_value(
        "It is me and my two children"
    ) == (0, 2)
    assert (
        PhoneLLMService._household_composition_value("It's me and my brother") is None
    )


def _income_context() -> LLMContext:
    return LLMContext(
        messages=[
            {
                "role": "developer",
                "content": json.dumps(
                    {
                        "household_members": {
                            "members": [
                                {
                                    "name": "Victoria Lynn Rodriguez",
                                    "is_caller": True,
                                    "relationship": "self",
                                },
                                {
                                    "name": "Michael",
                                    "is_caller": False,
                                    "relationship": "son",
                                },
                                {
                                    "name": "Sophie",
                                    "is_caller": False,
                                    "relationship": "daughter",
                                },
                            ]
                        }
                    }
                ),
            }
        ]
    )


def test_phone_llm_income_receivers_handles_group_answers():
    context = _income_context()

    assert PhoneLLMService._income_receivers_value(
        context, "Everyone gets something"
    ) == {"receivers": ["Victoria Lynn Rodriguez", "Michael", "Sophie"]}
    assert PhoneLLMService._income_receivers_value(
        context, "The kids get benefits"
    ) == {"receivers": ["Michael", "Sophie"]}
    assert PhoneLLMService._income_receivers_value(
        context, "both of us get income"
    ) == {"receivers": ["Victoria Lynn Rodriguez", "Michael", "Sophie"]}
    assert PhoneLLMService._income_receivers_value(context, "nope") == {
        "receivers": [],
        "no_one_receives": True,
    }
    assert PhoneLLMService._income_receivers_value(
        context, "My household has no income"
    ) == {"receivers": [], "no_one_receives": True}
    assert PhoneLLMService._income_receivers_value(context, "No, Michael does") == {
        "receivers": ["Michael"]
    }


def test_phone_llm_income_receivers_handles_relationships():
    context = LLMContext(
        messages=[
            {
                "role": "developer",
                "content": json.dumps(
                    {
                        "household_members": {
                            "members": [
                                {
                                    "name": "Victoria Rodriguez",
                                    "is_caller": True,
                                    "relationship": "self",
                                },
                                {
                                    "name": "David",
                                    "is_caller": False,
                                    "relationship": "spouse",
                                },
                            ]
                        }
                    }
                ),
            }
        ]
    )

    assert PhoneLLMService._income_receivers_value(
        context, "my husband receives income"
    ) == {"receivers": ["David"]}
    assert (
        PhoneLLMService._income_receivers_value(
            context, "the kids don't receive anything"
        )
        is None
    )


def test_phone_llm_income_more_handles_phrases():
    assert PhoneLLMService._income_more_value("That's all") is False
    assert PhoneLLMService._income_more_value("nothing else") is False
    assert PhoneLLMService._income_more_value("nope, that's everything") is False
    assert PhoneLLMService._income_more_value("she also gets SSI") is True
    assert PhoneLLMService._income_more_value("there's more") is True
    assert PhoneLLMService._income_more_value("No") is False


def test_phone_llm_amount_and_period_handles_spoken_amounts_and_periods():
    assert PhoneLLMService._amount_and_period("twelve hundred a month from my job") == (
        1200,
        "Monthly",
    )
    assert PhoneLLMService._amount_and_period("two thousand dollars a year") == (
        2000,
        "Annually",
    )
    assert PhoneLLMService._amount_and_period("$800 every other week") == (
        800,
        "Biweekly",
    )
    assert PhoneLLMService._amount_and_period("no one has anything") == (None, "")


@pytest.mark.asyncio
async def test_phone_llm_income_source_handles_no_income_phrases():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "developer",
                    "content": json.dumps(
                        {
                            "household_members": {
                                "members": [
                                    {"name": "Victoria Rodriguez", "is_caller": True}
                                ]
                            }
                        }
                    ),
                },
                {"role": "user", "content": "She doesn't work, she has no income."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_source"
    assert function_call.arguments == {
        "category": "No Household Income",
        "amount": 0,
        "period": "Monthly",
    }


@pytest.mark.asyncio
async def test_phone_llm_summary_confirmation_detects_corrections():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"confirm_income_summary"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {"role": "user", "content": "Yes, but Michael's amount is wrong."}
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "confirm_income_summary"
    assert function_call.arguments == {"confirmed": False}


def test_phone_llm_household_counts_handle_couple_none_and_partner():
    assert PhoneLLMService._household_composition_value("none") == (0, 0)
    assert PhoneLLMService._household_composition_value("no one else") == (0, 0)
    assert PhoneLLMService._household_composition_value(
        "a couple of adults and one child"
    ) == (2, 1)
    assert PhoneLLMService._household_composition_value("my husband and me") == (1, 0)
    assert PhoneLLMService._household_composition_value(
        "two other adults and I don't have any children"
    ) == (2, 0)


def test_phone_llm_repeat_phrases_include_short_clarifications():
    for phrase in ("what?", "huh", "sorry?", "come again"):
        normalized = PhoneLLMService._normalize_spoken_text(phrase)
        assert normalized in PhoneLLMService._GLOBAL_REPEAT_PHRASES


def test_phone_llm_parses_json_tool_call_body():
    context = _markup_context("record_assets_presence")
    text = (
        '<tool_call>{"name": "record_assets_presence", '
        '"arguments": {"has_countable_assets": false}}</tool_call>'
    )

    assert PhoneLLMService._parse_streamed_tool_call(text, context) == (
        "record_assets_presence",
        {"has_countable_assets": False},
    )


@pytest.mark.asyncio
async def test_phone_llm_income_source_handles_unknown_amount_phrases():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    llm.run_function_calls = AsyncMock()

    await llm._process_context(
        LLMContext(
            messages=[
                {
                    "role": "developer",
                    "content": json.dumps(
                        {
                            "household_members": {
                                "members": [
                                    {
                                        "name": "Victoria Rodriguez",
                                        "is_caller": True,
                                    }
                                ]
                            }
                        }
                    ),
                },
                {"role": "user", "content": "I don't know how much she gets."},
            ]
        )
    )

    function_call = llm.run_function_calls.await_args.args[0][0]
    assert function_call.function_name == "record_income_source"
    assert function_call.arguments == {
        "category": "Income Not Provided",
        "amount": 0,
        "period": "Monthly",
    }


def test_phone_llm_income_receivers_resolve_registry_aliases():
    context = LLMContext(
        messages=[
            {
                "role": "developer",
                "content": json.dumps(
                    {
                        "household_members": {
                            "members": [
                                {
                                    "name": "Victoria Lynn Rodriguez",
                                    "is_caller": True,
                                    "aliases": ["Vicky"],
                                },
                                {"name": "Michael", "is_caller": False},
                            ]
                        }
                    }
                ),
            }
        ]
    )

    assert PhoneLLMService._income_receivers_value(
        context, "Vicky receives income"
    ) == {"receivers": ["Victoria Lynn Rodriguez"]}
    assert PhoneLLMService._income_receivers_value(
        context, "Vicky and Michael receive income"
    ) == {"receivers": ["Victoria Lynn Rodriguez", "Michael"]}


@pytest.mark.asyncio
async def test_state_context_includes_registry_aliases_for_household_members():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    registry = PeopleRegistry()
    registry.register_caller(first="Victoria", middle="Lynn", last="Rodriguez")
    registry.register_alias(registry.caller_record(), "Vicky")

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="state-context-aliases",
    ) as session:
        session.flow_manager.state.update(
            {
                "people": registry.to_state(),
                "household_members": {"members": registry.to_household_members()},
            }
        )
        message = session.flow_manager._build_state_context_message()

    assert message is not None
    content = json.loads(message["content"].rsplit("\n", 1)[-1])
    assert content["household_members"]["members"][0]["aliases"] == ["Vicky"]


def _income_context_with(content: str) -> LLMContext:
    context = _income_context()
    return LLMContext(
        messages=[*context.get_messages(), {"role": "user", "content": content}]
    )


def test_phone_llm_income_packets_value_parses_multiple_sources():
    context = _income_context()

    packets = PhoneLLMService._income_packets_value(
        context,
        "She gets $400 a month from SSI and $200 a month in food stamps.",
    )

    assert packets == [
        {"category": "SSI", "amount": 400, "period": "Monthly"},
        {"category": "Food Stamps", "amount": 200, "period": "Monthly"},
    ]


def test_phone_llm_income_packets_value_handles_mixed_periods():
    context = _income_context()

    packets = PhoneLLMService._income_packets_value(
        context,
        "She gets $1,200 a month from work, $350 child support, "
        "and $2,000 a year from a pension.",
    )

    assert packets == [
        {"category": "Employment", "amount": 1200, "period": "Monthly"},
        {"category": "Child Support", "amount": 350},
        {
            "category": "Pension/Retirement (Not Soc. Sec.)",
            "amount": 2000,
            "period": "Annually",
        },
    ]


def test_phone_llm_income_packets_value_keeps_social_security_clarification():
    context = _income_context()

    assert (
        PhoneLLMService._income_packets_value(
            context, "She gets $800 a month from Social Security."
        )
        is None
    )


def test_phone_llm_deterministic_gate_returns_multiple_income_requests():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    context = _income_context_with(
        "She gets $400 a month from SSI and $200 a month in food stamps."
    )

    requests = llm._deterministic_function_requests(context)

    assert [name for name, _ in requests] == [
        "record_income_source",
        "record_income_source",
    ]
    assert requests[0][1] == {
        "category": "SSI",
        "amount": 400,
        "period": "Monthly",
    }
    assert requests[1][1] == {
        "category": "Food Stamps",
        "amount": 200,
        "period": "Monthly",
    }


def test_phone_llm_amount_and_period_handles_short_spoken_money():
    assert PhoneLLMService._amount_and_period("eight fifty a month") == (
        850,
        "Monthly",
    )
    assert PhoneLLMService._amount_and_period("fifteen fifty per month") == (
        1550,
        "Monthly",
    )
    assert PhoneLLMService._amount_and_period("two fifty a week") == (250, "Weekly")
    assert PhoneLLMService._amount_and_period("eight twenty five a month") == (
        825,
        "Monthly",
    )
    assert PhoneLLMService._amount_and_period("twenty five dollars") == (25, "")
    # Without a currency or period cue the short form stays ambiguous.
    assert PhoneLLMService._amount_and_period("eight fifty") == (None, "")


def test_phone_llm_word_amount_does_not_combine_unrelated_numbers():
    assert (
        PhoneLLMService._word_amount("I have two kids and earn twelve hundred a month")
        == 1200
    )
    assert PhoneLLMService._word_amount("no one has anything") is None
    assert PhoneLLMService._word_amount("one thousand two hundred dollars") == 1200


def test_phone_llm_deterministic_gate_parses_short_spoken_amount():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    llm._phone_llm_active_tool_names = frozenset({"record_income_source"})
    context = _income_context_with("I get eight fifty a month from my job")

    requests = llm._deterministic_function_requests(context)

    assert requests == [
        (
            "record_income_source",
            {"category": "Employment", "amount": 850, "period": "Monthly"},
        )
    ]


def test_phone_llm_household_counts_infer_named_adult_relationships():
    assert PhoneLLMService._household_composition_value("my mom and my two kids") == (
        1,
        2,
    )
    assert PhoneLLMService._household_counts("my brother and my sister") == (2, None)
    assert PhoneLLMService._household_counts("my brothers") == (None, None)
    assert (
        PhoneLLMService._household_missing_count_prompt("my brother and my sister")
        == "How many children under 18 live in your household?"
    )
    assert PhoneLLMService._household_composition_value("my husband and me") == (1, 0)
    assert PhoneLLMService._household_composition_value(
        "my mom and dad and my two kids"
    ) == (2, 2)


@pytest.mark.asyncio
async def test_phone_llm_household_composition_uses_named_adult_relationships():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="text-phone-household-relationships",
    ) as session:
        await session.start()
        await session.send_user_turn("No")
        turn = await session.send_user_turn("It's me, my mom, and my two kids")

    assert turn.current_node == "confirm_household_composition"
    pending = turn.state["_pending_household_composition"]
    assert pending["number_of_adults"] == 2
    assert pending["number_of_children"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Before <function=unknown>private payload</function> After", "Before  After"),
        ("Before <tool_call>private payload</tool_call> After", "Before  After"),
        ("Before <|tool_call>private payload<tool_call|> After", "Before  After"),
        (
            "Before <function_call bad>private payload</function_call> After",
            "Before  After",
        ),
        (
            "Before <start_function_call>private payload</start_function_call> After",
            "Before  After",
        ),
        ("Before <TOOL_CALL>private payload</TOOL_CALL> After", "Before  After"),
        (
            "Before <tool_call><function=bad>private</function></tool_call> After",
            "Before  After",
        ),
        (
            "Before <tool_call><tool_call>private</tool_call>secret</tool_call> After",
            "Before  After",
        ),
        (
            "Before <tool_call>private<function=bad>payload</tool_call> After",
            "Before  After",
        ),
        ("Before <tool_call>private payload", "Before "),
        ("Before <function=bad private payload", "Before "),
        ("Before <function_call", "Before "),
        ("Before <tool_ca", "Before "),
        ("Before <|tool_call", "Before "),
        ("Before </tool_call> After", "Before  After"),
        ("<tool_call>private</tool_call><function=bad>secret</function>Done", "Done"),
        (
            "3 < 5, 8 > 2; <address> and <tool_callback> are text.",
            "3 < 5, 8 > 2; <address> and <tool_callback> are text.",
        ),
        (
            "Ordinary <functionality> and <function_calls>.",
            "Ordinary <functionality> and <function_calls>.",
        ),
        ("Trailing <", "Trailing <"),
    ],
)
async def test_phone_llm_sanitizes_other_text_paths_before_tts(
    monkeypatch, text, expected
):
    """Replay model-style character chunks outside the recovery inference path."""
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    pushed: list[str] = []

    async def capture(self, frame, direction=None):
        if isinstance(frame, LLMTextFrame):
            pushed.append(frame.text)

    monkeypatch.setattr(OpenAILLMService, "push_frame", capture)
    await llm.push_frame(LLMFullResponseStartFrame())
    for fragment in text:
        await llm._push_llm_text(fragment)
    await llm.push_frame(LLMFullResponseEndFrame())

    assert "".join(pushed) == expected
    pushed.clear()
    await llm.push_frame(LLMFullResponseStartFrame())
    await llm._push_llm_text("The next question.")
    await llm.push_frame(LLMFullResponseEndFrame())
    assert "".join(pushed) == "The next question."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            ("I heard you. ", "<", "|tool_", "call>call:unknown{broken"),
            "I heard you. What is your name?",
        ),
        (("3 ", "<", " 5 and trailing ", "<"), "3 < 5 and trailing <"),
        (("Use ", "<fun", "ctionality> as text."), "Use <functionality> as text."),
    ],
)
async def test_phone_llm_sse_replay_emits_only_prose_or_repair(
    monkeypatch, chunks, expected
):
    """Synthetic PhoneLLM-style SSE replay, not a live model/voice evaluation."""
    events = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "replay",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "phonellm-replay",
                    "choices": [
                        {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                    ],
                }
            )
            + "\n\n"
            for chunk in chunks
        )
        + "data: [DONE]\n\n"
    )

    async def replay(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=events
        )

    pushed: list[str] = []

    async def capture(self, frame, direction=None):
        if isinstance(frame, LLMTextFrame):
            pushed.append(frame.text)

    monkeypatch.setattr(OpenAILLMService, "push_frame", capture)
    context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": "[Instructions]\n[User Prompt]\nWhat is your name?",
            }
        ],
        tools=[],
    )
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(replay)) as client,
        AsyncOpenAI(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", http_client=client
        ) as api,
    ):
        llm._client = api
        await llm.push_frame(LLMFullResponseStartFrame())
        await llm._process_context_with_markup_fallback(context)
        await llm.push_frame(LLMFullResponseEndFrame())

    assert "".join(pushed) == expected
