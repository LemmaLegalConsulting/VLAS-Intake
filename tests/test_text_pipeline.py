import asyncio
import json
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from pipecat.flows import FlowError
from pipecat.flows.types import FlowsFunctionSchema, NodeEntered
from pipecat.frames.frames import (
    InputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    NodeDependencies,
    node_complete_intake,
    node_record_address,
    node_record_domestic_violence,
    node_record_language,
    node_record_name,
    node_record_names,
    node_record_service_area,
)
from intake_bot.services.legalserver import _intake_review_text
from intake_bot.telemetry import get_telemetry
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
    [
        [],
        [
            {
                "first": "Avery",
                "middle": "Rae",
                "last": "Sample",
                "suffix": "",
                "type": "Maiden Name",
            }
        ],
    ],
)
async def test_alternate_name_tool_advertises_fields_and_advances_to_address(aliases):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    opening = [
        chunk({"content": "Have you used another name?"}),
        chunk(finish_reason="stop"),
    ]
    proposed = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        0,
                        id="propose-alias",
                        name="propose_additional_names",
                        arguments=json.dumps({"names": aliases}),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    recorded = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        0,
                        id="alias",
                        name="record_names",
                        arguments=json.dumps(
                            {
                                "names": aliases,
                                "caller_quote": "Yes, that is correct."
                                if aliases
                                else "",
                            }
                        ),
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
    responses = [opening, *([proposed] if aliases else []), recorded, address]
    async with replay_client(*responses) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_names()) as session:
            await session.start()
            turn = await session.send_user_turn(
                "Avery Rae Sample, my maiden name." if aliases else "No."
            )
            if aliases:
                assert "names" not in turn.state
                turn = await session.send_user_turn("Yes, that is correct.")

    tool_request = requests[2 if aliases else 1]
    schema = next(
        t["function"]["parameters"]
        for t in tool_request["tools"]
        if t["function"]["name"] == "record_names"
    )
    assert schema["required"] == ["names", "caller_quote"]
    names = schema["properties"]["names"]
    assert names["type"] == "array" and names.get("minItems", 0) == 0
    item = names["items"]
    assert item["type"] == "object" and item["additionalProperties"] is False
    assert set(item["required"]) == {"first", "middle", "last", "suffix", "type"}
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
    assert turn.state["names"]["names"] == (
        [{"first": "Avery", "middle": "Rae", "last": "Sample", "type": "Maiden Name"}]
        if aliases
        else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1, 2, 7])
@pytest.mark.parametrize("split_name", [False, True])
async def test_all_llm_streamed_name_is_saved_once_and_advances(index, split_name):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    opening = [
        chunk({"content": "What is your full legal name?"}),
        chunk(finish_reason="stop"),
    ]
    propose = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        0,
                        id="call-propose",
                        name="propose_legal_name",
                        arguments=json.dumps(
                            {
                                "caller_spellings": [],
                                "first": "Avery",
                                "middle": "",
                                "last": "Example",
                            }
                        ),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    next_question = [
        chunk({"content": "Which Virginia city or county did this happen in?"}),
        chunk(finish_reason="stop"),
    ]
    async with replay_client(
        opening,
        propose,
        tool_response(
            index,
            arguments={
                "first": "Avery",
                "middle": "",
                "last": "Example",
                "caller_quote": "Yes, that is correct.",
            },
            split_name=split_name,
        )[1:],
        next_question,
    ) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            await session.start()
            await session.send_user_turn("Avery Example.")
            turn = await session.send_user_turn("Yes, that is correct.")

    assert len(requests) == 4
    assert [call.tool_call_id for call in dispatched] == [
        "call-propose",
        "call-synthetic",
    ]
    assert turn.current_node == "record_service_area"
    assert len(turn.state["names"]["names"]) == 1
    assert turn.state["names"]["names"][0]["first"] == "Avery"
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
        "empty_tool_finish",
    ],
)
async def test_all_llm_rejects_unsupported_stream_without_saving_any_name(failure):
    events = tool_response(2)[1:]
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
        events[1] = chunk(
            {
                "tool_calls": [
                    tool(2, arguments="{}"),
                    tool(7, id="second", name="record_name"),
                ]
            }
        )
    elif failure == "conflicting_id":
        events[1] = chunk({"tool_calls": [tool(2, id="different", arguments="{}")]})
    elif failure == "missing_index":
        events[1] = chunk({"tool_calls": [tool(None, arguments="{}")]})
    elif failure == "empty_tool_finish":
        events = [chunk(finish_reason="tool_calls")]
    elif failure == "truncated":
        events = events[:-1]
    elif failure == "invalid_json":
        events[1] = chunk(
            {"tool_calls": [tool(2, arguments="{broken private arguments")]}
        )

    opening = [
        chunk({"content": "What is your full legal name?"}),
        chunk(finish_reason="stop"),
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    # AllLLMService retries structural stream failures once before reporting error.
    async with replay_client(opening, events, events) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            initial = await session.start()
            turn = await session.send_user_turn("Yes, correct.")

    assert len(requests) == 3
    assert dispatched == []
    assert turn.current_node == "record_name"
    assert turn.state == initial.state
    assert turn.error is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [(2, 7), (7, 2)])
async def test_all_llm_sequential_calls_keep_ids_and_execute_exactly_once(indices):
    events = []
    for index, identity, value in zip(indices, ["first", "second"], [11, 22]):
        events.append(chunk({"tool_calls": [tool(index, id=identity, name="record_")]}))
        events.append(chunk({"tool_calls": [tool(index, name="value")]}))
        for character in json.dumps({"value": value}):
            events.append(chunk({"tool_calls": [tool(index, arguments=character)]}))
    events.append(chunk(finish_reason="tool_calls"))
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    turn, dispatched, messages, requests = await run_recording_turn(
        llm, events, followups=1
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
    assert len(requests) == 2
    assert turn.assistant_text == ("Values recorded.",)


@pytest.mark.asyncio
async def test_all_llm_cancellation_closes_http_stream_without_dispatching_partial_call():
    ready = asyncio.Event()

    class HoldingToolStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for event in tool_response(2)[1:-1]:
                yield ("data: " + json.dumps(event) + "\n\n").encode()
            ready.set()
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    source = HoldingToolStream()
    opening = [
        chunk({"content": "What is your full legal name?"}),
        chunk(finish_reason="stop"),
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    async with replay_client(opening, source) as (api, _):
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
async def test_all_llm_schema_or_unknown_tool_error_never_claims_saved_name(failure):
    opening = [
        chunk({"content": "What is your full legal name?"}),
        chunk(finish_reason="stop"),
    ]
    events = tool_response(
        2,
        name="unadvertised" if failure == "unknown_tool" else "record_name",
        arguments={"first": "", "middle": "", "last": "Example"},
    )[1:]
    followup = [
        chunk({"content": "Please give your first and last name."}),
        chunk(finish_reason="stop"),
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(opening, events, followup) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_name(), flush_timeout_secs=1
        ) as session:
            initial = await session.start()
            turn = await session.send_user_turn("Yes, correct.")
    assert turn.current_node == "record_name"
    assert turn.state == initial.state
    assert len(requests) == 3
    results = [
        message for message in requests[2]["messages"] if message.get("role") == "tool"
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
                    arguments={
                        "decision": "location",
                        "location": SERVICE_AREA_TURN,
                        "caller_quote": SERVICE_AREA_TURN,
                    },
                )
            ),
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
        entries = []

        @session.flow_manager.event_handler("on_node_entered")
        async def on_node_entered(manager, entered: NodeEntered):
            entries.append((entered.node, entered.function))

        recorder = get_telemetry(session.flow_manager)
        assert recorder is not None
        initial = await session.start()
        assert recorder.snapshot()["steps"] == {"record_service_area": 1}
        turn = await session.send_user_turn(SERVICE_AREA_TURN)
        assert recorder.snapshot()["steps"] == {
            "record_service_area": 1,
            "record_case_type": 1,
        }
        assert recorder.snapshot()["last_step"] == "record_case_type"
        assert recorder.snapshot()["validations"] == {"service_area:success": 1}

        await session.flow_manager.set_node_from_config(
            {**node_record_service_area(), "respond_immediately": False}
        )
        before_rejection = recorder.snapshot()
        assert before_rejection["steps"] == {
            "record_service_area": 2,
            "record_case_type": 1,
        }
        assert before_rejection["last_step"] == "record_service_area"
        with pytest.raises(FlowError, match="task_messages"):
            await session.flow_manager.set_node_from_config({"name": "rejected"})
        assert recorder.snapshot() == before_rejection

    assert initial.assistant_text == ("What city or county did this happen in?",)
    assert turn.state["service_area"] == SERVICE_AREA_EXPECTED_STATE
    assert turn.current_node == "record_case_type"
    assert entries == [
        ("record_service_area", None),
        ("record_case_type", "record_service_area"),
        ("record_service_area", None),
    ]
    assert turn.assistant_text == (
        "In a few words, please describe the issue you need help with.",
    )
    assert "record_service_area" in llm.calls[0].tool_names


@pytest.mark.asyncio
@pytest.mark.parametrize("client_version", ["1.0.0", "2.3.0", "2.4.0"])
async def test_rtvi_node_progress_respects_client_version(client_version):
    initial = {
        "name": "start",
        "task_messages": [{"role": "system", "content": "Wait for the caller."}],
        "respond_immediately": False,
    }
    llm = ScriptedLLMService([ScriptedLLMResponse(text="Next question?")])
    async with TextSession(llm=llm, initial_node=initial) as session:
        messages = []
        ready = asyncio.Event()
        session.worker.add_reached_downstream_filter(
            (OutputTransportMessageUrgentFrame,)
        )

        @session.worker.event_handler("on_frame_reached_downstream")
        async def collect(worker, frame):
            messages.append(frame.message)
            if frame.message["type"] == "bot-ready":
                ready.set()

        await session.start()
        assert await session.worker.flush_pipeline(timeout=2)
        await session.worker.queue_frame(
            InputTransportMessageFrame(
                message={
                    "label": "rtvi-ai",
                    "type": "client-ready",
                    "id": "ready",
                    "data": {"version": client_version},
                }
            )
        )
        await asyncio.wait_for(ready.wait(), timeout=2)
        await session.flow_manager.set_node_from_config({**initial, "name": "next"})
        turn = await session.send_user_turn("I am ready.")
        assert turn.assistant_text == ("Next question?",)

    bot_ready = next(message for message in messages if message["type"] == "bot-ready")
    assert bot_ready["data"]["version"] == (
        client_version if client_version.startswith("1.") else "2.4.0"
    )
    progress = [m["data"] for m in messages if m["type"] == "flow-node-entered"]
    # Pipecat assumes the current version before client-ready. After the
    # handshake, older clients keep working but receive no further progress.
    expected_progress = [{"node": "start"}]
    if client_version == "2.4.0":
        expected_progress.append({"node": "next", "previous_node": "start"})
    assert progress == expected_progress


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
                    arguments={
                        "decision": "location",
                        "location": SERVICE_AREA_TURN,
                        "caller_quote": SERVICE_AREA_TURN,
                    },
                )
            ),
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
    propose = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        id="propose-address",
                        name="propose_address",
                        arguments=json.dumps(args),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    submission = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        id="address",
                        name=name,
                        arguments=json.dumps(
                            {**args, "caller_quote": reply}
                            if name == "record_address"
                            else args
                        ),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    repair = [
        chunk({"content": "Could you clarify your address?"}),
        chunk(finish_reason="stop"),
    ]
    confirms = name == "record_address" and finished
    responses = [
        opening,
        *([propose] if confirms else []),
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
            assert not session.finished
            if finished:
                assert turn.current_node == "record_safe_call"

    tools = {
        t["function"]["name"]: t["function"]["parameters"] for t in requests[1]["tools"]
    }
    assert set(tools["record_address"]["required"]) == {
        "caller_quote",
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
    address_args = {
        "street": "245 Oak Ridge Road",
        "street_2": "apartment three",
        "city": "Amelia",
        "state": "Virginia",
        "zip": "23002",
        "county": "Amelia",
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your mailing address?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="propose_address",
                    arguments=address_args,
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_address",
                    arguments={**address_args, "caller_quote": "Yes, that is correct."},
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_safe_call", {"answer": "no", "caller_quote": "No calls."}
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_safe_sms",
                    {"answer": "yes", "caller_quote": "Texts are fine."},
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
        readback = await session.send_user_turn(
            "245 Oak Ridge Road, apartment three, Amelia, Virginia 23002, Amelia County."
        )
        assert not session.finished
        assert "245 Oak Ridge Road, Apartment 3" in readback.assistant_text[0]
        turn = await session.send_user_turn("Yes, that is correct.")
        assert turn.current_node == "record_safe_call"
        turn = await session.send_user_turn("No calls.")
        assert turn.current_node == "record_safe_sms"
        turn = await session.send_user_turn("Texts are fine.")
        assert turn.state["contact_safety"] == {"call": "no", "sms": "yes"}

    assert initial.assistant_text == ("What is your mailing address?",)
    assert turn.state["address"]["address"]["street"] == "245 Oak Ridge Road"
    assert turn.state["address"]["address"]["street_2"] == "Apartment 3"
    assert turn.current_node == "complete_intake"
    recorder = get_telemetry(session.flow_manager)
    assert recorder is not None
    assert recorder.snapshot()["completed"] is True
    assert session.finished


@pytest.mark.asyncio
async def test_spanish_contact_safety_requires_whole_reply_and_keeps_limits():
    def answer(field, value, quote):
        return ScriptedLLMResponse(
            function_call=ScriptedFunctionCall(
                f"record_safe_{field}", {"answer": value, "caller_quote": quote}
            )
        )

    limited = "Sí, pero solo a ciertas horas."
    window = "Solo de dos a cuatro de la tarde."
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="¿Cuál es su dirección postal?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "skip_mailing_address", {"reason": "declined"}
                )
            ),
            answer("call", "yes", "Sí"),
            answer("call", "limited", limited),
            answer("times", "limited", window),
            answer("voicemail", "no", "No."),
            answer("identify", "unknown", "No sé."),
            answer("sms", "no", "No, gracias."),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_address()) as session:
        session.flow_manager.state["language"] = {"language": "Spanish"}
        await session.start()
        question = await session.send_user_turn("Prefiero no dar mi dirección.")
        assert "seguro que le llamemos" in question.assistant_text[0]
        retry = await session.send_user_turn(limited)
        assert retry.assistant_text == question.assistant_text
        assert "contact_safety" not in retry.state
        for reply, prompt in [
            (limited, "En qué horario"),
            (window, "mensaje de voz"),
            ("No.", "Asistencia Legal"),
            ("No sé.", "mensajes de texto"),
        ]:
            turn = await session.send_user_turn(reply)
            assert prompt in turn.assistant_text[0]
        turn = await session.send_user_turn("No, gracias.")
        assert session.finished
        assert turn.state["contact_safety"] == {
            "call": "limited",
            "times": "limited",
            "window": window,
            "voicemail": "no",
            "identify": "unknown",
            "sms": "no",
        }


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
async def test_text_session_handles_language_prompt():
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
async def test_language_guard_rejects_mistranscribed_non_language_reply():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_language",
                    arguments={"language": "English"},
                )
            ),
            ScriptedLLMResponse(
                text="Would you like to continue in English or Spanish? ¿Le gustaría continuar en inglés o español?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_language",
                    arguments={"language": "English"},
                )
            ),
            ScriptedLLMResponse(text="Could you please provide your callback number?"),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_record_language(include_initial_greeting=True),
        call_id="text-language-guard",
    ) as session:
        await session.start()
        rejected = await session.send_user_turn("One.")
        assert "language" not in rejected.state
        assert rejected.current_node == "record_language"
        accepted = await session.send_user_turn("English, please.")

    assert accepted.state["language"] == {"language": "English"}
    assert accepted.current_node == "record_phone_number"


@pytest.mark.asyncio
async def test_all_llm_language_reask_uses_bilingual_scripted_frames():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    reask = [
        chunk(
            {
                "content": (
                    "I'm sorry, I didn't quite catch that. Would you like to continue "
                    "in English or Spanish? / ¿Le gustaría continuar en inglés o español?"
                )
            }
        ),
        chunk(finish_reason="stop"),
    ]
    selected = [
        chunk(
            {
                "tool_calls": [
                    tool(
                        0,
                        id="lang-1",
                        name="record_language",
                        arguments=json.dumps({"language": "English"}),
                    )
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]
    phone = [
        chunk({"content": "Could you please provide your callback number?"}),
        chunk(finish_reason="stop"),
    ]
    async with replay_client(reask, selected, phone) as (api, _requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_language(),
            call_id="text-language-reask-voices",
        ) as session:
            await session.start()
            turn = await session.send_user_turn("so much.")
            assert turn.assistant_text == (
                "Would you like to continue in English or Spanish?",
                "¿Le gustaría continuar en inglés o español?",
            )
            assert "language" not in turn.state
            done = await session.send_user_turn("English, please.")

    assert done.state["language"] == {"language": "English"}
    assert done.current_node == "record_phone_number"


@pytest.mark.asyncio
async def test_terminal_initial_node_returns_its_farewell():
    async with TextSession(
        llm=ScriptedLLMService([]), initial_node=node_complete_intake()
    ) as session:
        turn = await session.start()
        assert session.finished
        assert len(turn.assistant_text) == 1
        assert "goodbye" in turn.assistant_text[0].casefold()


@pytest.mark.asyncio
async def test_language_final_answer_inference_does_not_replay_chooser():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    prose = [
        chunk({"content": "Which language would you prefer?"}),
        chunk(finish_reason="stop"),
    ]
    async with replay_client(prose) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_language()) as session:
            await session.start()
            turn = await session.send_user_turn("One. Please hang up.")
            assert session.finished
    assert len(requests) == 1
    assert len(turn.assistant_text) == 1
    assert "goodbye" in turn.assistant_text[0].casefold()


@pytest.mark.asyncio
async def test_stop_retains_an_additional_name_without_committing_it():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Have you used any other names?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_names",
                    arguments={
                        "names": [
                            {"first": "Avery", "last": "Quinn", "type": "Maiden Name"}
                        ]
                    },
                )
            ),
        ]
    )
    legal_name = {"first": "Avery", "last": "Example", "type": "Legal Name"}
    async with TextSession(llm=llm, initial_node=node_record_names()) as session:
        session.flow_manager.state["names"] = {"names": [legal_name]}
        await session.start()
        turn = await session.send_user_turn(
            "My maiden name is Avery Quinn. Please hang up."
        )
        assert session.finished
    assert turn.state["caller_unconfirmed_answer"] == {
        "step": "record_names",
        "reply": "My maiden name is Avery Quinn.",
    }
    assert turn.state["names"] == {"names": [legal_name]}
    assert (
        "Unverified caller reply (record_names): My maiden name is Avery Quinn."
        in _intake_review_text(turn.state)
    )
