"""Synthetic OpenAI SSE at the HTTP seam; no provider credentials or network."""

import copy
import json
from collections import deque
from contextlib import asynccontextmanager

import httpx
from openai import AsyncOpenAI


def chunk(delta=None, *, finish_reason=None, choices=None, **extra):
    return {
        "id": "synthetic-response",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "synthetic-model",
        "choices": choices
        if choices is not None
        else [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
        **extra,
    }


def tool(index=0, *, id=None, name=None, arguments=None):
    value = {"index": index}
    if id is not None:
        value.update(id=id, type="function")
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    if function:
        value["function"] = function
    return value


def tool_response(index=0, *, name="record_name", arguments=None, split_name=False):
    arguments = arguments or {"first": "Avery", "middle": "", "last": "Example"}
    return [
        chunk({"content": "Thank you. "}),
        chunk(
            {
                "tool_calls": [
                    tool(
                        index,
                        id="call-synthetic",
                        name=name.rsplit("_", 1)[0] + "_" if split_name else name,
                    )
                ]
            }
        ),
        *(
            [chunk({"tool_calls": [tool(index, name=name.rsplit("_", 1)[-1])]})]
            if split_name
            else []
        ),
        chunk({"tool_calls": [tool(index, arguments=json.dumps(arguments))]}),
        chunk(finish_reason="tool_calls"),
    ]


@asynccontextmanager
async def replay_client(*responses):
    pending = deque(responses)
    requests = []

    async def replay(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        assert pending, "Unexpected additional inference"
        response = pending.popleft()
        if isinstance(response, httpx.AsyncByteStream):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=response
            )
        events = "".join("data: " + json.dumps(event) + "\n\n" for event in response)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=events + "data: [DONE]\n\n",
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(replay)) as client,
        AsyncOpenAI(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", http_client=client
        ) as api,
    ):
        yield api, requests


async def run_recording_turn(llm, events, *, followups=1):
    """Public pipeline replay; the supplied LLM chooses raw vs adapted assembly."""
    from pipecat.flows.types import FlowsFunctionSchema

    from intake_bot.testing.text_pipeline import TextSession

    async def record_value(args, flow_manager):
        flow_manager.state.setdefault("values", []).append(args["value"])
        return {"status": "success"}

    node = {
        "name": "record_values",
        "respond_immediately": False,
        "task_messages": [
            {"role": "system", "content": "[User Prompt] Please provide a value."}
        ],
        "functions": [
            FlowsFunctionSchema(
                name="record_value",
                description="Record the supplied value.",
                properties={"value": {"type": "integer"}},
                required=["value"],
                handler=record_value,
            )
        ],
    }
    dispatched = []

    @llm.event_handler("on_function_calls_started")
    async def calls_started(service, function_calls):
        dispatched.extend(function_calls)

    followup = [chunk({"content": "Values recorded."}), chunk(finish_reason="stop")]
    async with replay_client(events, *[followup for _ in range(followups)]) as (
        api,
        requests,
    ):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node, flush_timeout_secs=1
        ) as session:
            errors = []

            @session.worker.event_handler("on_pipeline_error")
            async def pipeline_error(worker, frame):
                errors.append(frame.error)

            await session.start()
            turn = await session.send_user_turn("Please record the supplied values.")
            messages = copy.deepcopy(
                session.context_aggregator.assistant().context.get_messages()
            )
    assert errors == [], "Unexpected pipeline errors: " + repr(errors)
    return turn, dispatched, messages, requests
