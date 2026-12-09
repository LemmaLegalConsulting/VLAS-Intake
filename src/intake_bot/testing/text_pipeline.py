from __future__ import annotations

import asyncio
import copy
import uuid
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Self, cast

from pipecat.flows import NodeConfig
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallFromLLM,
    LLMAssistantPushAggregationFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.runner import WorkerRunner

from intake_bot.bot import (
    AllLLMService,
    StateContextFlowManager,
    build_context_aggregator,
)
from intake_bot.caller_stop import (
    CALLER_ENDED_NODE,
    CallerStopTurn,
    StopClarificationCompletedFrame,
    StopClarificationSpeakFrame,
)
from intake_bot.nodes.nodes import (
    NodeDependencies,
    caller_ended_conversation,
    end_conversation,
    node_start,
)
from intake_bot.nodes.readback import READBACK_COMMIT_TOOLS
from intake_bot.readback_turn import (
    ReadbackSpeakFrame,
    ReadbackTurns,
    caller_inference_reply,
    inference_reply,
)
from intake_bot.telemetry import TelemetryRecorder


@dataclass(frozen=True)
class ScriptedFunctionCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ScriptedLLMResponse:
    text: str | None = None
    function_call: ScriptedFunctionCall | None = None

    def __post_init__(self) -> None:
        if self.text and self.function_call:
            raise ValueError(
                "A scripted response cannot contain text and a function call"
            )
        if not self.text and not self.function_call:
            raise ValueError("A scripted response must contain text or a function call")


@dataclass(frozen=True)
class ScriptedLLMCall:
    messages: tuple[Any, ...]
    tool_names: tuple[str, ...]


class ScriptedLLMService(LLMService):
    """Deterministic LLM service that still exercises Pipecat tool dispatch."""

    _readback_turns: ReadbackTurns | None = None

    def __init__(self, responses: Iterable[ScriptedLLMResponse]):
        super().__init__(
            settings=LLMSettings(
                model="scripted",
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
            )
        )
        self.caller_stop = CallerStopTurn()
        self._responses = deque(responses)
        self.calls: list[ScriptedLLMCall] = []
        self._tool_call_counter = 0

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        raise NotImplementedError("ScriptedLLMService only supports pipeline inference")

    async def run_function_calls(self, function_calls):
        """Wait for scripted tool handlers so text turns have deterministic completion."""
        calls = list(function_calls)
        if self.caller_stop.collect(calls):
            return
        if self._readback_turns is not None:
            self._readback_turns.remember_calls(calls, READBACK_COMMIT_TOOLS)
        await super().run_function_calls(calls)
        tasks = tuple(task for task in self._function_call_tasks if task is not None)
        if tasks:
            await asyncio.gather(*tasks)

    async def process_frame(self, frame, direction: FrameDirection):
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            return
        token = caller_inference_reply.set(inference_reply(frame))
        try:
            self.caller_stop.protect(frame)
            await super().process_frame(frame, direction)
            if not frame.speculation:
                await self.caller_stop.process(frame.context, self._respond)
        finally:
            caller_inference_reply.reset(token)

    async def _respond(self, context: LLMContext) -> None:
        tools = getattr(context.tools, "standard_tools", ())
        self.calls.append(
            ScriptedLLMCall(
                messages=tuple(copy.deepcopy(context.get_messages())),
                tool_names=tuple(tool.name for tool in tools),
            )
        )
        if not self._responses:
            raise AssertionError(
                "ScriptedLLMService received an unexpected LLM request"
            )

        response = self._responses.popleft()
        if not self.caller_stop.ending:
            await self.push_frame(LLMFullResponseStartFrame())
        if response.function_call is not None:
            self._tool_call_counter += 1
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name=response.function_call.name,
                        tool_call_id=f"scripted-call-{self._tool_call_counter}",
                        arguments=response.function_call.arguments,
                        context=context,
                    )
                ]
            )
        elif not self.caller_stop.ending:
            await self.push_frame(LLMTextFrame(response.text or ""))
        if not self.caller_stop.ending:
            await self.push_frame(LLMFullResponseEndFrame())


class TextOutputAdapter(FrameProcessor):
    """Replace audio TTS with text while preserving assistant context semantics."""

    def __init__(self):
        super().__init__()
        self.outputs: list[str] = []
        self._announced_text_counts: dict[str, int] = {}
        self.finished = False
        self.end_received = asyncio.Event()
        self._llm_response_text: list[str] | None = None
        self.responses_in_progress = 0

    @property
    def transcript(self) -> tuple[str, ...]:
        partial = "".join(self._llm_response_text or [])
        return tuple(self.outputs) + ((partial,) if partial else ())

    def record_spoken_text(self, text: str) -> None:
        if not text:
            return
        self.outputs.append(text)
        self._announced_text_counts[text] = self._announced_text_counts.get(text, 0) + 1

    async def process_frame(self, frame, direction: FrameDirection):
        if isinstance(frame, EndFrame):
            self.finished = True
            self.end_received.set()
        await super().process_frame(frame, direction)

        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self.responses_in_progress += 1
            self._llm_response_text = []
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            if self._llm_response_text is not None:
                self._llm_response_text.append(frame.text)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            self.responses_in_progress = max(0, self.responses_in_progress - 1)
            if self._llm_response_text:
                response = "".join(self._llm_response_text)
                if response.strip():
                    self.outputs.append(response)
            self._llm_response_text = None
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSSpeakFrame):
            announced_count = self._announced_text_counts.get(frame.text, 0)
            if announced_count:
                if announced_count == 1:
                    self._announced_text_counts.pop(frame.text)
                else:
                    self._announced_text_counts[frame.text] = announced_count - 1
            else:
                self.outputs.append(frame.text)
            clarification = isinstance(frame, StopClarificationSpeakFrame)
            context_id = (
                frame.prompt_context_id
                if isinstance(frame, (StopClarificationSpeakFrame, ReadbackSpeakFrame))
                else str(uuid.uuid4())
            )
            await self.push_frame(
                TTSStartedFrame(
                    context_id=context_id,
                    append_to_context=frame.append_to_context,
                ),
                direction,
            )
            tts_text = TTSTextFrame(frame.text, text_type=TextType.SENTENCE)
            tts_text.includes_inter_frame_spaces = True
            tts_text.append_to_context = frame.append_to_context
            tts_text.context_id = context_id
            await self.push_frame(tts_text, direction)
            stopped = (
                StopClarificationCompletedFrame if clarification else TTSStoppedFrame
            )
            await self.push_frame(stopped(context_id=context_id), direction)
            if frame.append_to_context:
                await self.push_frame(LLMAssistantPushAggregationFrame(), direction)
            return

        await self.push_frame(frame, direction)


class _TextTranscriptHandler:
    def __init__(self, output: TextOutputAdapter):
        self._output = output

    async def save_assistant_tts(self, content: str) -> None:
        self._output.record_spoken_text(content)


@dataclass(frozen=True)
class TextTurnResult:
    user_text: str
    assistant_text: tuple[str, ...]
    state: dict[str, Any]
    current_node: str | None
    error: str | None = None


class _TextFlowManager(StateContextFlowManager):
    def __init__(
        self,
        *,
        node_set_event: asyncio.Event,
        terminal_event: asyncio.Event,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._node_set_event = node_set_event
        self._terminal_event = terminal_event
        self.node_set_count = 0

    async def _set_node(
        self, node_id: str, node_config: NodeConfig, *, via: str | None = None
    ) -> None:
        await super()._set_node(node_id, node_config, via=via)
        self.node_set_count += 1
        self._node_set_event.set()
        terminal_actions = [
            *node_config.get("pre_actions", []),
            *node_config.get("post_actions", []),
        ]
        if any(action.get("type") == "end_conversation" for action in terminal_actions):
            self._terminal_event.set()


class TextSession:
    """Run the real intake flow without STT, TTS, or transport."""

    def __init__(
        self,
        *,
        llm: LLMService,
        node_dependencies: NodeDependencies | None = None,
        initial_node: NodeConfig | None = None,
        call_id: str = "text-session",
        caller_phone_number: str = "",
        flush_timeout_secs: float = 10.0,
    ):
        self.llm = llm
        self._node_dependencies = node_dependencies
        self._initial_node = initial_node
        self._call_id = call_id
        self._caller_phone_number = caller_phone_number
        self._flush_timeout_secs = flush_timeout_secs
        self._started = False
        self._finished = False
        self._response_error: str | None = None
        self._closed = False
        self._runner_task: asyncio.Task | None = None
        self._assistant_response = asyncio.Event()
        self._function_call_started = asyncio.Event()
        self._node_set_event = asyncio.Event()
        self._terminal_event = asyncio.Event()
        self._pipeline_started = asyncio.Event()
        self.context_aggregator = build_context_aggregator(
            user_idle_timeout_secs=0,
            external_turn_stop_timeout_secs=0,
        )
        self.output = TextOutputAdapter()
        if stop := getattr(self.llm, "caller_stop", None):
            stop.use_sequential_text(self.context_aggregator.user(), self.output)
        self.pipeline = Pipeline(
            [
                self.context_aggregator.user(),
                self.llm,
                self.output,
                self.context_aggregator.assistant(),
            ]
        )
        self.worker = PipelineWorker(
            self.pipeline,
            params=PipelineParams(enable_metrics=False, enable_usage_metrics=False),
            cancel_on_idle_timeout=False,
        )
        self.runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        self.flow_manager = _TextFlowManager(
            worker=self.worker,
            llm=self.llm,
            context_aggregator=self.context_aggregator,
            global_functions=[caller_ended_conversation, end_conversation],
            node_set_event=self._node_set_event,
            terminal_event=self._terminal_event,
        )
        self.flow_manager.readback_turns.bind_output(self.output)
        flow_context_ready_event = asyncio.Event()
        flow_context_ready_event.set()
        self.flow_manager._flow_context_ready_event = flow_context_ready_event
        cast(Any, self.llm)._flow_context_ready_event = flow_context_ready_event
        recorder = TelemetryRecorder(
            call_id=call_id, provider="text", model=str(llm._settings.model)
        )
        self.flow_manager._telemetry = recorder
        if isinstance(llm, AllLLMService):
            llm._telemetry = recorder
        self.flow_manager._transcript_handler = _TextTranscriptHandler(self.output)
        self.flow_manager.state["call_id"] = call_id
        self.flow_manager.state["phone"] = caller_phone_number
        if node_dependencies is not None:
            self.flow_manager._node_dependencies = node_dependencies

        @self.worker.event_handler("on_pipeline_started")
        async def _on_pipeline_started(worker, frame):
            self._pipeline_started.set()

        @self.worker.event_handler("on_pipeline_finished")
        async def _on_pipeline_finished(worker, frame):
            self._finished = True

        @self.worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(worker, frame):
            self._response_error = frame.error

        @self.context_aggregator.assistant().event_handler("on_assistant_turn_stopped")
        async def _on_assistant_turn_stopped(aggregator, message):
            self._assistant_response.set()

        @self.output.event_handler("on_after_push_frame")
        async def _on_stop_clarification_played(_output, frame):
            if isinstance(frame, StopClarificationCompletedFrame):
                self._assistant_response.set()

        @self.llm.event_handler("on_function_calls_started")
        async def _on_function_calls_started(service, function_calls):
            self._function_call_started.set()

    @property
    def assistant_transcript(self) -> tuple[str, ...]:
        """All emitted text, including an unfinished streamed response."""
        return self.output.transcript

    @property
    def uncommitted_assistant_text(self) -> str:
        """Diagnostic model text withheld from the caller until stream validation."""
        return getattr(self.llm, "uncommitted_response_text", "") or getattr(
            self.llm, "rejected_response_text", ""
        )

    @property
    def finished(self) -> bool:
        return self._finished or self.output.finished or self._terminal_event.is_set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def start(self) -> TextTurnResult:
        if self._closed:
            raise RuntimeError("TextSession is closed")
        if self._started:
            raise RuntimeError("TextSession is already started")

        await self.runner.add_workers(self.worker)
        self._runner_task = asyncio.create_task(self.runner.run(auto_end=False))
        try:
            await asyncio.wait_for(
                self._pipeline_started.wait(), timeout=self._flush_timeout_secs
            )
            initial_node = self._initial_node or node_start()
            await self.flow_manager.initialize(initial_node)
            self._node_set_event.clear()
            if self._terminal_event.is_set():
                await self._wait_for_end()
            elif initial_node.get("respond_immediately", True):
                await asyncio.wait_for(
                    self._assistant_response.wait(), timeout=self._flush_timeout_secs
                )
                await self._flush()
        except BaseException:
            await self.close()
            raise

        self._started = True
        return TextTurnResult(
            user_text="",
            assistant_text=tuple(self.output.outputs),
            state=copy.deepcopy(self.flow_manager.state),
            current_node=self.flow_manager.current_node,
            error=self._response_error,
        )

    async def send_user_turn(self, text: str) -> TextTurnResult:
        if not self._started or self._closed:
            raise RuntimeError("TextSession must be started and open")

        output_start = len(self.output.outputs)
        if isinstance(self.llm, AllLLMService):
            self.llm.reset_response_diagnostics()
        self._response_error = None
        self._assistant_response.clear()
        self._function_call_started.clear()
        self._node_set_event.clear()
        timestamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        await self.worker.queue_frames(
            [
                UserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=text,
                    user_id="text-test-caller",
                    timestamp=timestamp,
                    finalized=True,
                ),
                UserStoppedSpeakingFrame(),
            ]
        )
        await asyncio.wait_for(
            self._assistant_response.wait(), timeout=self._flush_timeout_secs
        )
        await self._flush()
        return TextTurnResult(
            user_text=text,
            assistant_text=tuple(self.output.outputs[output_start:]),
            state=copy.deepcopy(self.flow_manager.state),
            current_node=self.flow_manager.current_node,
            error=self._response_error,
        )

    async def _wait_flush_or_terminal(self) -> bool | None:
        flush_task = asyncio.create_task(
            self.worker.flush_pipeline(timeout=self._flush_timeout_secs)
        )
        terminal_task = asyncio.create_task(self._terminal_event.wait())
        try:
            done, pending = await asyncio.wait(
                {flush_task, terminal_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if terminal_task in done or self._terminal_event.is_set():
                return None
            return flush_task.result()
        except BaseException:
            flush_task.cancel()
            terminal_task.cancel()
            await asyncio.gather(flush_task, terminal_task, return_exceptions=True)
            raise

    async def _wait_for_end(self) -> None:
        # A flush probe can be stranded if EndFrame finishes the worker first.
        await asyncio.wait_for(
            self.output.end_received.wait(), self._flush_timeout_secs
        )

    async def _flush(self) -> None:
        if (
            self.flow_manager.current_node == CALLER_ENDED_NODE
            or self._terminal_event.is_set()
        ):
            await self._wait_for_end()
            return
        previous_signature: tuple | None = None
        stable_polls = 0
        max_polls = max(20, int(self._flush_timeout_secs / 0.01))
        for _ in range(max_polls):
            if self.finished:
                if self._terminal_event.is_set():
                    await self._wait_for_end()
                return
            flushed = await self._wait_flush_or_terminal()
            if flushed is None:
                await self._wait_for_end()
                return
            if not flushed:
                if self.finished:
                    return
                raise TimeoutError("TextSession pipeline did not drain")

            await asyncio.sleep(0)
            signature = (
                self.flow_manager.current_node,
                self.flow_manager.node_set_count,
                len(self.output.outputs),
                self.finished,
                self.context_aggregator.assistant().has_function_calls_in_progress,
                bool(getattr(self.llm, "_function_call_tasks", {})),
                bool(getattr(self.flow_manager, "_pending_transition", None)),
                self.output.responses_in_progress > 0,
            )
            if signature == previous_signature and not any(signature[4:]):
                stable_polls += 1
                if stable_polls >= 2:
                    return
            else:
                previous_signature = signature
                stable_polls = 0
            await asyncio.sleep(0.01)

        raise TimeoutError("TextSession pipeline did not reach a stable state")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._runner_task is not None:
            await self.runner.cancel(reason="text session closed")
            try:
                await asyncio.wait_for(
                    self._runner_task, timeout=self._flush_timeout_secs
                )
            except (asyncio.CancelledError, TimeoutError):
                if not self._runner_task.done():
                    self._runner_task.cancel()
                await asyncio.gather(self._runner_task, return_exceptions=True)
