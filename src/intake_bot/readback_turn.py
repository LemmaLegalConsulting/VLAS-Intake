"""Attribute a readback reply using Pipecat's observed turns, not wall clocks."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

from pipecat.flows import ActionConfig
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM

if TYPE_CHECKING:
    from intake_bot.caller_stop import CallerStopTurn


@dataclass
class ReadbackSpeakFrame(TTSSpeakFrame):
    @property
    def prompt_context_id(self) -> str:
        return f"readback-{self.id}"


READBACK_ACTION = "readback_say"


def readback_action(text: str) -> ActionConfig:
    return {"type": READBACK_ACTION, "text": text}


def _normalized_spacing(text: str) -> str:
    return " ".join(text.split())


def quote_in_reply(quote: object, reply: str) -> bool:
    if not isinstance(quote, str) or not (
        evidence := _normalized_spacing(quote).casefold()
    ):
        return False
    return evidence in _normalized_spacing(reply).casefold()


@dataclass
class _Readback:
    frame: ReadbackSpeakFrame
    node: str
    offered: bool = True
    rendered: Fraction = Fraction(0)
    sent: Fraction = Fraction(0)
    drained: bool = False
    assistant_completed: bool = False


@dataclass(frozen=True)
class CallerReply:
    readback: _Readback | None
    source: object
    text: str

    def confirms(self, prompt: str, quote: object) -> bool:
        return (
            self.readback is not None
            and self.readback.frame.text == prompt
            and quote_in_reply(quote, self.text)
        )


# Inference and tool execution run in different tasks. Keep the reply from the
# inference frame, not the latest (mutable) LLMContext at dispatch time.
caller_inference_reply: ContextVar[CallerReply | None] = ContextVar(
    "caller_inference_reply", default=None
)


def inference_reply(frame: LLMContextFrame) -> CallerReply | None:
    return getattr(frame, "_intake_caller_reply", None)


@contextmanager
def protected_caller_reply(
    frame: LLMContextFrame, caller_stop: CallerStopTurn
) -> Generator[None, None, None]:
    """Expose this frame's caller reply to tool handlers and hold the stop decision."""
    token = caller_inference_reply.set(inference_reply(frame))
    try:
        caller_stop.protect(frame)
        yield
    finally:
        caller_inference_reply.reset(token)


class ReadbackTurns:
    def __init__(self) -> None:
        self._current: _Readback | None = None
        self._answering: _Readback | None = None
        self._reply: CallerReply | None = None
        self._last_user_start: int | None = None
        self._calls: dict[tuple[str, int], CallerReply] = {}
        self._output_context: str | None = None
        self._assistant_context: str | None = None

    def reset(self) -> None:
        self._current = self._answering = self._reply = None
        self._calls.clear()

    def issue(self, node: str, text: str) -> ReadbackSpeakFrame:
        self.reset()
        frame = ReadbackSpeakFrame(text)
        self._current = _Readback(frame, node)
        return frame

    def remember_calls(
        self, calls: list[FunctionCallFromLLM], names: set[str] | frozenset[str]
    ) -> None:
        reply = caller_inference_reply.get()
        if reply is not None and reply is self._reply:
            for call in calls:
                if call.function_name in names:
                    # Pipecat passes the same argument mapping to the handler;
                    # a provider ID can be reused on another turn.
                    self._calls[call.tool_call_id, id(call.arguments)] = reply

    def take_call(
        self, call_id: str, arguments: object, node: str | None
    ) -> CallerReply | None:
        reply = self._calls.pop((call_id, id(arguments)), None)
        if reply is not None and reply.readback is None:
            return reply
        return self.current_readback_reply(reply, node)

    def current_readback_reply(
        self,
        reply: CallerReply | None,
        node: str | None,
        *,
        held_for_stop: bool = False,
    ) -> CallerReply | None:
        if (
            reply is not None
            and reply.readback is not None
            and (reply is self._reply or held_for_stop)
            and reply.readback is self._current
            and reply.readback.node == node
        ):
            return reply
        return None

    def pending_prompt(self, node: str | None) -> str | None:
        if self._current is not None and self._current.node == node:
            return self._current.frame.text
        return None

    def _start_user(self, frame: UserStartedSpeakingFrame) -> None:
        start = min(frame.id, frame.broadcast_sibling_id or frame.id)
        if start == self._last_user_start:
            return
        self._last_user_start = start
        self._calls.clear()
        self._reply = self._answering = None
        if current := self._current:
            if current.offered and current.drained and current.assistant_completed:
                self._answering = current
            # Even a blank or interrupted next turn consumes the offer.
            current.offered = False

    def _stamp_inference(self, frame: LLMContextFrame) -> None:
        if (reply := self._reply) is None or frame.speculation:
            return
        if any(message is reply.source for message in frame.context.get_messages()):
            cast(Any, frame)._intake_caller_reply = reply

    def bind_context(self, user: LLMUserAggregator, assistant: FrameProcessor) -> None:
        # These frame hooks run inline (sync=True in Pipecat); turn-event
        # subscribers run later and their callback arrival is not a boundary.
        @user.event_handler("on_before_push_frame")
        async def observe_user(_processor, frame: Frame) -> None:
            if isinstance(frame, UserStartedSpeakingFrame):
                self._start_user(frame)
            elif isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
                messages = user.context.get_messages()
                source = messages[-1] if messages else None
                if (
                    frame.text.strip()
                    and isinstance(source, dict)
                    and source.get("role") == "user"
                    # The broadcast pushes both siblings through this hook.
                    and (self._reply is None or source is not self._reply.source)
                ):
                    self._reply = CallerReply(self._answering, source, frame.text)
                self._answering = None
            elif isinstance(frame, LLMContextFrame):
                self._stamp_inference(frame)
            elif isinstance(frame, InterruptionFrame) and (current := self._current):
                current.offered = False

        @assistant.event_handler("on_before_process_frame")
        async def observe_assistant_context(_processor, frame: Frame) -> None:
            if isinstance(frame, TTSStartedFrame):
                self._assistant_context = frame.context_id
            elif isinstance(frame, InterruptionFrame) and (current := self._current):
                current.offered = False

        @assistant.event_handler("on_before_push_frame")
        async def observe_assistant_turn(_processor, frame: Frame) -> None:
            if isinstance(frame, LLMContextFrame):
                self._stamp_inference(frame)
            elif isinstance(frame, LLMContextAssistantTurnFrame) and (
                current := self._current
            ):
                if (
                    self._assistant_context == current.frame.prompt_context_id
                    and _normalized_spacing(frame.text)
                    == _normalized_spacing(current.frame.text)
                ):
                    current.assistant_completed = True
                elif current.assistant_completed:
                    current.offered = False

    def bind_output(
        self, output: FrameProcessor, *, tts: FrameProcessor | None = None
    ) -> None:
        # Flux sends TTSStoppedFrame on SpeechMetadata, not on Flushed. The
        # transport's MediaSender forwards stop after flushing its audio queue,
        # but it can drop failed writes and re-chunks audio without context IDs.
        # Compare rendered vs accepted audio in that run before trusting stop.
        if tts is not None:

            @tts.event_handler("on_before_push_frame")
            async def observe_rendered(_processor, frame: Frame) -> None:
                if (
                    isinstance(frame, TTSAudioRawFrame)
                    and (current := self._current)
                    and frame.context_id == current.frame.prompt_context_id
                ):
                    current.rendered += Fraction(
                        len(frame.audio), 2 * frame.num_channels * frame.sample_rate
                    )

        @output.event_handler("on_before_push_frame")
        async def observe_delivery(_processor, frame: Frame) -> None:
            current = self._current
            if isinstance(frame, TTSStartedFrame):
                self._output_context = frame.context_id
                if current and current.drained:
                    current.offered = False
            elif (
                isinstance(frame, TTSAudioRawFrame)
                and current
                and (self._output_context == current.frame.prompt_context_id)
            ):
                current.sent += Fraction(
                    len(frame.audio), 2 * frame.num_channels * frame.sample_rate
                )
            elif isinstance(frame, TTSStoppedFrame):
                self._output_context = None
                if current and frame.context_id == current.frame.prompt_context_id:
                    current.drained = tts is None or (
                        current.rendered > 0 and current.sent >= current.rendered
                    )
            elif isinstance(frame, InterruptionFrame) and current:
                current.offered = False
