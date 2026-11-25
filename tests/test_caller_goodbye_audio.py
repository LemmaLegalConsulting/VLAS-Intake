"""Offline audio-frame path for the caller-ended goodbye (no provider or transport I/O)."""

import asyncio

import pytest
from pipecat.frames.frames import (
    InterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from intake_bot.bot import (
    AllLLMService,
    StateContextFlowManager,
    build_context_aggregator,
)
from intake_bot.nodes.nodes import node_record_phone_type
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import spoken


@pytest.mark.asyncio
async def test_caller_goodbye_audio_drains_before_end_even_if_interrupted():
    entered = asyncio.Event()
    synth_started = asyncio.Event()
    downstream_interrupt = asyncio.Event()
    release_synthesis = asyncio.Event()
    playback_started = asyncio.Event()
    release_playback = asyncio.Event()
    llm_interrupted = asyncio.Event()
    later_turn = InterruptionFrame()
    releases = []
    rate = 8000
    # Two 20 ms chunks: the real output adapter must preserve both.
    chunk = b"\xff\x7f" * 160

    class OfflineTTS(TTSService):
        async def run_tts(self, text, context_id):
            if text.strip() == "Goodbye.":
                synth_started.set()
                await release_synthesis.wait()
            yield TTSAudioRawFrame(chunk * 2, rate, 1, context_id=context_id)
            yield TTSStoppedFrame(context_id=context_id)

    class RecordingOutput(BaseOutputTransport):
        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def write_audio_frame(self, frame):
            if not frame.interruptible:
                playback_started.set()
                await release_playback.wait()
            if any(frame.audio):  # The output transport can append shutdown silence.
                releases.append(("audio", frame.interruptible, frame.audio))
            return True

        async def stop(self, frame):
            await super().stop(frame)
            releases.append(("end", frame.interruptible))

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    tts = OfflineTTS(sample_rate=rate, push_start_frame=True)
    output = RecordingOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
    context = build_context_aggregator(
        user_idle_timeout_secs=0, external_turn_stop_timeout_secs=0
    )
    worker = PipelineWorker(
        Pipeline([context.user(), llm, tts, output, context.assistant()]),
        params=PipelineParams(audio_out_sample_rate=rate),
        cancel_on_idle_timeout=False,
    )
    flow = StateContextFlowManager(worker=worker, llm=llm, context_aggregator=context)
    initial_spoken = asyncio.Event()
    goodbye_speak_flags = []
    seen_interruptions = set()

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        entered.set()

    @context.assistant().event_handler("on_assistant_turn_stopped")
    async def spoken_turn(_aggregator, _message):
        initial_spoken.set()

    @llm.event_handler("on_after_process_frame")
    async def process_interruption(_processor, frame):
        if frame is later_turn:
            llm_interrupted.set()

    @tts.event_handler("on_before_process_frame")
    async def synth_frame(_processor, frame):
        if isinstance(frame, TTSSpeakFrame) and frame.text == "Goodbye.":
            goodbye_speak_flags.append(frame.interruptible)

    @output.event_handler("on_after_process_frame")
    async def output_frame(_processor, frame):
        if isinstance(frame, InterruptionFrame):
            seen_interruptions.add(frame.id)
            downstream_interrupt.set()

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    async with replay_client(spoken("Is this a cell or home phone?")) as (api, _):
        llm._client = api
        task = asyncio.create_task(runner.run())
        try:
            async with asyncio.timeout(3):
                await entered.wait()
                await flow.initialize(node_record_phone_type())
                await initial_spoken.wait()
                await worker.queue_frames(
                    [
                        UserStartedSpeakingFrame(),
                        TranscriptionFrame(
                            text="Please hang up.",
                            user_id="test",
                            timestamp="",
                            finalized=True,
                        ),
                        UserStoppedSpeakingFrame(),
                    ]
                )
                await synth_started.wait()
                await llm.queue_frame(later_turn, FrameDirection.DOWNSTREAM)
                await llm_interrupted.wait()
                # An interruption that reaches synthesis must not cancel the
                # request or strip its audio frames before the output drains.
                downstream_interrupt.clear()
                await tts.queue_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                await downstream_interrupt.wait()
                release_synthesis.set()
                await playback_started.wait()
                downstream_interrupt.clear()
                await output.queue_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                await downstream_interrupt.wait()
                release_playback.set()
                await asyncio.shield(task)
        finally:
            release_synthesis.set()
            release_playback.set()
            if not task.done():
                await runner.cancel(reason="audio regression cleanup")
                await asyncio.wait_for(task, 3)

    assert later_turn.id not in seen_interruptions
    assert goodbye_speak_flags == [False]
    assert releases[-3:] == [
        ("audio", False, chunk),
        ("audio", False, chunk),
        ("end", False),
    ]
    assert flow.state["intake_end_reason"] == "caller_ended"
