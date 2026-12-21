"""Offline audio-frame path for the caller-ended goodbye (no provider or transport I/O)."""

import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    ProposedUserStartedSpeakingFrame,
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
from intake_bot.call_audio import NodeTransitionMuteStrategy
from intake_bot.caller_stop import StopClarificationSpeakFrame
from intake_bot.nodes import nodes as nodes_module
from intake_bot.nodes.nodes import (
    node_record_address,
    node_record_domestic_violence,
    node_record_language,
    node_record_phone_type,
)
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
)
from tests.fixtures.tool_stream import chunk, replay_client
from tests.test_all_llm_income_transitions import spoken
from tests.test_flux_tts import ENGLISH, SPANISH, FakeFluxTTS


class OfflineAudioOutput(BaseOutputTransport):
    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame):
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delivery", "language", "second_reply"),
    [
        ("interrupted", "English", "Yes."),
        ("late_stt", "English", "No."),
        ("partial", "Spanish", None),
    ],
)
async def test_audio_clarification_requires_explicit_stop_regardless_of_delivery(
    delivery, language, second_reply
):
    spanish = language == "Spanish"
    ready = asyncio.Event()
    opening_finished = asyncio.Event()
    first_prompt_chunk_sent = asyncio.Event()
    second_chunk_blocked = asyncio.Event()
    prompt_interrupted = asyncio.Event()
    release_chunk = asyncio.Event()
    first_prompt_stopped = asyncio.Event()
    retry_stopped = asyncio.Event()
    intake_resumed = asyncio.Event()
    input_arrived = asyncio.Event()
    rejected_audio = asyncio.Event()
    prompt = (
        'Para terminar la llamada, diga "Cuelgue, por favor". Para continuar, diga "No".'
        if spanish
        else 'To end the call, say "Please hang up." To keep going, say "No."'
    )
    question = "¿Es un número celular?" if spanish else "Is this a mobile phone?"
    yes = "Sí." if spanish else "Yes."
    rate = 8000

    class OfflineFlux(FakeFluxTTS):
        async def _handle_tts_speak(self, frame):
            if isinstance(frame, StopClarificationSpeakFrame):
                output.prompt_seq += 1
                assert frame.text == prompt
            output.scripted_text = frame.text
            await super()._handle_tts_speak(frame)

        async def _transport_send_json(self, message):
            if message["type"] == "Flush":
                await self._handle_audio(b"\xff\x7f" * 1920)
                await self._handle_message({"type": "SpeechMetadata"})
            else:
                await super()._transport_send_json(message)

    class PausedOutput(OfflineAudioOutput):
        prompt_seq = 0
        scripted_text = ""

        async def write_audio_frame(self, frame):
            if self.prompt_seq == 1 and not first_prompt_chunk_sent.is_set():
                first_prompt_chunk_sent.set()
            elif self.prompt_seq == 1:
                if delivery == "partial":
                    rejected_audio.set()
                    return False
                second_chunk_blocked.set()
                await release_chunk.wait()
            return True

    tts = OfflineFlux()
    output = PausedOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
    llm = ScriptedLLMService([ScriptedLLMResponse(text=question)])
    context = build_context_aggregator(
        user_idle_timeout_secs=0, external_turn_stop_timeout_secs=0
    )
    worker = PipelineWorker(
        Pipeline([context.user(), llm, tts, output, context.assistant()]),
        params=PipelineParams(audio_out_sample_rate=rate),
        cancel_on_idle_timeout=False,
    )
    flow = StateContextFlowManager(worker=worker, llm=llm, context_aggregator=context)

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        ready.set()

    @output.event_handler("on_before_push_frame")
    async def track_output(_processor, frame):
        if isinstance(frame, TTSStoppedFrame):
            if output.prompt_seq == 0:
                opening_finished.set()
            elif output.scripted_text == prompt and output.prompt_seq == 1:
                first_prompt_stopped.set()
            elif output.scripted_text == prompt and output.prompt_seq == 2:
                retry_stopped.set()
            elif output.prompt_seq == 2 and output.scripted_text == question:
                intake_resumed.set()

    @context.user().event_handler("on_before_process_frame")
    async def track_input(_processor, frame):
        if isinstance(frame, InputAudioRawFrame):
            input_arrived.set()

    @output.event_handler("on_after_process_frame")
    async def mark_prompt_interruption(_processor, frame):
        if isinstance(frame, InterruptionFrame) and output.prompt_seq == 1:
            prompt_interrupted.set()

    async def say(text):
        await worker.queue_frames(
            [
                ProposedUserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=text, user_id="test", timestamp="", finalized=True
                ),
                UserStoppedSpeakingFrame(),
            ]
        )

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            flow.state["language"] = {"language": language}
            await flow.initialize(node_record_phone_type())
            await opening_finished.wait()
            before = dict(flow.state)
            await say(
                "Tal vez debería colgar." if spanish else "Maybe I should hang up."
            )
            await first_prompt_chunk_sent.wait()
            if delivery == "interrupted":
                await second_chunk_blocked.wait()
                assert not first_prompt_stopped.is_set()
                await say(yes)
                await prompt_interrupted.wait()
                release_chunk.set()
            elif delivery == "late_stt":
                await second_chunk_blocked.wait()
                # Physical input precedes output drain; the STT notification
                # and transcript arrive only after the stop marker.
                await worker.queue_frame(InputAudioRawFrame(b"\x01\x00" * 160, rate, 1))
                await input_arrived.wait()
                assert not first_prompt_stopped.is_set()
                release_chunk.set()
                await first_prompt_stopped.wait()
                await say(yes)
            else:
                await rejected_audio.wait()
                await first_prompt_stopped.wait()
                await say(yes)
            await retry_stopped.wait()
            assert not llm.caller_stop.ending
            assert flow.current_node == "record_phone_type"
            assert flow.state == before
            if second_reply is not None:
                # A decline (or another bare yes after a fully drained replay)
                # returns to intake instead of re-asking forever.
                await say(second_reply)
                await intake_resumed.wait()
                assert not llm.caller_stop.ending
                assert flow.state == before
            await say("Cuelgue, por favor." if spanish else "Please hang up.")
            await asyncio.shield(task)
            assert llm.caller_stop.ending
            assert flow.current_node == "caller_ended_conversation"
            assert len(llm.calls) == 1
    finally:
        release_chunk.set()
        if not task.done():
            await runner.cancel(reason="audio regression cleanup")
            await asyncio.wait_for(task, 3)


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

    class RecordingOutput(OfflineAudioOutput):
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


@pytest.mark.asyncio
async def test_language_resume_task_remains_tracked_through_interrupt_and_teardown(
    monkeypatch,
):
    from intake_bot import bot as bot_module

    started = asyncio.Event()
    unwound = asyncio.Event()

    async def blocked_resume(_flow):
        started.set()
        try:
            await asyncio.Future()
        finally:
            unwound.set()

    monkeypatch.setattr(bot_module, "resume_language_selection_audio", blocked_resume)

    flow = bot_module.StateContextFlowManager.__new__(
        bot_module.StateContextFlowManager
    )
    flow._language_resume_tasks = set()
    flow._opening_tts_prompts = {}
    flow._current_node = "record_language"
    flow._state = {}

    assert await flow._resume_scripted_intake_prompt() is True
    await asyncio.wait_for(started.wait(), timeout=2)
    assert len(flow._language_resume_tasks) == 1

    # Interrupting opening TTS cancels the task without dropping its reference
    # so teardown can still await full cancellation unwind.
    flow._interrupt_opening_tts()
    pending = tuple(flow._language_resume_tasks)
    assert len(pending) == 1
    assert pending[0].cancelling() > 0 or pending[0].cancelled()

    await asyncio.gather(*pending, return_exceptions=True)
    assert unwound.is_set()
    assert flow._language_resume_tasks == set()


@pytest.mark.asyncio
async def test_language_resume_task_done_callback_retrieves_unexpected_exception(
    monkeypatch,
):
    from intake_bot import bot as bot_module

    async def failing_resume(_flow):
        raise RuntimeError("tts queue closed")

    monkeypatch.setattr(bot_module, "resume_language_selection_audio", failing_resume)

    flow = bot_module.StateContextFlowManager.__new__(
        bot_module.StateContextFlowManager
    )
    flow._language_resume_tasks = set()
    flow._opening_tts_prompts = {}
    flow._current_node = "record_language"
    flow._state = {}

    assert await flow._resume_scripted_intake_prompt() is True
    pending = tuple(flow._language_resume_tasks)
    assert len(pending) == 1
    results = await asyncio.gather(*pending, return_exceptions=True)
    assert isinstance(results[0], RuntimeError)
    # Give done callback a tick to discard the completed task cleanly.
    await asyncio.sleep(0)
    assert flow._language_resume_tasks == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_in_gap", [False, True])
async def test_node_transition_mute_filters_answers_but_not_explicit_stops(stop_in_gap):
    ready = asyncio.Event()
    dv_spoke = asyncio.Event()
    release_household_audio = asyncio.Event()
    household_speaking = asyncio.Event()
    trailing_processed = asyncio.Event()
    household_answer_arrived = asyncio.Event()
    ended = asyncio.Event()
    bot_utterances = 0
    user_messages: list[str] = []
    audio_after_first_question: list[bool] = []
    rate = 8000

    class GatedFlux(FakeFluxTTS):
        async def _transport_send_json(self, message):
            nonlocal bot_utterances
            if message["type"] == "Flush":
                bot_utterances += 1
                if bot_utterances == 2:
                    await release_household_audio.wait()
                await self._handle_audio(b"\xff\x7f" * 1920)
                await self._handle_message({"type": "SpeechMetadata"})
            else:
                await super()._transport_send_json(message)

    class AudioOutput(OfflineAudioOutput):
        async def write_audio_frame(self, frame):
            if bot_utterances >= 2:
                household_speaking.set()
                if any(frame.audio):
                    audio_after_first_question.append(frame.interruptible)
            return True

    tts = GatedFlux()
    output = AudioOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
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
                text="How many adults and children live in your financial household?"
            ),
            ScriptedLLMResponse(text="Got it, thank you."),
        ]
    )
    transition_mute = NodeTransitionMuteStrategy(llm, llm.caller_stop)
    context = build_context_aggregator(
        user_idle_timeout_secs=0,
        external_turn_stop_timeout_secs=0,
        transition_mute_strategy=transition_mute,
    )
    worker = PipelineWorker(
        Pipeline([context.user(), llm, tts, output, context.assistant()]),
        params=PipelineParams(audio_out_sample_rate=rate),
        cancel_on_idle_timeout=False,
    )
    flow = StateContextFlowManager(worker=worker, llm=llm, context_aggregator=context)
    flow._transition_mute = transition_mute

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        ready.set()

    @worker.event_handler("on_pipeline_finished")
    async def finished(_worker, _frame):
        ended.set()

    @output.event_handler("on_before_push_frame")
    async def track_output(_processor, frame):
        if isinstance(frame, TTSStoppedFrame) and bot_utterances == 1:
            dv_spoke.set()

    @output.event_handler("on_before_process_frame")
    async def track_bot_speaking(_processor, frame):
        if isinstance(frame, BotStartedSpeakingFrame) and bot_utterances >= 2:
            household_speaking.set()

    @context.user().event_handler("on_after_process_frame")
    async def track_trailing_drop(_processor, frame):
        if (
            isinstance(frame, UserStoppedSpeakingFrame)
            and flow.current_node == "record_household_composition"
            and not household_speaking.is_set()
        ):
            trailing_processed.set()

    @context.user().event_handler("on_user_turn_stopped")
    async def track_user_turn(_aggregator, _strategy, message):
        user_messages.append(message.content)
        if message.content == "One other adult.":
            household_answer_arrived.set()

    async def say(text):
        await worker.queue_frames(
            [
                InterruptionFrame(),
                UserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=text, user_id="test", timestamp="", finalized=True
                ),
                UserStoppedSpeakingFrame(),
            ]
        )

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            await flow.initialize(node_record_domestic_violence())
            await dv_spoke.wait()
            await say("No.")
            # Wait until DV transitioned, so transition_mute is armed while
            # household TTS audio is still gated.
            while flow.current_node != "record_household_composition":
                await asyncio.sleep(0.01)
            await say("Yeah.")
            await trailing_processed.wait()
            await asyncio.sleep(0.05)
            assert user_messages == ["No."]

            if stop_in_gap:
                await say("Please hang up.")
                while flow.current_node != "caller_ended_conversation":
                    await asyncio.sleep(0.01)
                release_household_audio.set()
                await ended.wait()
                assert user_messages == ["No."]
                assert flow.state["intake_end_reason"] == "caller_ended"
                assert audio_after_first_question
                assert not any(
                    audio_after_first_question
                )  # Only the protected farewell played.
            else:
                # Once the next node starts speaking, barge-in works immediately.
                release_household_audio.set()
                await household_speaking.wait()
                await say("One other adult.")
                await household_answer_arrived.wait()
                assert user_messages == ["No.", "One other adult."]
    finally:
        await runner.cancel(reason="test finished")
        await task


@pytest.mark.asyncio
async def test_complete_intake_plays_farewell_and_ends_pipeline_without_reply():
    ready = asyncio.Event()
    finished = asyncio.Event()
    spoken_frames: list[tuple[str, bool]] = []
    rate = 8000

    class FarewellFlux(FakeFluxTTS):
        async def _handle_tts_speak(self, frame):
            spoken_frames.append((frame.text, frame.interruptible))
            await super()._handle_tts_speak(frame)

        async def _transport_send_json(self, message):
            if message["type"] == "Flush":
                await self._handle_audio(b"\xff\x7f" * 1920)
                await self._handle_message({"type": "SpeechMetadata"})
            else:
                await super()._transport_send_json(message)

    tts = FarewellFlux()
    output = OfflineAudioOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your mailing address?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="skip_mailing_address", arguments={"reason": "declined"}
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_safe_call",
                    {"answer": "no_contact", "caller_quote": "No contact please."},
                )
            ),
        ]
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

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        ready.set()

    @worker.event_handler("on_pipeline_finished")
    async def on_finished(_worker, _frame):
        finished.set()

    flow.readback_turns.bind_output(output, tts=tts)
    safety_asked = asyncio.Event()

    @context.assistant().event_handler("on_before_push_frame")
    async def track_question(_assistant, frame):
        if (
            isinstance(frame, LLMContextAssistantTurnFrame)
            and "safe for us to call" in frame.text
        ):
            safety_asked.set()

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            flow.state["language"] = {"language": "English"}
            await flow.initialize(node_record_address())
            await worker.queue_frames(
                [
                    UserStartedSpeakingFrame(),
                    TranscriptionFrame(
                        text="I decline to give my address.",
                        user_id="test",
                        timestamp="",
                        finalized=True,
                    ),
                    UserStoppedSpeakingFrame(),
                ]
            )
            await safety_asked.wait()
            await worker.queue_frames(
                [
                    UserStartedSpeakingFrame(),
                    TranscriptionFrame(
                        text="No contact please.",
                        user_id="test",
                        timestamp="",
                        finalized=True,
                    ),
                    UserStoppedSpeakingFrame(),
                ]
            )
            await finished.wait()
            await task
    finally:
        if not task.done():
            await runner.cancel(reason="test cleanup")
            await asyncio.gather(task, return_exceptions=True)

    assert len(spoken_frames) == 2
    assert "goodbye" in spoken_frames[-1][0].lower()
    assert spoken_frames[-1][1] is False


@pytest.mark.asyncio
async def test_language_reask_switches_between_english_and_spanish_voices(monkeypatch):
    monkeypatch.setattr(nodes_module, "get_deepgram_tts_voice", lambda: ENGLISH)
    monkeypatch.setattr(nodes_module, "get_deepgram_spanish_tts_voice", lambda: SPANISH)

    ready = asyncio.Event()
    initial_spanish_spoken = asyncio.Event()
    reask_spanish_spoken = asyncio.Event()
    rate = 8000

    class RecordingFlux(FakeFluxTTS):
        async def _transport_send_json(self, message):
            await super()._transport_send_json(message)
            if message["type"] == "Flush":
                spanish_count = sum(1 for voice, _ in self.spoken if voice == SPANISH)
                if spanish_count == 1:
                    initial_spanish_spoken.set()
                elif spanish_count == 2:
                    reask_spanish_spoken.set()

    tts = RecordingFlux()
    output = OfflineAudioOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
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
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")

    async with replay_client(reask) as (api, _requests):
        llm._client = api
        context = build_context_aggregator(
            user_idle_timeout_secs=0, external_turn_stop_timeout_secs=0
        )
        worker = PipelineWorker(
            Pipeline([context.user(), llm, tts, output, context.assistant()]),
            params=PipelineParams(audio_out_sample_rate=rate),
            cancel_on_idle_timeout=False,
        )
        opening_prompts: dict[str, asyncio.Future[bool]] = {}
        flow = StateContextFlowManager(
            worker=worker, llm=llm, context_aggregator=context
        )
        flow._opening_tts_prompts = opening_prompts
        worker.add_reached_downstream_filter((TTSStoppedFrame,))

        @worker.event_handler("on_frame_reached_downstream")
        async def collect_tts_stopped(_worker, frame):
            if (
                isinstance(frame, TTSStoppedFrame)
                and frame.context_id is not None
                and (finished := opening_prompts.get(frame.context_id)) is not None
                and not finished.done()
            ):
                finished.set_result(True)

        @worker.event_handler("on_pipeline_started")
        async def started(_worker, _frame):
            ready.set()

        runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        try:
            async with asyncio.timeout(5):
                await ready.wait()
                await flow.initialize(node_record_language())
                await initial_spanish_spoken.wait()
                await worker.queue_frames(
                    [
                        UserStartedSpeakingFrame(),
                        TranscriptionFrame(
                            text="so much.",
                            user_id="test",
                            timestamp="",
                            finalized=True,
                        ),
                        UserStoppedSpeakingFrame(),
                    ]
                )
                await reask_spanish_spoken.wait()
        finally:
            flow._interrupt_opening_tts()
            for resume in tuple(flow._language_resume_tasks):
                resume.cancel()
            await asyncio.gather(*flow._language_resume_tasks, return_exceptions=True)
            await runner.cancel(reason="test finished")
            await task

    assert tts.spoken == [
        (ENGLISH, "Would you like to continue in English or Spanish?"),
        (SPANISH, "¿Le gustaría continuar en inglés o español?"),
        (ENGLISH, "Would you like to continue in English or Spanish?"),
        (SPANISH, "¿Le gustaría continuar en inglés o español?"),
    ]


@pytest.mark.asyncio
async def test_transition_stop_cancels_in_flight_llm_request():
    ready = asyncio.Event()
    dv_spoke = asyncio.Event()
    in_flight_started = asyncio.Event()
    in_flight_cancelled = asyncio.Event()
    ended = asyncio.Event()
    spoken_frames: list[tuple[str, bool]] = []
    rate = 8000

    class BlockingLLM(ScriptedLLMService):
        async def _respond(self, context):
            if len(self.calls) == 2:
                in_flight_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    in_flight_cancelled.set()
                    raise
            await super()._respond(context)

    class RecordingFlux(FakeFluxTTS):
        async def _handle_tts_speak(self, frame):
            spoken_frames.append((frame.text, frame.interruptible))
            await super()._handle_tts_speak(frame)

        async def _transport_send_json(self, message):
            if message["type"] == "Flush":
                await self._handle_audio(b"\xff\x7f" * 1920)
                await self._handle_message({"type": "SpeechMetadata"})
            else:
                await super()._transport_send_json(message)

    tts = RecordingFlux()
    output = OfflineAudioOutput(
        TransportParams(
            audio_out_enabled=True, audio_out_sample_rate=rate, audio_out_10ms_chunks=2
        )
    )
    llm = BlockingLLM(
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
        ]
    )
    transition_mute = NodeTransitionMuteStrategy(llm, llm.caller_stop)
    context = build_context_aggregator(
        user_idle_timeout_secs=0,
        external_turn_stop_timeout_secs=0,
        transition_mute_strategy=transition_mute,
    )
    worker = PipelineWorker(
        Pipeline([context.user(), llm, tts, output, context.assistant()]),
        params=PipelineParams(audio_out_sample_rate=rate),
        cancel_on_idle_timeout=False,
    )
    flow = StateContextFlowManager(worker=worker, llm=llm, context_aggregator=context)
    flow._transition_mute = transition_mute

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        ready.set()

    @worker.event_handler("on_pipeline_finished")
    async def on_finished(_worker, _frame):
        ended.set()

    @output.event_handler("on_before_push_frame")
    async def track_output(_processor, frame):
        if isinstance(frame, TTSStoppedFrame):
            dv_spoke.set()

    async def say(text):
        await worker.queue_frames(
            [
                InterruptionFrame(),
                UserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=text, user_id="test", timestamp="", finalized=True
                ),
                UserStoppedSpeakingFrame(),
            ]
        )

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            await flow.initialize(node_record_domestic_violence())
            await dv_spoke.wait()
            await say("No.")
            await in_flight_started.wait()
            await say("Please hang up.")
            await in_flight_cancelled.wait()
            await ended.wait()
            await task
    finally:
        if not task.done():
            await runner.cancel(reason="test cleanup")
            await asyncio.gather(task, return_exceptions=True)

    assert flow.state["intake_end_reason"] == "caller_ended"
    assert len(spoken_frames) == 1
    assert "goodbye" in spoken_frames[0][0].lower()
    assert spoken_frames[0][1] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delivery",
    ["complete", "queued", "interrupted", "failed_write", "partial_assistant_turn"],
)
async def test_readback_tts_say_requires_full_output_and_assistant_turn_before_user_start(
    delivery,
):
    """Real Pipecat Flux/TTS/output/aggregator path; only provider and audio I/O are faked."""
    from pipecat.frames.frames import TTSTextFrame

    from intake_bot.nodes.nodes import node_record_date_of_birth
    from intake_bot.readback_turn import ReadbackSpeakFrame

    ready = asyncio.Event()
    written = asyncio.Event()
    release = asyncio.Event()
    readback_entered = asyncio.Event()
    readback_turn_finished = asyncio.Event()
    readback_drained = asyncio.Event()
    caller_started = asyncio.Event()
    next_question_finished = asyncio.Event()
    prompt = "April 9, 1986. Is that correct?"
    text = "You have the date I gave you."
    observed: list[str] = []

    readback_count = 0
    reissued_readback_finished = asyncio.Event()

    class ReadbackFlux(FakeFluxTTS):
        async def _handle_tts_speak(self, frame):
            nonlocal readback_count
            if isinstance(frame, ReadbackSpeakFrame):
                readback_count += 1
                output.readback_id = frame.prompt_context_id
                readback_entered.set()
                if delivery == "queued" and readback_count == 1:
                    await release.wait()
            await super()._handle_tts_speak(frame)

        async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
            if (
                delivery == "partial_assistant_turn"
                and readback_count == 1
                and isinstance(frame, TTSTextFrame)
                and frame.context_id == output.readback_id
            ):
                frame.text = frame.raw_text = "April 9, 1986."
            await super().push_frame(frame, direction)

        async def _transport_send_json(self, message):
            if (
                message["type"] == "Flush"
                and output.readback_id
                and (not readback_drained.is_set() or readback_count >= 2)
            ):
                await self._handle_message({"type": "Flushed"})
                await self._handle_audio(b"\xff\x7f" * 960)
                await self._handle_message({"type": "SpeechMetadata"})
            else:
                await super()._transport_send_json(message)

    class ReadbackOutput(OfflineAudioOutput):
        readback_id = None

        async def write_audio_frame(self, frame):
            if self.readback_id and not written.is_set():
                written.set()
                if delivery == "interrupted":
                    await release.wait()
                elif delivery == "failed_write":
                    return False
            return True

    output = ReadbackOutput(
        TransportParams(audio_out_enabled=True, audio_out_sample_rate=8000)
    )
    tts = ReadbackFlux()
    context = build_context_aggregator(
        user_idle_timeout_secs=0, external_turn_stop_timeout_secs=0
    )
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your date of birth?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "propose_date_of_birth", {"date_of_birth": "1986-04-09"}
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth",
                    {"date_of_birth": "1986-04-09", "caller_quote": text},
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth",
                    {"date_of_birth": "1986-04-09", "caller_quote": text},
                )
            ),
            ScriptedLLMResponse(text="Have you used any other names?"),
        ]
    )
    worker = PipelineWorker(
        Pipeline([context.user(), llm, tts, output, context.assistant()]),
        params=PipelineParams(audio_out_sample_rate=8000),
        cancel_on_idle_timeout=False,
    )
    flow = StateContextFlowManager(worker=worker, llm=llm, context_aggregator=context)
    flow.readback_turns.bind_output(output, tts=tts)

    @worker.event_handler("on_pipeline_started")
    async def started(_worker, _frame):
        ready.set()

    @output.event_handler("on_before_push_frame")
    async def track_drain(_output, frame):
        if (
            isinstance(frame, TTSStoppedFrame)
            and frame.context_id == output.readback_id
        ):
            observed.append("output drain")
            readback_drained.set()

    @context.assistant().event_handler("on_before_push_frame")
    async def track_assistant(_assistant, frame):
        if isinstance(frame, LLMContextAssistantTurnFrame):
            if frame.text == prompt or (
                delivery == "partial_assistant_turn"
                and readback_count == 1
                and readback_entered.is_set()
                and not caller_started.is_set()
            ):
                if readback_count >= 2:
                    reissued_readback_finished.set()
                else:
                    observed.append(
                        "full assistant turn"
                        if frame.text == prompt
                        else "partial assistant turn"
                    )
                    readback_turn_finished.set()
            else:
                next_question_finished.set()

    @context.user().event_handler("on_before_push_frame")
    async def track_caller(_user, frame):
        if isinstance(frame, UserStartedSpeakingFrame) and readback_entered.is_set():
            observed.append("user start")
            caller_started.set()

    async def say(content):
        await worker.queue_frames(
            [
                ProposedUserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=content, user_id="test", timestamp="", finalized=True
                ),
                UserStoppedSpeakingFrame(),
            ]
        )

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run(auto_end=False))
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            await flow.initialize(node_record_date_of_birth())
            await next_question_finished.wait()
            next_question_finished.clear()
            await say("April ninth, nineteen eighty-six.")
            await readback_entered.wait()
            if delivery in ("complete", "failed_write", "partial_assistant_turn"):
                await readback_drained.wait()
                await readback_turn_finished.wait()
                if delivery == "partial_assistant_turn":
                    assert "partial assistant turn" in observed
            elif delivery == "interrupted":
                await written.wait()
                assert not readback_drained.is_set()
            else:
                assert not written.is_set()
            await say(text)
            await caller_started.wait()
            release.set()
            if delivery == "complete":
                await next_question_finished.wait()
                assert flow.state["date_of_birth"]["date_of_birth"] == "1986-04-09"
                assert flow.current_node == "record_names"
                assert observed.index("output drain") < observed.index("user start")
                assert observed.index("full assistant turn") < observed.index(
                    "user start"
                )
            else:
                # Rejected commit does not save; app re-issues a fresh readback.
                await reissued_readback_finished.wait()
                assert "date_of_birth" not in flow.state
                assert flow.current_node == "record_date_of_birth"
                assert readback_count == 2
                # Next caller confirmation after the re-issued readback saves cleanly.
                await say(text)
                await next_question_finished.wait()
                assert flow.state["date_of_birth"]["date_of_birth"] == "1986-04-09"
                assert flow.current_node == "record_names"
    finally:
        release.set()
        await runner.cancel()
        await asyncio.wait_for(task, timeout=2)
