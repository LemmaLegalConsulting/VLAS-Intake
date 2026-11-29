import asyncio
from contextlib import asynccontextmanager

import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from intake_bot.services.flux_tts import (
    IntakeFluxTTSService,
    OpeningSpeakFrame,
    SelectFluxVoiceFrame,
    VoiceSpeakFrame,
)

ENGLISH = "flux-alexis-en"
SPANISH = "flux-carmen-es"


class FakeFluxTTS(IntakeFluxTTSService):
    def __init__(self):
        super().__init__(api_key="test", settings=self.Settings(voice=ENGLISH))
        self.connected = False
        self.connections = []
        self.spoken = []
        self.spanish_connect_started = asyncio.Event()
        self.allow_spanish_connect = asyncio.Event()
        self.allow_spanish_connect.set()
        self.reject_spanish = False
        self.usable_when_spanish_rejected = None
        self.english_connect_started = asyncio.Event()
        self.allow_english_connect = asyncio.Event()
        self.allow_english_connect.set()

    async def _connect(self):
        voice = self._settings.voice
        if voice == SPANISH:
            self.spanish_connect_started.set()
            await self.allow_spanish_connect.wait()
        elif voice == ENGLISH:
            self.english_connect_started.set()
            await self.allow_english_connect.wait()
        self.connections.append(voice)
        self.connected = voice != SPANISH or not self.reject_spanish
        if not self.connected:
            await self.push_error_frame(
                ErrorFrame(
                    error="Flux refused the voice",
                    exception=InvalidStatus(Response(403, "Forbidden", Headers())),
                )
            )
            self.usable_when_spanish_rejected = self.is_usable

    async def _disconnect(self):
        self.connected = False

    def _transport_is_active(self):
        return self.connected

    async def _transport_send_json(self, message):
        if message["type"] == "Speak":
            self.spoken.append((self._settings.voice, message["text"]))
        elif message["type"] == "Flush":
            await self._handle_audio(bytes(320))
            await self._handle_message({"type": "SpeechMetadata"})


@asynccontextmanager
async def flux_pipeline(tts, output=None):
    worker = PipelineWorker(Pipeline([tts]), idle_timeout_secs=None)
    started = asyncio.Event()
    stopped = asyncio.Queue()
    worker.add_reached_downstream_filter((TTSStoppedFrame, TTSAudioRawFrame, EndFrame))

    @worker.event_handler("on_pipeline_started")
    async def mark_started(_worker, _frame):
        started.set()

    @worker.event_handler("on_frame_reached_downstream")
    async def collect_stopped(_worker, frame):
        if isinstance(frame, TTSStoppedFrame):
            stopped.put_nowait(frame.context_id)
        elif output is not None:
            output.put_nowait(frame)

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run(auto_end=False))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        yield worker, stopped
    finally:
        await runner.cancel()
        await asyncio.wait_for(run, timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [ENGLISH, SPANISH])
async def test_bilingual_opening_then_selected_voice(selected):
    tts = FakeFluxTTS()
    async with flux_pipeline(tts) as (worker, stopped):
        for voice, text in [
            (ENGLISH, "English or Spanish?"),
            (SPANISH, "¿Inglés o español?"),
        ]:
            prompt = OpeningSpeakFrame(text=text, voice=voice)
            await worker.queue_frame(prompt)
            assert (
                await asyncio.wait_for(stopped.get(), timeout=2)
                == prompt.prompt_context_id
            )

        ready = asyncio.get_running_loop().create_future()
        await worker.queue_frame(
            SelectFluxVoiceFrame(delta=tts.Settings(voice=selected), ready=ready)
        )
        assert await asyncio.wait_for(ready, timeout=2)
        await worker.queue_frame(TTSSpeakFrame("First intake question"))
        await asyncio.wait_for(stopped.get(), timeout=2)

    assert tts.spoken == [
        (ENGLISH, "English or Spanish?"),
        (SPANISH, "¿Inglés o español?"),
        (selected, "First intake question"),
    ]
    assert tts.connections == (
        [ENGLISH, SPANISH, ENGLISH] if selected == ENGLISH else [ENGLISH, SPANISH]
    )


@pytest.mark.asyncio
async def test_retry_after_spanish_preview_uses_default_voice():
    tts = FakeFluxTTS()
    async with flux_pipeline(tts) as (worker, stopped):
        await worker.queue_frame(
            OpeningSpeakFrame(text="¿Inglés o español?", voice=SPANISH)
        )
        await asyncio.wait_for(stopped.get(), timeout=2)
        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Please say English or Spanish."),
                LLMFullResponseEndFrame(),
            ]
        )
        await asyncio.wait_for(stopped.get(), timeout=2)
        await worker.queue_frame(TTSSpeakFrame("Goodbye."))
        await asyncio.wait_for(stopped.get(), timeout=2)
    assert tts.spoken == [
        (SPANISH, "¿Inglés o español?"),
        (ENGLISH, "Please say English or Spanish."),
        (ENGLISH, "Goodbye."),
    ]


@pytest.mark.asyncio
async def test_failed_spanish_selection_restores_working_voice():
    tts = FakeFluxTTS()
    tts.reject_spanish = True
    async with flux_pipeline(tts) as (worker, stopped):
        ready = asyncio.get_running_loop().create_future()
        await worker.queue_frame(
            SelectFluxVoiceFrame(delta=tts.Settings(voice=SPANISH), ready=ready)
        )
        assert not await asyncio.wait_for(ready, timeout=2)
        await worker.queue_frame(TTSSpeakFrame("I couldn't prepare voice for Spanish."))
        await asyncio.wait_for(stopped.get(), timeout=2)
    assert tts.connections == [ENGLISH, SPANISH, ENGLISH]
    assert tts.spoken == [(ENGLISH, "I couldn't prepare voice for Spanish.")]


@pytest.mark.asyncio
async def test_voice_bound_goodbye_does_not_commit_voice():
    tts = FakeFluxTTS()
    async with flux_pipeline(tts) as (worker, stopped):
        farewell = VoiceSpeakFrame(text="Adiós.", voice=SPANISH)
        farewell.interruptible = False
        await worker.queue_frame(farewell)
        await asyncio.wait_for(stopped.get(), timeout=2)
        await worker.queue_frame(TTSSpeakFrame("English default."))
        await asyncio.wait_for(stopped.get(), timeout=2)
    assert tts.spoken == [(SPANISH, "Adiós."), (ENGLISH, "English default.")]


@pytest.mark.asyncio
async def test_permanently_rejected_preview_restores_english_for_goodbye():
    tts = FakeFluxTTS()
    tts.reject_spanish = True
    finished = asyncio.get_running_loop().create_future()
    async with flux_pipeline(tts) as (worker, stopped):
        await worker.queue_frame(
            OpeningSpeakFrame(
                text="¿Inglés o español?", voice=SPANISH, finished=finished
            )
        )
        assert not await asyncio.wait_for(finished, timeout=2)
        assert tts.usable_when_spanish_rejected is False
        assert tts.is_usable
        await worker.queue_frame(TTSSpeakFrame("Goodbye."))
        await asyncio.wait_for(stopped.get(), timeout=2)
    assert tts.spoken == [(ENGLISH, "Goodbye.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("llm_retry", [False, True])
async def test_voice_handshake_slower_than_audio_idle_timeout_keeps_speech(llm_retry):
    tts = FakeFluxTTS()
    tts._stop_frame_timeout_s = 0.03
    output = asyncio.Queue()
    async with flux_pipeline(tts, output) as (worker, stopped):
        await worker.queue_frame(
            OpeningSpeakFrame(text="¿Inglés o español?", voice=SPANISH)
        )
        await asyncio.wait_for(stopped.get(), timeout=2)
        assert isinstance(output.get_nowait(), TTSAudioRawFrame)
        tts.allow_english_connect.clear()
        tts.english_connect_started.clear()
        if llm_retry:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame("Please say English or Spanish."),
                    LLMFullResponseEndFrame(),
                ]
            )
        else:
            farewell = TTSSpeakFrame("Goodbye.")
            farewell.interruptible = False
            await worker.queue_frame(farewell)
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(tts.english_connect_started.wait(), timeout=2)
        await asyncio.sleep(tts._stop_frame_timeout_s * 3)
        tts.allow_english_connect.set()
        assert isinstance(
            await asyncio.wait_for(output.get(), timeout=2), TTSAudioRawFrame
        )
        assert isinstance(await asyncio.wait_for(output.get(), timeout=2), EndFrame)


@pytest.mark.asyncio
async def test_answer_during_reconnect_skips_spanish_line():
    tts = FakeFluxTTS()
    tts.allow_spanish_connect.clear()
    answered = asyncio.Event()
    finished = asyncio.get_running_loop().create_future()
    async with flux_pipeline(tts) as (worker, _):
        await worker.queue_frame(
            OpeningSpeakFrame(
                text="¿Inglés o español?",
                voice=SPANISH,
                is_current=lambda: not answered.is_set(),
                finished=finished,
            )
        )
        await asyncio.wait_for(tts.spanish_connect_started.wait(), timeout=2)
        answered.set()
        tts.allow_spanish_connect.set()
        assert not await asyncio.wait_for(finished, timeout=2)

    assert tts.spoken == []
