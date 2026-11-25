import asyncio
from contextlib import asynccontextmanager

import pytest
from pipecat.frames.frames import TTSSpeakFrame, TTSStoppedFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner

from intake_bot.services.flux_tts import (
    IntakeFluxTTSService,
    OpeningSpeakFrame,
    SelectFluxVoiceFrame,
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

    async def _connect(self):
        voice = self._settings.voice
        if voice == SPANISH:
            self.spanish_connect_started.set()
            await self.allow_spanish_connect.wait()
        self.connections.append(voice)
        self.connected = True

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
async def flux_pipeline(tts):
    worker = PipelineWorker(Pipeline([tts]), idle_timeout_secs=None)
    started = asyncio.Event()
    stopped = asyncio.Queue()
    worker.add_reached_downstream_filter((TTSStoppedFrame,))

    @worker.event_handler("on_pipeline_started")
    async def mark_started(_worker, _frame):
        started.set()

    @worker.event_handler("on_frame_reached_downstream")
    async def collect_stopped(_worker, frame):
        stopped.put_nowait(frame.context_id)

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
