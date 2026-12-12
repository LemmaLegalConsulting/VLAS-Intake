"""Exploratory, billable TTS → intake STT probe. Use synthetic text only."""

import argparse
import asyncio
import json
import os

import aiohttp
from dotenv import load_dotenv
from pipecat.frames.frames import EndFrame, InputAudioRawFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner

from intake_bot.bot import _get_flux_settings
from intake_bot.services.flux_stt import FLUX_MULTILINGUAL_MODEL, IntakeFluxSTTService
from intake_bot.utils.ev import (
    ev_is_true,
    get_deepgram_spanish_tts_voice,
    get_deepgram_tts_voice,
    get_ev,
    require_ev,
)


async def probe(text: str, language: str):
    key = require_ev("DEEPGRAM_API_KEY")
    voice = (
        get_deepgram_spanish_tts_voice()
        if language == "es"
        else get_deepgram_tts_voice()
    )
    model = get_ev("DEEPGRAM_STT_MODEL", FLUX_MULTILINGUAL_MODEL)
    if language == "en" and ev_is_true(
        "DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY", default=True
    ):
        model = get_ev("DEEPGRAM_STT_ENGLISH_MODEL", "flux-general-en")
    rate = 8000
    async with (
        aiohttp.ClientSession() as session,
        session.post(
            "https://api.deepgram.com/v2/speak",
            headers={"Authorization": f"Token {key}"},
            params={
                "model": voice,
                "mip_opt_out": "false",
                "encoding": "linear16",
                "sample_rate": str(rate),
                "container": "none",
            },
            json={"text": text},
        ) as response,
    ):
        response.raise_for_status()
        pcm = await response.read()
    # Use the bot's post-language-selection STT, including its confidence
    # filter and distinction between interim and committed frames.
    stt = IntakeFluxSTTService(
        api_key=key,
        mip_opt_out=False,
        settings=IntakeFluxSTTService.Settings(
            model=model,
            language_hints=[Language(language)]
            if model == FLUX_MULTILINGUAL_MODEL
            else None,
            **_get_flux_settings("ws-test-probe"),
        ),
    )
    turns = []

    class Capture(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame) and frame.finalized:
                turns.append(frame.text)
            await self.push_frame(frame, direction)

    worker = PipelineWorker(
        Pipeline([stt, Capture()]),
        params=PipelineParams(audio_in_sample_rate=rate),
        enable_rtvi=False,
    )
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame):
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(runner.run())
        await started.wait()
        # Feed 80 ms PCM frames in real time; trailing silence allows EOT.
        audio = pcm + bytes(rate * 2 * 4)
        for start in range(0, len(audio), 1280):
            await worker.queue_frame(
                InputAudioRawFrame(audio[start : start + 1280], rate, 1)
            )
            await asyncio.sleep(0.08)
        await worker.queue_frame(EndFrame())
    print(
        json.dumps(
            {"text": text, "voice": voice, "model": model, "finalized_turns": turns},
            ensure_ascii=False,
        )
    )
    if not turns:
        raise RuntimeError("No finalized transcription received")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=("en", "es"))
    parser.add_argument("text", help="Fixed synthetic utterance (sent to Deepgram)")
    args = parser.parse_args()
    load_dotenv(os.getenv("INTAKE_BOT_ENV_FILE", ".env"))
    asyncio.run(asyncio.wait_for(probe(args.text, args.language), timeout=60))
