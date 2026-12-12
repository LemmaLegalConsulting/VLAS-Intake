import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic

from loguru import logger
from pipecat.expressive.formatter import Segment
from pipecat.frames.frames import (
    AggregatedTextFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService

from intake_bot.readback_turn import ReadbackSpeakFrame

OPENING_TTS_TIMEOUT_SECS = 15.0


@dataclass(kw_only=True)
class VoiceSpeakFrame(TTSSpeakFrame):
    """Speak this utterance in a specified Flux voice without committing it."""

    voice: str


@dataclass(kw_only=True)
class OpeningSpeakFrame(VoiceSpeakFrame):
    """An opening line with an optional barge-in guard."""

    is_current: Callable[[], bool] | None = field(default=None, repr=False)
    finished: asyncio.Future[bool] | None = field(default=None, repr=False)
    on_play: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)

    @property
    def prompt_context_id(self) -> str:
        return f"opening-{self.id}"

    def can_play(self) -> bool:
        return (self.finished is None or not self.finished.done()) and (
            self.is_current is None or self.is_current()
        )


@dataclass(kw_only=True)
class SelectFluxVoiceFrame(TTSUpdateSettingsFrame):
    ready: asyncio.Future[bool] | None = field(default=None, repr=False)


class IntakeFluxTTSService(DeepgramFluxTTSService):
    def __init__(self, *, mip_opt_out: bool = True, **kwargs):
        super().__init__(mip_opt_out=mip_opt_out, **kwargs)
        self._default_voice: str = (
            self._settings.voice if isinstance(self._settings.voice, str) else ""
        )
        self._selected_voice: str | None = None
        self._utterance_voice: str | None = None
        self._scripted_context_id: str | None = None

    def create_context_id(self) -> str:
        # Pipecat allocates the speak context synchronously in _handle_tts_speak.
        if self._scripted_context_id is not None:
            context_id, self._scripted_context_id = self._scripted_context_id, None
            return context_id
        return super().create_context_id()

    @property
    def _ordinary_voice(self) -> str:
        return self._selected_voice or self._default_voice

    async def _ensure_voice(self, voice: str, *, reason: str) -> bool:
        if voice == self._settings.voice:
            if not self.is_usable:
                return (
                    False  # A permanently rejected setting needs a change, not a retry.
                )
            if self._transport_is_active():
                return True
        started = monotonic()
        try:
            if voice != self._settings.voice:
                await self._update_settings(self.Settings(voice=voice))
            else:
                # Clear the old receive task as well as the closed socket.
                await self._disconnect()
                await self._connect()
            return self.is_usable and self._transport_is_active()
        finally:
            logger.info(
                "Flux TTS voice={} reason={} connected={} elapsed_ms={:.0f}",
                voice,
                reason,
                self._transport_is_active(),
                (monotonic() - started) * 1_000,
            )

    async def _handle_tts_speak(self, frame: TTSSpeakFrame):
        if isinstance(frame, OpeningSpeakFrame):
            prepared = False
            if self._selected_voice is None and frame.can_play():
                prepared = await self._ensure_voice(frame.voice, reason="opening")
                if not prepared and frame.voice != self._ordinary_voice:
                    # Permanent websocket refusals disable synthesis. Restoring
                    # the previous setting also clears that Pipecat verdict.
                    await self._ensure_voice(
                        self._ordinary_voice, reason="opening recovery"
                    )
            if not prepared or not frame.can_play():
                if frame.finished is not None and not frame.finished.done():
                    frame.finished.set_result(False)
                return

            if frame.on_play is not None:
                await frame.on_play()
                if not frame.can_play():
                    if frame.finished is not None and not frame.finished.done():
                        frame.finished.set_result(False)
                    return
        if isinstance(frame, (OpeningSpeakFrame, ReadbackSpeakFrame)):
            self._scripted_context_id = frame.prompt_context_id

        self._utterance_voice = (
            frame.voice if isinstance(frame, VoiceSpeakFrame) else None
        )
        try:
            await super()._handle_tts_speak(frame)
        finally:
            self._utterance_voice = None
            self._scripted_context_id = None

    async def _speak_text(
        self,
        src_frame: AggregatedTextFrame,
        text: str,
        context_id: str,
        segments: list[Segment] | None = None,
    ):
        # Both scripted and LLM text pass here before Pipecat starts the audio
        # idle timer. Reconnecting in run_tts can lose the context before Flush.
        ordinary = self._ordinary_voice
        voice = self._utterance_voice or ordinary
        if not await self._ensure_voice(voice, reason="speech") and (
            voice == ordinary
            or not await self._ensure_voice(ordinary, reason="speech recovery")
        ):
            await self.push_error("Flux TTS could not prepare a voice for speech")
            return
        await super()._speak_text(src_frame, text, context_id, segments)

    async def _handle_update_settings(
        self, frame: TTSUpdateSettingsFrame, direction: FrameDirection
    ):
        if not isinstance(frame, SelectFluxVoiceFrame):
            await super()._handle_update_settings(frame, direction)
            return

        if frame.ready is not None and frame.ready.done():
            return
        ready = False
        try:
            if isinstance(frame.delta, self.Settings) and isinstance(
                frame.delta.voice, str
            ):
                ready = await self._ensure_voice(frame.delta.voice, reason="selection")
                if ready and (frame.ready is None or not frame.ready.done()):
                    self._selected_voice = frame.delta.voice
                else:
                    # Pipecat sets the model before reconnecting. Undo failed
                    # or expired choices so recovery never retries that model.
                    await self._ensure_voice(
                        self._ordinary_voice,
                        reason="selection recovery",
                    )
        finally:
            if frame.ready is not None and not frame.ready.done():
                frame.ready.set_result(ready)
