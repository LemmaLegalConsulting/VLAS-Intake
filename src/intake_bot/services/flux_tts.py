import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic

from loguru import logger
from pipecat.frames.frames import TTSSpeakFrame, TTSUpdateSettingsFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService

OPENING_TTS_TIMEOUT_SECS = 15.0


@dataclass(kw_only=True)
class OpeningSpeakFrame(TTSSpeakFrame):
    """A scripted line bound to a voice, with an optional barge-in guard."""

    voice: str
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
    _opening_context_id: str | None = None
    _voice_selected = False

    def create_context_id(self) -> str:
        # Pipecat allocates the speak context synchronously in _handle_tts_speak.
        if self._opening_context_id is not None:
            context_id, self._opening_context_id = self._opening_context_id, None
            return context_id
        return super().create_context_id()

    async def _ensure_voice(self, voice: str, *, reason: str) -> bool:
        if voice == self._settings.voice and self._transport_is_active():
            return True
        started = monotonic()
        try:
            if voice != self._settings.voice:
                await self._update_settings(self.Settings(voice=voice))
            else:
                # Clear the old receive task as well as the closed socket.
                await self._disconnect()
                await self._connect()
            return self._transport_is_active()
        finally:
            logger.info(
                "Flux TTS voice={} reason={} connected={} elapsed_ms={:.0f}",
                voice,
                reason,
                self._transport_is_active(),
                (monotonic() - started) * 1_000,
            )

    async def _handle_tts_speak(self, frame: TTSSpeakFrame):
        if not isinstance(frame, OpeningSpeakFrame):
            await super()._handle_tts_speak(frame)
            return

        if (
            self._voice_selected
            or not frame.can_play()
            or not await self._ensure_voice(frame.voice, reason="opening")
            or not frame.can_play()
        ):
            if frame.finished is not None and not frame.finished.done():
                frame.finished.set_result(False)
            return

        if frame.on_play is not None:
            await frame.on_play()
            if not frame.can_play():
                return

        self._opening_context_id = frame.prompt_context_id
        try:
            await super()._handle_tts_speak(frame)
        finally:
            self._opening_context_id = None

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
                if frame.ready is None or not frame.ready.done():
                    self._voice_selected = ready
        finally:
            if frame.ready is not None and not frame.ready.done():
                frame.ready.set_result(ready)
