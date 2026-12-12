from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService

FLUX_MULTILINGUAL_MODEL = "flux-general-multi"


def committed_flux_transcription(frame: Frame) -> Frame:
    if isinstance(frame, TranscriptionFrame) and not frame.finalized:
        # Flux can emit cut-short text followed by a proposed turn stop. The
        # user aggregator otherwise commits this frame, so a partial “yes”
        # could be treated as identity confirmation.
        return InterimTranscriptionFrame(
            text=frame.text,
            user_id=frame.user_id,
            timestamp=frame.timestamp,
            language=frame.language,
            result=frame.result,
            speaker=frame.speaker,
            perception=frame.perception,
        )
    return frame


class IntakeFluxSTTService(DeepgramFluxSTTService):
    def __init__(self, *, mip_opt_out: bool = True, **kwargs):
        super().__init__(mip_opt_out=mip_opt_out, **kwargs)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        await super().push_frame(committed_flux_transcription(frame), direction)

    async def _send_configure(self, fields: set[str]) -> None:
        # Pipecat applies the new model before sending Configure on the old
        # connection. Clearing stale hints for a model switch only needs to
        # affect the reconnect URL, not send an empty Configure before reconnect.
        if self._settings.model != FLUX_MULTILINGUAL_MODEL:
            fields = fields - {"language_hints"}
        if fields:
            await super()._send_configure(fields)
