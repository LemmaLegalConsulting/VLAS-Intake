from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService

FLUX_MULTILINGUAL_MODEL = "flux-general-multi"


class IntakeFluxSTTService(DeepgramFluxSTTService):
    async def _send_configure(self, fields: set[str]) -> None:
        # Pipecat applies the new model before sending Configure on the old
        # connection. Clearing stale hints for a model switch only needs to
        # affect the reconnect URL, not send an empty Configure before reconnect.
        if self._settings.model != FLUX_MULTILINGUAL_MODEL:
            fields = fields - {"language_hints"}
        if fields:
            await super()._send_configure(fields)
