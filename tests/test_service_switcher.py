import asyncio

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    LLMServiceMetadataFrame,
    ManuallySwitchServiceFrame,
    ServiceMetadataFrame,
    TextFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.utils import run_test


class RecordingTTSProvider(FrameProcessor):
    """Offline TTS boundary: record routed text/metadata without synthesizing."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.texts: list[str] = []
        self.metadata: list[ServiceMetadataFrame] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self.texts.append(frame.text)
        if isinstance(frame, ServiceMetadataFrame):
            self.metadata.append(frame)
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_language_service_switcher_routes_text_only_to_manually_selected_provider():
    english = RecordingTTSProvider()
    spanish = RecordingTTSProvider()
    switcher = ServiceSwitcher(services=[english, spanish])

    await asyncio.wait_for(
        run_test(
            switcher,
            frames_to_send=[
                TextFrame("Hello."),
                ManuallySwitchServiceFrame(service=spanish),
                TextFrame("Hola."),
                ManuallySwitchServiceFrame(service=english),
                TextFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert english.texts == ["Hello.", "Goodbye."]
    assert spanish.texts == ["Hola."]


@pytest.mark.asyncio
async def test_language_service_switcher_does_not_automatically_fail_over_when_unusable():
    english = RecordingTTSProvider()
    spanish = RecordingTTSProvider()
    switcher = ServiceSwitcher(services=[english, spanish])
    await english.set_usable(False)

    selected = await switcher.strategy.handle_error(
        ErrorFrame(error="Permanent provider refusal", processor=english)
    )

    assert selected is None
    assert switcher.strategy.active_service is english


@pytest.mark.asyncio
async def test_service_switcher_shares_external_metadata_with_inactive_provider_once():
    english = RecordingTTSProvider()
    spanish = RecordingTTSProvider()
    switcher = ServiceSwitcher(services=[english, spanish])
    metadata = LLMServiceMetadataFrame(
        service_name="offline-llm", is_realtime_service=True
    )

    downstream, _ = await asyncio.wait_for(
        run_test(switcher, frames_to_send=[metadata]), timeout=5
    )

    for provider in (english, spanish):
        assert len(provider.metadata) == 1
        assert provider.metadata[0].service_name == "offline-llm"
        assert provider.metadata[0].is_realtime_service is True
    assert [
        frame for frame in downstream if isinstance(frame, ServiceMetadataFrame)
    ] == [metadata]
