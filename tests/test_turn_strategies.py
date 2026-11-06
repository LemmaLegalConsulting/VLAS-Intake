import asyncio
from unittest.mock import MagicMock

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.turns.user_stop.external_user_turn_stop_strategy import (
    ExternalUserTurnStopStrategy,
)
from pipecat.utils.asyncio.task_manager import TaskManager


def _processor_setup(task_manager):
    clock = SystemClock()
    clock.start()
    return FrameProcessorSetup(
        clock=clock,
        task_manager=task_manager,
        pipeline_worker=MagicMock(),
    )


@pytest.mark.asyncio
async def test_external_strategy_reports_once_per_buffered_transcript():
    task_manager = TaskManager(loop=asyncio.get_running_loop())
    strategy = ExternalUserTurnStopStrategy(timeout=0.05)
    await strategy.setup(_processor_setup(task_manager))
    stop_count = 0

    @strategy.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(strategy, params):
        nonlocal stop_count
        stop_count += 1

    try:
        await strategy.handle_user_turn_started()
        await strategy.process_frame(UserStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text="No. I don't.", user_id="caller", timestamp="")
        )
        await strategy.process_frame(UserStoppedSpeakingFrame())
        assert stop_count == 1

        # The transcript timer and repeated external stop signals can both
        # reconsider buffered text before the controller closes the turn.
        await asyncio.sleep(0.1)
        await strategy.process_frame(UserStoppedSpeakingFrame())
        assert stop_count == 1
        await strategy.handle_user_turn_stopped()

        await strategy.handle_user_turn_started()
        await strategy.process_frame(UserStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame(text=" Hello?", user_id="caller", timestamp="")
        )
        await strategy.process_frame(UserStoppedSpeakingFrame())
        await asyncio.sleep(0.1)
        assert stop_count == 2
        await strategy.handle_user_turn_stopped()
    finally:
        await strategy.cleanup()


@pytest.mark.asyncio
async def test_external_strategy_reports_transcript_free_turn_stop():
    task_manager = TaskManager(loop=asyncio.get_running_loop())
    strategy = ExternalUserTurnStopStrategy(timeout=0.05, wait_for_transcript=False)
    await strategy.setup(_processor_setup(task_manager))
    stop_count = 0

    @strategy.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(strategy, params):
        nonlocal stop_count
        stop_count += 1

    try:
        await asyncio.sleep(0.1)
        assert stop_count == 0

        await strategy.handle_user_turn_started()
        await strategy.process_frame(UserStartedSpeakingFrame())
        await asyncio.sleep(0.1)
        assert stop_count == 0

        await strategy.process_frame(UserStoppedSpeakingFrame())
        await strategy.process_frame(UserStoppedSpeakingFrame())
        await asyncio.sleep(0.1)
        assert stop_count == 1
        await strategy.handle_user_turn_stopped()
    finally:
        await strategy.cleanup()
