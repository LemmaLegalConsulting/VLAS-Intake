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
from pipecat.utils.asyncio.task_manager import TaskManager

from intake_bot.turn_strategies import DeduplicatingExternalUserTurnStopStrategy


def _processor_setup(task_manager):
    clock = SystemClock()
    clock.start()
    return FrameProcessorSetup(
        clock=clock,
        task_manager=task_manager,
        pipeline_worker=MagicMock(),
    )


@pytest.mark.asyncio
async def test_deduplicating_external_strategy_triggers_once_per_buffered_text():
    task_manager = TaskManager(loop=asyncio.get_running_loop())

    strategy = DeduplicatingExternalUserTurnStopStrategy(timeout=0.05)
    await strategy.setup(_processor_setup(task_manager))

    stop_count = 0

    @strategy.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(strategy, params):
        nonlocal stop_count
        stop_count += 1

    await strategy.process_frame(UserStartedSpeakingFrame())
    await strategy.process_frame(
        TranscriptionFrame(text="No. I don't.", user_id="caller", timestamp="")
    )
    await strategy.process_frame(UserStoppedSpeakingFrame())

    await asyncio.sleep(0.2)
    assert stop_count == 1

    await strategy.process_frame(UserStartedSpeakingFrame())
    await strategy.process_frame(
        TranscriptionFrame(text=" Hello?", user_id="caller", timestamp="")
    )
    await strategy.process_frame(UserStoppedSpeakingFrame())

    await asyncio.sleep(0.1)
    assert stop_count == 2

    await strategy.cleanup()


@pytest.mark.asyncio
async def test_transcript_free_turn_stop_still_triggers():
    task_manager = TaskManager(loop=asyncio.get_running_loop())

    strategy = DeduplicatingExternalUserTurnStopStrategy(
        timeout=0.05, wait_for_transcript=False
    )
    await strategy.setup(_processor_setup(task_manager))

    stop_count = 0

    @strategy.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(strategy, params):
        nonlocal stop_count
        stop_count += 1

    await asyncio.sleep(0.1)
    assert stop_count == 0

    await strategy.process_frame(UserStartedSpeakingFrame())
    await asyncio.sleep(0.1)
    assert stop_count == 0

    await strategy.process_frame(UserStoppedSpeakingFrame())
    await asyncio.sleep(0.1)
    assert stop_count == 1

    await strategy.cleanup()
