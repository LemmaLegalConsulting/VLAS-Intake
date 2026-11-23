import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from intake_bot.bot import IdleRetryHandler, build_context_aggregator
from intake_bot.utils.node_prompts import NodePrompts


def test_idle_retry_handlers_have_independent_counters():
    idle_handler = IdleRetryHandler()
    empty_handler = IdleRetryHandler()

    idle_handler.next_frames("English")
    idle_handler.next_frames("English")

    empty_handler.next_frames("English")
    empty_handler.next_frames("English")
    last_empty = empty_handler.next_frames("English")
    assert isinstance(last_empty[0], TTSSpeakFrame)
    assert last_empty[0].text == NodePrompts().get_spoken_prompt(
        "idle_retry_goodbye", "English"
    )


def test_empty_turn_reset_restarts_sequence():
    handler = IdleRetryHandler()

    handler.next_frames("English")
    handler.next_frames("English")
    handler.reset()

    frames = handler.next_frames("English")
    assert len(frames) == 1
    assert isinstance(frames[0], TTSSpeakFrame)
    assert frames[0].text == NodePrompts().get_spoken_prompt(
        "idle_retry_first", "English"
    )


def test_empty_turn_uses_spanish_prompts():
    handler = IdleRetryHandler()

    handler.next_frames("Spanish")
    handler.next_frames("Spanish")
    frames = handler.next_frames("Spanish")

    assert len(frames) == 2
    assert isinstance(frames[0], TTSSpeakFrame)
    assert frames[0].text == NodePrompts().get_spoken_prompt(
        "idle_retry_goodbye", "Spanish"
    )
    assert isinstance(frames[1], EndFrame)


def test_empty_turn_handler_uses_custom_prefix():
    handler = IdleRetryHandler(prompt_prefix="empty_turn_retry")
    frames = handler.next_frames("English")
    assert len(frames) == 1
    assert isinstance(frames[0], TTSSpeakFrame)
    expected = NodePrompts().get_spoken_prompt("empty_turn_retry_first", "English")
    assert frames[0].text == expected


def test_empty_turn_handler_separate_from_idle():
    idle_handler = IdleRetryHandler(prompt_prefix="idle_retry")
    empty_handler = IdleRetryHandler(prompt_prefix="empty_turn_retry")

    frames = empty_handler.next_frames("English")
    assert frames[0].text == NodePrompts().get_spoken_prompt(
        "empty_turn_retry_first", "English"
    )
    # idle prompts should still work independently
    idle_frames = idle_handler.next_frames("English")
    assert idle_frames[0].text == NodePrompts().get_spoken_prompt(
        "idle_retry_first", "English"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("final_count", [0, 2], ids=["no-final", "duplicate-final"])
async def test_one_utterance_dispatches_at_most_one_turn(final_count):
    aggregator = build_context_aggregator(
        user_idle_timeout_secs=0, external_turn_stop_timeout_secs=0.01
    )
    stopped = []

    @aggregator.user().event_handler("on_user_turn_stopped")
    async def collect(_, strategy, message):
        stopped.append(message.content)

    await asyncio.wait_for(
        run_test(
            aggregator.user(),
            frames_to_send=[
                UserStartedSpeakingFrame(),
                *(
                    TranscriptionFrame(
                        text="Fifty dollars", user_id="caller", timestamp="t1"
                    )
                    for _ in range(final_count)
                ),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
            ],
        ),
        timeout=5,
    )
    assert len(stopped) <= 1
    if final_count:
        assert len(stopped) == 1 and "Fifty dollars" in stopped[0]
    else:
        assert not any(stopped)


@pytest.mark.asyncio
@pytest.mark.parametrize("strict_user_muting", [False, True])
async def test_shared_aggregator_reports_turns_once_and_respects_strict_muting(
    strict_user_muting,
):
    aggregator = build_context_aggregator(
        user_idle_timeout_secs=0,
        external_turn_stop_timeout_secs=0.01,
        strict_user_muting=strict_user_muting,
    )
    started = []
    stopped = []

    @aggregator.user().event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        started.append(strategy)

    @aggregator.user().event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        stopped.append(message.content)

    await asyncio.wait_for(
        run_test(
            aggregator.user(),
            frames_to_send=[
                BotStartedSpeakingFrame(),
                UserStartedSpeakingFrame(),
                TranscriptionFrame(text="During reply", user_id="caller", timestamp=""),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                BotStoppedSpeakingFrame(),
                UserStartedSpeakingFrame(),
                TranscriptionFrame(text="After reply", user_id="caller", timestamp=""),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
            ],
        ),
        timeout=5,
    )

    expected = (
        ["After reply"] if strict_user_muting else ["During reply", "After reply"]
    )
    assert stopped == expected
    assert len(started) == len(expected)
