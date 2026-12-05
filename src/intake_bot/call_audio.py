"""Audio policy for node transitions and terminal prompts."""

from pipecat.flows import NodeConfig
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_mute import BaseUserMuteStrategy

from intake_bot.caller_stop import CallerStopTurn
from intake_bot.services.flux_tts import VoiceSpeakFrame


class NodeTransitionMuteStrategy(BaseUserMuteStrategy):
    """Drop stale answers until the next prompt; never drop a direct stop."""

    def __init__(self, llm: FrameProcessor, caller_stop: CallerStopTurn) -> None:
        super().__init__()
        self._llm = llm
        self._caller_stop = caller_stop
        self._muted = False

    def arm(self) -> None:
        self._muted = True

    def disarm(self) -> None:
        self._muted = False

    async def process_frame(self, frame: Frame) -> bool:
        await super().process_frame(frame)
        if isinstance(frame, (BotStartedSpeakingFrame, ErrorFrame)):
            self.disarm()
        elif self._muted and isinstance(frame, TranscriptionFrame) and frame.finalized:
            # Pipecat runs mute strategies even when it has already decided
            # to drop this frame. Forward only the control decision, not an
            # answer that would be misattributed to the next (unheard) question.
            await self._caller_stop.forward_transition_stop(self._llm, frame.text)
        return self._muted


def terminal_farewell_text(node: NodeConfig) -> str | None:
    """Recognize a terminal node with exactly one static farewell to play."""
    pre_actions = node.get("pre_actions") or []
    if (
        node.get("respond_immediately") is not False
        or node.get("functions")
        or node.get("post_context_actions")
        or len(pre_actions) != 1
        or node.get("post_actions") != [{"type": "end_conversation"}]
    ):
        return None
    action = pre_actions[0]
    if not isinstance(action, dict) or action.get("type") != "tts_say":
        return None
    text = action.get("text")
    return text if isinstance(text, str) and text else None


def farewell_frames(text: str, voice: str | None) -> list[TTSSpeakFrame | EndFrame]:
    spoken = VoiceSpeakFrame(text=text, voice=voice) if voice else TTSSpeakFrame(text)
    # Pipecat carries this protection into the utterance's audio frames.
    spoken.interruptible = False
    return [spoken, EndFrame()]
