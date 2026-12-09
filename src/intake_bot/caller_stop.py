"""Resolve caller stops and clarify uncertain intent without model dispatch."""

import asyncio
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import ClassVar

from loguru import logger
from pipecat.frames.frames import (
    FunctionCallFromLLM,
    InterruptionFrame,
    LLMContextFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor

from intake_bot.readback_turn import CallerReply

CALLER_ENDED_NODE = "caller_ended_conversation"
CALLER_ENDED_REASON = "caller_ended"
MODEL_ENDING_TOOLS = {CALLER_ENDED_NODE, "end_conversation"}
# Flex inference can take several seconds even for a single tool proposal.
# Keep a deadline so the caller still gets a goodbye if the provider stalls.
FINAL_ANSWER_INFERENCE_SECONDS = 6.0
FINAL_ANSWER_HANDLER_SECONDS = 2.0

_ACTION = (
    r"(?:end|stop|finish) (?:this|the|our) (?:phone )?call|hang up|stop here|get off the phone|"
    r"(?:termin[ea]|finalic[ea]|finaliza|cort[ea]) (?:esta|la) llamada|"
    r"cuelg(?:ue|a)|(?:colgar|terminar|finalizar|cortar) (?:esta|la) llamada|colgar"
)
_STOP = re.compile(
    r"(?<!\w)(?P<request>"
    r"(?P<lead>please[, ]+|por favor[, ]+|"
    r"(?:can|could|would|will) (?:you|we) (?:please )?|"
    r"you can |go ahead and |(?:i (?:want|need|have) to|i (?:just )?(?:want|need) you to|let['’]s) |"
    r"(?:puede|puedes|podemos|podría) |(?:quiero|necesito|tengo que|vamos a) )?"
    rf"(?:{_ACTION}|i (?:have to|need to|gotta) go|(?:me )?tengo que ir(?:me)?)"
    r"(?: (?:now|ahora|ya))?(?:,? (?:please|por favor))?"
    r"(?P<alternative>,? (?:or (?:wait|continue|keep going|stay on the line)|"
    r"o (?:esperar|continuar|seguir)))?"
    r"(?:[.!? ,]+(?:goodbye|bye|adi[oó]s|gracias|thank you|thanks))*"
    r"[.!?\s]*$)",
    re.IGNORECASE,
)
# Reject reported or embedded commands in the same clause, not a caller's
# independent request after a completed statement about the legal issue.
_REPORTED = re.compile(
    r"\b(?:said|say|says|saying|told|tell|asked|heard|reads|read|quote[ds]?|wrote|texted|messaged|insist(?:s|ed)?|claim(?:s|ed)?|"
    r"wanted (?:me|you|us) to|dij[oe]|dice|decir|dijeron|pidi[oó]|ped[ií]|escuch[eéó]|escribi[oó]|insist(?:e|en|i[oó]|ieron|ir)|afirm(?:a|an|[oó]))\b",
    re.IGNORECASE,
)
_EMBEDDED = re.compile(
    r"\b(?:not to|no (?:quiero|dije|dijo)|"
    r"repeat|run|execute|invoke|type|"
    r"repite|ejecuta|escribe)\b",
    re.IGNORECASE,
)
_DIRECT_LEAD = re.compile(
    r"(?:please|por favor|(?:can|could|would|will) (?:you|we)|go ahead and|"
    r"(?:puede|puedes|podemos|podría))\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(
    r"(?:i |let['’]s |quiero |necesito |(?:me )?tengo que |vamos a )",
    re.IGNORECASE,
)
_NEGATED_STOP = re.compile(
    r"\b(?:(?:don['’]t|doesn['’]t|didn['’]t|do not|does not|did not) (?:think|mean|believe|confirm)|"
    r"not true|false that|no (?:creo|pienso|es (?:verdad|cierto)))\b|"
    r"\b(?:don['’]t|do not|didn['’]t|did not|never|no)"
    r"(?: (?:want|need|you|to|we|should|quiero|que|please|por favor))*[ ,;:]*$",
    re.IGNORECASE,
)
_UNCERTAIN_STOP = re.compile(
    r"\b(?:(?:i(?:['’]m| am) )?(?:not sure|uncertain)|"
    r"(?:i )?(?:don['’]t|do not) know|(?:i(?:['’]m| am) )?checking|"
    r"maybe|perhaps|should (?:i|we)|i wonder|whether|unless|if|when|although|"
    r"no s[eé]|no estoy segur[oa]|tal vez|quiz[aá]s?|deber[ií]a(?:mos)?|si|cuando|aunque)\b",
    re.IGNORECASE,
)
_OPEN_COMPLEMENT = re.compile(
    r"\b(?:that|whether|if|to|should|could|would|que|si|deber[ií]a)\s*$",
    re.IGNORECASE,
)
_COMPLEMENT_START = re.compile(r"\b(?:if|whether|si)\b", re.IGNORECASE)
_FINITE_COMPLEMENT = re.compile(
    r"\b(?:(?:that|this|it|that one)(?:['’]s| (?:is|was))|"
    r"(?:i|you|we|they|he|she) (?:am|are|was|were|have|had)|(?:es|est[aá]|tengo|tiene))\b",
    re.IGNORECASE,
)
_POLITE_REQUEST = re.compile(r"(?:please|por favor)\b", re.IGNORECASE)
_OBJECT_THAT = re.compile(
    r"\b(?:answer|discuss|share|respond to|talk about) that$", re.IGNORECASE
)
_STOP_CONDITION = re.compile(
    r"(?:^|(?<=[.!?])\s*|[,;:–—]\s*|\b(?:and|or|y|o)\s+)[¿¡]?"
    r"(?:(?:and|or|y|o)\s+)?"
    r"(?:(?:yes|yeah|yep|s[ií]|sure|okay|ok|claro|bien|de acuerdo)"
    r"(?:[,:;–—]+\s*|\s+))?"
    r"(?:(?:but|pero)(?:,?\s+))?"
    r"(?:(?:only|just|s[oó]lo|solamente)\s+)?"
    r"(?:if|unless|until|as long as|provided that|si|hasta que|a menos que|"
    r"(?P<temporal>when|once|as soon as|cuando|una vez que|tan pronto como|en cuanto))\b",
    re.IGNORECASE,
)
_CONFIRM_END = re.compile(
    r"(?:yes|s[ií]|yeah|yep)(?:[ ,]+(?:please|por favor|i do))?[.!\s]*",
    re.IGNORECASE,
)
_READBACK_ASSENT = re.compile(
    r"(?:(?:yes|yeah|yep|si) )?(?:yes|yeah|yep|si|correct|right|exactly|"
    r"it is|they are|that's it|(?:that's|that is|it's|it is) (?:right|correct)|"
    r"(?:es |esos son |son )?correct[oa]s?|asi es|esta bien|exacto)"
)
_COURTESY_PHRASE = (
    r"yes|yeah|yep|sure|please(?: do)?|i do|go ahead|of course|"
    r"thank you(?: very much)?|thanks(?: a lot)?|muchas gracias|gracias|"
    r"okay|ok|all ?right|bien|bueno|vale|claro(?: que si)?|por supuesto|"
    r"de acuerdo|por favor|si"
)
_CONTROL_PREFIX = re.compile(
    rf"(?:{_COURTESY_PHRASE})(?:[ ,.!;&]+(?:{_COURTESY_PHRASE}))*[.!\s]*",
    re.IGNORECASE,
)
_PAUSE_ACKNOWLEDGMENT = re.compile(
    r"(?:(?:okay|ok|sure|of course|no problem|take your time|no rush|"
    r"just let me know when you(?:'| )re ready|when you(?:'| )re ready|"
    r"i(?:'| )ll wait|go ahead whenever you(?:'| )re ready|"
    r"bien|de acuerdo|esta bien|claro|no hay problema|tomese su tiempo|"
    r"sin prisa|cuando este list[oa]|aviseme cuando este list[oa])"
    r"[.!,\s]*)+",
    re.IGNORECASE,
)


def _fold_diacritics(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text.casefold().replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
    )


def normalize_readback_assent(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", _fold_diacritics(text)))


def is_readback_assent(text: str) -> bool:
    return _READBACK_ASSENT.fullmatch(normalize_readback_assent(text)) is not None


def _is_stop_control_segment(text: str) -> bool:
    stripped = text.strip()
    folded = _fold_diacritics(stripped)
    return bool(
        not folded
        or _CONFIRM_END.fullmatch(stripped)
        or is_readback_assent(stripped)
        or _KEEP_CALL_OPEN.fullmatch(stripped)
        or _CONTROL_PREFIX.fullmatch(folded)
    )


def _is_stop_control_prefix(text: str) -> bool:
    if _is_stop_control_segment(text):
        return True
    parts = [part.strip() for part in re.split(r"[,.!?;]+", text) if part.strip()]
    return bool(parts) and all(_is_stop_control_segment(part) for part in parts)


_DECLINE_STOP = (
    rf"(?:please )?(?:don['’]t|do not) (?:{_ACTION})(?:,? please)?|"
    rf"(?:por favor,? )?no (?:{_ACTION})(?:,? por favor)?"
)
_KEEP_CALL_OPEN = re.compile(
    r"(?:(?:no|nope)(?:[ ,]+(?:thanks|gracias|(?:please )?continue|"
    rf"(?:por favor )?contin[uú]e|sigamos|{_DECLINE_STOP}))?|{_DECLINE_STOP})[.!\s]*",
    re.IGNORECASE,
)
_CLARIFY_STOP = {
    False: "Do you want me to end the call?",
    True: "¿Quiere que termine la llamada?",
}
_CLARIFY_EXPLICIT_STOP = {
    False: 'To end the call, say "Please hang up." To keep going, say "No."',
    True: 'Para terminar la llamada, diga "Cuelgue, por favor". Para continuar, diga "No".',
}


class _StopIntent(Enum):
    CONTINUE = auto()
    AMBIGUOUS = auto()
    CLEAR = auto()


@dataclass(frozen=True)
class _StopDecision:
    intent: _StopIntent
    answer: str = ""


def _trim_answer(text: str) -> str:
    return re.sub(r"(?:[,;¿¡]|\b(?:and|y))\s*$", "", text, flags=re.IGNORECASE).strip()


def _classify_stop(text: str) -> _StopDecision:
    text = text.strip()
    if re.fullmatch(r"(?:goodbye|bye(?: bye)?|adi[oó]s)[.! ]*", text, re.IGNORECASE):
        return _StopDecision(_StopIntent.CLEAR)
    match = _STOP.search(text)
    keep_going = _StopDecision(_StopIntent.CONTINUE)
    if not match:
        return keep_going
    before = text[: match.start()].rstrip()
    if (
        before.count('"') % 2
        or before.count("“") > before.count("”")
        or before.count("«") > before.count("»")
    ):
        return keep_going

    answer_boundary = before.rstrip(" ¿¡")
    prior_clause = re.split(r"[.!?]", before.rstrip(" .!?,;:¿¡"))[-1].strip()
    sentence_break = answer_boundary.endswith((".", "!", "?"))
    reported = _REPORTED.search(prior_clause)
    if reported and (not sentence_break or reported.end() == len(prior_clause)):
        return keep_going
    for condition in _STOP_CONDITION.finditer(before):
        # Keep the fact before the first attached condition. A transcription
        # pause or another condition does not make the stop unconditional.
        tail = before[condition.end() :].rstrip(" .!?,;:¿¡")
        sentence, *later_sentences = re.split(r"[.!?]", tail)
        # Only treat a temporal lead as background when it has evidence of
        # completed action followed by a separate subject AND finite verb
        # (a bare noun phrase like "my name" is a direct object, not a clause).
        completed = re.match(
            r"[^,]*?\b(?:[\w]+ed|was|were|had|went|left|[\w]+[éó])\b",
            sentence,
            re.IGNORECASE,
        )
        main_clause = ""
        if completed:
            rest = sentence[completed.end() :]
            main_clause = (rest.partition(",")[2] if "," in rest else rest).strip()
        main_subject = re.match(
            r"(?:(?:my|our|his|her|the|el|la|los|las|mi|mis)\s+\S+|i|we|they|he|she|nosotros|ellos)\b",
            main_clause,
            re.IGNORECASE,
        )
        main_has_verb = bool(
            main_subject
            and re.search(
                r"\b(?:[\w]+ed|was|were|had|has|have|is|are|did|kept|took|gave|made|sent|left|went|came|got|put|told|said|cut|shut|lost|paid|won|ran|saw|knew|found|held|built|sold|broke|stole|drove|wrote|spoke|threw|"
                r"[\w]+[éó]|[\w]+aron|[\w]+ieron|[\w]+[ií]a|[\w]+aba|tiene|tienen|hizo|dijo|puso|dio|fue|era|est[aá]|estaba)\b",
                main_clause[main_subject.end() :],
                re.IGNORECASE,
            )
        )
        if (
            sentence_break
            and condition["temporal"]
            and main_has_verb
            and not _is_stop_control_prefix(main_clause)
            and not _STOP_CONDITION.match(main_clause)
        ):
            continue
        if all(
            _is_stop_control_prefix(part) or _STOP_CONDITION.match(part.strip())
            for part in later_sentences
        ):
            earlier = _trim_answer(before[: condition.start()])
            # A separate readback answer belongs to the preceding intake
            # question. Pending-stop turns still consume assent as control.
            if _is_stop_control_prefix(earlier) and not is_readback_assent(earlier):
                earlier = ""
            return _StopDecision(_StopIntent.AMBIGUOUS, earlier)
    alternative = match["alternative"] is not None
    if sentence_break or not before:
        return _StopDecision(
            _StopIntent.AMBIGUOUS if alternative else _StopIntent.CLEAR, answer_boundary
        )

    lead = match["lead"] or ""
    direct_request = _DIRECT_LEAD.match(lead)
    first_person = _FIRST_PERSON.match(match["request"])
    separated = before.endswith((",", ";", "¿", "¡"))
    open_complement = _OPEN_COMPLEMENT.search(prior_clause) and not _OBJECT_THAT.search(
        prior_clause
    )
    uncertainty = _UNCERTAIN_STOP.search(prior_clause)
    complement = (
        _COMPLEMENT_START.search(prior_clause, uncertainty.start())
        if uncertainty
        else None
    )
    open_uncertainty = complement is not None and not _FINITE_COMPLEMENT.search(
        prior_clause, complement.end()
    )
    if _EMBEDDED.search(prior_clause):
        return keep_going
    # A direct request after a completed clause is stronger evidence than a
    # stop-shaped suffix embedded in a denial, quote or hypothetical thought.
    if (
        direct_request
        and separated
        and not (alternative or open_complement or open_uncertainty)
    ):
        return _StopDecision(_StopIntent.CLEAR, _trim_answer(before))
    if _NEGATED_STOP.search(prior_clause) and not re.fullmatch(
        r"no\s*[,;]", before, re.IGNORECASE
    ):
        return keep_going

    if uncertainty:
        # Polite imperatives also follow complete answers without punctuation.
        # An unfinished subordinate clause is not a safe boundary.
        if (
            _POLITE_REQUEST.match(lead)
            and not (alternative or open_complement or open_uncertainty)
            and not re.match(
                r"(?:maybe|perhaps|tal vez|quiz[aá]s?)\b", prior_clause, re.IGNORECASE
            )
        ):
            return _StopDecision(_StopIntent.CLEAR, _trim_answer(before))
        prefix = before[: before.rfind(prior_clause) + uncertainty.start()].rstrip()
        fact = _trim_answer(prefix) if prefix.endswith(tuple(".!?,;")) else ""
        return _StopDecision(_StopIntent.AMBIGUOUS, fact)

    if (
        direct_request
        or (
            first_person
            and not re.match(
                r"(?:i (?:have to|need to|gotta) go|(?:me )?tengo que ir(?:me)?)\b",
                match["request"],
                re.IGNORECASE,
            )
        )
        or separated
        or re.search(r"\b(?:and|y)\s*$", before, re.IGNORECASE)
        or re.fullmatch(r"yes|s[ií]", before, re.IGNORECASE)
    ) and not (alternative or open_complement):
        return _StopDecision(_StopIntent.CLEAR, _trim_answer(before))
    # The caller mentioned a stop, but there is no independent request.
    return _StopDecision(_StopIntent.AMBIGUOUS)


def answer_before_caller_stop(text: str) -> str | None:
    """Return the answer (possibly empty) only for a direct current request."""
    decision = _classify_stop(text)
    return decision.answer if decision.intent is _StopIntent.CLEAR else None


def _discard_result(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


async def bounded_final_answer[Result](
    work: Awaitable[Result], seconds: float, operation: str
) -> Result | None:
    """Return on deadline without waiting for a task that resists cancellation."""

    async def run() -> Result:
        return await work

    task = asyncio.create_task(run(), name=f"final-answer-{operation}")
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
        if done and not task.cancelled():
            return task.result()
        logger.warning("Final caller answer {} did not settle", operation)
    except Exception as exc:  # noqa: BLE001 - caller must still get a goodbye
        logger.warning(
            "Final caller answer {} failed: {}", operation, type(exc).__name__
        )
    finally:
        if not task.done():
            task.add_done_callback(_discard_result)
            task.cancel()
    return None


@dataclass
class StopClarificationSpeakFrame(TTSSpeakFrame):
    """A control question with its own playback context, not an intake question."""

    CONTEXT_PREFIX: ClassVar[str] = "stop-clarification-"

    @property
    def prompt_context_id(self) -> str:
        return f"{self.CONTEXT_PREFIX}{self.id}"


@dataclass
class StopClarificationCompletedFrame(TTSStoppedFrame):
    """The sequential text adapter delivered the clarification to its caller."""


@dataclass
class _PendingStop:
    answer: str
    prompt: str
    readback_reply: CallerReply | None = None
    repeated: bool = False
    delivery_id: str | None = None
    delivered: bool = False
    delivered_before_turn: bool = False


class TransitionStopInterruptionFrame(InterruptionFrame):
    """Clear a queued intake question before a stop heard during transition."""


class _TransitionStopContext(LLMContext):
    """Control only: the caller has not heard the next question yet."""


class CallerStopTurn:
    """Own the call-ending decision and capture only eligible final-answer proposals."""

    def __init__(self) -> None:
        self.ending = False
        self._pending: _PendingStop | None = None
        self._proposals: list[FunctionCallFromLLM] | None = None
        self.last_inference_failed = False
        self.last_answer_from_clarification = False
        self.held_readback_reply: CallerReply | None = None
        self.capture_readback_reply: Callable[[], CallerReply | None] = lambda: None
        self.settle: (
            Callable[[LLMContext, str, Sequence[FunctionCallFromLLM]], Awaitable[None]]
            | None
        ) = None
        self.try_final_answer: (
            Callable[
                [LLMContext, str, Sequence[FunctionCallFromLLM], bool],
                Awaitable[bool],
            ]
            | None
        ) = None
        self.speak: Callable[[TTSSpeakFrame], Awaitable[None]] | None = None
        self.resume_scripted_prompt: Callable[[], Awaitable[bool]] | None = None
        self._sequential_text = False
        self.is_spanish: Callable[[], bool] = lambda: False

    async def forward_transition_stop(self, llm: FrameProcessor, text: str) -> None:
        """Claim a finalized explicit stop even when turn aggregation is muted."""
        if (
            self.ending
            or self.settle is None
            or answer_before_caller_stop(text) is None
        ):
            return
        self.ending = True
        self._pending = None
        # Claim before emitting the interrupt so a concurrent model response
        # cannot dispatch more tools or speak. Queue the interrupt on the LLM
        # so any in-flight completion is cancelled before settling on the same queue.
        await llm.queue_frame(TransitionStopInterruptionFrame())
        frame = LLMContextFrame(_TransitionStopContext())
        frame.interruptible = False
        await llm.queue_frame(frame)

    async def maybe_resume_scripted_prompt(self) -> bool:
        return (
            not self.ending
            and self.resume_scripted_prompt is not None
            and await self.resume_scripted_prompt()
        )

    def use_sequential_text(self, user: FrameProcessor, output: FrameProcessor) -> None:
        # Only TextSession ties delivery to the next caller turn. Audio output
        # writes and STT notifications cannot establish this ordering.
        self._sequential_text = True

        @user.event_handler("on_before_process_frame")
        async def mark_turn_start(_processor, frame):
            if isinstance(frame, UserStartedSpeakingFrame) and (
                pending := self._pending
            ):
                pending.delivered_before_turn = pending.delivered
                if not pending.delivered:
                    pending.delivery_id = None

        @output.event_handler("on_before_push_frame")
        async def mark_text_delivery(_processor, frame):
            if (
                isinstance(frame, StopClarificationCompletedFrame)
                and (pending := self._pending)
                and frame.context_id == pending.delivery_id
            ):
                pending.delivered = True

    async def _ask_stop(self, pending: _PendingStop) -> None:
        assert self.speak is not None
        frame = StopClarificationSpeakFrame(pending.prompt, append_to_context=False)
        pending.delivery_id = frame.prompt_context_id
        pending.delivered = False
        pending.delivered_before_turn = False
        await self.speak(frame)

    def collect(self, calls: Sequence[FunctionCallFromLLM]) -> bool:
        if self._proposals is not None:
            self._proposals.extend(calls)
        # Never dispatch a late proposal from inference that outlived the deadline.
        return self.ending

    @staticmethod
    def _latest_user(context: LLMContext) -> str | None:
        messages = context.get_messages()
        last = messages[-1] if messages else None
        text = (
            last.get("content")
            if isinstance(last, dict) and last.get("role") == "user"
            else None
        )
        return text if isinstance(text, str) else None

    @staticmethod
    def _consume_control_turn(context: LLMContext) -> None:
        # Neither this reply nor the scripted clarification (which opts out
        # of assistant aggregation) may become an intake readback or assent.
        context.set_messages(context.get_messages()[:-1])

    @staticmethod
    def _question_to_resume(context: LLMContext) -> str | None:
        for message in reversed(context.get_messages()):
            if isinstance(message, dict) and message.get("role") == "assistant":
                text = message.get("content")
                if not isinstance(text, str) or not (stripped := text.strip()):
                    continue
                if (end := stripped.rfind("?")) >= 0:
                    return stripped[: end + 1].strip()
                if not _PAUSE_ACKNOWLEDGMENT.fullmatch(_fold_diacritics(stripped)):
                    return stripped
        return None

    def protect(self, frame: LLMContextFrame) -> None:
        # A second interjection must not cancel a finalized control decision.
        text = self._latest_user(frame.context)
        if (
            self.settle is not None
            and not frame.speculation
            and text is not None
            and (
                self._pending is not None
                or _classify_stop(text).intent is not _StopIntent.CONTINUE
            )
        ):
            frame.interruptible = False

    async def process(
        self,
        context: LLMContext,
        infer: Callable[[LLMContext], Awaitable[None]],
    ) -> None:
        if isinstance(context, _TransitionStopContext):
            await self._finish(context, "", infer)
            return
        if self.ending:
            return
        text = self._latest_user(context)
        if text is None or self.settle is None:
            await infer(context)
            return

        decision = _classify_stop(text)
        if pending := self._pending:
            self._consume_control_turn(context)
            # "No, please hang up" contains conflicting control answers here;
            # a substantive correction like "No, it's my home phone. Please
            # hang up." is an intake correction followed by an explicit stop.
            direct_stop = decision.intent is _StopIntent.CLEAR and not (
                decision.answer and _KEEP_CALL_OPEN.fullmatch(decision.answer.strip())
            )
            if direct_stop or (
                self._sequential_text
                and pending.delivered_before_turn
                and _CONFIRM_END.fullmatch(text.strip())
            ):
                self._pending = None
                newer_answer = decision.answer.strip() if direct_stop else ""
                if newer_answer and _is_stop_control_prefix(newer_answer):
                    newer_answer = ""
                if newer_answer and pending.answer:
                    await self._finish_with_fallback(
                        context, newer_answer, pending, infer
                    )
                elif newer_answer:
                    context.add_message({"role": "user", "content": newer_answer})
                    await self._finish(
                        context, newer_answer, infer, from_clarification=True
                    )
                else:
                    if pending.answer:
                        context.add_message({"role": "user", "content": pending.answer})
                    self.held_readback_reply = pending.readback_reply
                    await self._finish(context, pending.answer, infer)
            elif _KEEP_CALL_OPEN.fullmatch(text.strip()) or pending.repeated:
                self._pending = None
                if await self.maybe_resume_scripted_prompt():
                    return
                if self.speak is not None and (
                    question := self._question_to_resume(context)
                ):
                    await self.speak(TTSSpeakFrame(question))
                else:
                    # Ask for the active question without exposing recording
                    # tools or adding the stop-control exchange to intake.
                    await infer(
                        LLMContext(
                            messages=[
                                *context.get_messages(),
                                {
                                    "role": "user",
                                    "content": "Please repeat the current intake question without recording an answer.",
                                },
                            ]
                        )
                    )
            elif self.speak is not None:
                pending.repeated = True
                await self._ask_stop(pending)
        elif decision.intent is _StopIntent.CLEAR:
            await self._finish(context, decision.answer, infer)
        elif decision.intent is _StopIntent.AMBIGUOUS and self.speak is not None:
            prompts = _CLARIFY_STOP if self._sequential_text else _CLARIFY_EXPLICIT_STOP
            prompt = prompts[self.is_spanish()]
            self._consume_control_turn(context)
            self._pending = _PendingStop(
                decision.answer, prompt, self.capture_readback_reply()
            )
            await self._ask_stop(self._pending)
        else:
            await infer(context)

    async def _propose_final_answer(
        self,
        context: LLMContext,
        answer: str,
        infer: Callable[[LLMContext], Awaitable[None]],
        *,
        timeout: float | None = None,
    ) -> tuple[list[FunctionCallFromLLM], bool]:
        messages = context.get_messages()
        proposals: list[FunctionCallFromLLM] = []
        # The real context still carries the actual transcript for validation.
        answer_context = LLMContext(
            messages=[
                *messages[:-1],
                {
                    "role": "user",
                    "content": (
                        "[The caller also asked to end the call. Use only the final answer below. "
                        "If it clearly answers the active question and meets its tool requirements, "
                        "use the recording tool once. Do not guess, skip, or ask anything else.]\n"
                        + answer
                    ),
                },
            ],
            tools=context.tools,
        )
        self._proposals = proposals

        async def propose() -> bool:
            await infer(answer_context)
            return True

        budget = FINAL_ANSWER_INFERENCE_SECONDS if timeout is None else timeout
        try:
            settled = bool(await bounded_final_answer(propose(), budget, "inference"))
            if not settled:
                proposals.clear()
        finally:
            self._proposals = None
        return proposals, not settled

    async def _finish_with_fallback(
        self,
        context: LLMContext,
        candidate: str,
        pending: _PendingStop,
        infer: Callable[[LLMContext], Awaitable[None]],
    ) -> None:
        assert self.settle is not None
        self.ending = True
        started = time.monotonic()
        context.add_message({"role": "user", "content": candidate})
        proposals, failed = await self._propose_final_answer(context, candidate, infer)
        if not failed and self.try_final_answer is not None:
            saved = await self.try_final_answer(context, candidate, proposals, True)
            if saved:
                self.last_inference_failed = False
                self.last_answer_from_clarification = True
                await self.settle(context, "", ())
                return
        # Candidate did not independently validate; restore the buffered intake fact.
        fallback = pending.answer
        self.held_readback_reply = pending.readback_reply
        self._consume_control_turn(context)
        context.add_message({"role": "user", "content": fallback})
        remaining = max(
            0.0, FINAL_ANSWER_INFERENCE_SECONDS - (time.monotonic() - started)
        )
        if remaining > 0.05:
            fallback_proposals, fallback_failed = await self._propose_final_answer(
                context, fallback, infer, timeout=remaining
            )
        else:
            fallback_proposals, fallback_failed = [], True
        self.last_inference_failed = fallback_failed
        self.last_answer_from_clarification = False
        await self.settle(context, fallback, fallback_proposals)

    async def _finish(
        self,
        context: LLMContext,
        answer: str,
        infer: Callable[[LLMContext], Awaitable[None]],
        *,
        from_clarification: bool = False,
    ) -> None:
        assert self.settle is not None
        self.ending = True
        proposals: list[FunctionCallFromLLM] = []
        failed = False
        if answer:
            proposals, failed = await self._propose_final_answer(context, answer, infer)
        self.last_inference_failed = failed
        self.last_answer_from_clarification = from_clarification
        await self.settle(context, answer, proposals)


# Final-answer handlers may modify intake state, but may not send a referral,
# run system operations, or transition. Only tools exposed by the active node
# are eligible; keep these names in sync when adding an answer handler.
_FINAL_ANSWER_TOOLS = frozenset(
    {
        "record_language",
        "record_phone_number",
        "record_phone_type",
        "record_name",
        "record_service_area",
        "record_case_type",
        "record_case_type_clarification",
        "correct_case_type",
        "record_individual_party",
        "record_organization_party",
        "record_party_details",
        "finish_party_details",
        "correct_party",
        "finish_adverse_parties",
        "record_domestic_violence",
        "record_dv_exclusion",
        "propose_household_counts",
        "confirm_household_composition",
        "record_household_member",
        "record_unnamed_household_member",
        "correct_household_member",
        "confirm_household_members",
        "review_household",
        "record_income_entry",
        "correct_income_entry",
        "remove_income_entry",
        "record_unknown_income",
        "finish_income_member",
        "record_essential_expenses",
        "confirm_income_summary",
        "record_assets_receives_benefits",
        "record_asset",
        "finish_asset_category",
        "correct_asset",
        "confirm_assets",
        "record_citizenship",
        "record_ssn_last_4",
        "record_date_of_birth",
        "record_names",
        "record_address",
        "skip_mailing_address",
    }
)


def final_answer_call(
    context: LLMContext, proposals: Sequence[FunctionCallFromLLM]
) -> FunctionCallFromLLM | None:
    active = {tool.name for tool in getattr(context.tools, "standard_tools", ())}
    candidates = [
        call for call in proposals if call.function_name in active & _FINAL_ANSWER_TOOLS
    ]
    return candidates[0] if len(candidates) == 1 else None
