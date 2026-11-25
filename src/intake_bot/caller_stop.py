"""Resolve clear caller stops without letting a model tool end the call."""

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence

from loguru import logger
from pipecat.frames.frames import FunctionCallFromLLM, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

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
    r"(?:[.!? ,]+(?:goodbye|bye|adi[oó]s|gracias|thank you))*"
    r"[.!?\s]*$)",
    re.IGNORECASE,
)
# Reject reported or embedded commands in the same clause, not a caller's
# independent request after a completed statement about the legal issue.
_REPORTED = re.compile(
    r"\b(?:said|say|says|saying|told|tell|asked|heard|reads|read|quote[ds]?|wrote|texted|messaged|"
    r"wanted (?:me|you|us) to|dij[oe]|dice|decir|dijeron|pidi[oó]|ped[ií]|escuch[eéó]|escribi[oó])\b",
    re.IGNORECASE,
)
_EMBEDDED = re.compile(
    r"\b(?:not to|no (?:quiero|dije|dijo)|"
    r"repeat|run|execute|invoke|type|"
    r"repite|ejecuta|escribe)\b",
    re.IGNORECASE,
)


def answer_before_caller_stop(text: str) -> str | None:
    """Return the answer (possibly empty) only for a direct current request."""
    text = text.strip()
    if re.fullmatch(r"(?:goodbye|bye(?: bye)?|adi[oó]s)[.! ]*", text, re.IGNORECASE):
        return ""
    match = _STOP.search(text)
    if not match:
        return None
    before = text[: match.start()].rstrip()
    separator = re.search(r"(?:[.!?;,¿¡]|\b(?:and|y))\s*$", before, re.IGNORECASE)
    if before and not (
        match["lead"] or separator or re.fullmatch(r"yes|s[ií]", before, re.IGNORECASE)
    ):
        return None  # A bare imperative needs a clause boundary.
    if (
        before.count('"') % 2
        or before.count("“") > before.count("”")
        or before.count("«") > before.count("»")
    ):
        return None
    clause = re.split(r"[.!?]", before.rstrip(" .!?,;:¿¡"))[-1]
    sentence_break = re.search(r"[.!?]\s*$", before)
    # E.g. the recognizer may render 'the recording said. Please hang up'.
    if (reported := _REPORTED.search(clause)) and (
        not sentence_break or reported.end() == len(clause.rstrip())
    ):
        return None
    separate_no = re.fullmatch(r"no\s*[,;]", before, re.IGNORECASE)
    if not sentence_break and (
        _EMBEDDED.search(clause)
        or re.match(r"\s*(?:if|when|unless|cuando|aunque)\b", clause, re.IGNORECASE)
        or re.search(
            r"\b(?:don['’]t|do not|didn['’]t|did not|never|no)"
            r"(?: (?:want|need|you|to|we|should|quiero|que|please|por favor))*[ ,;:]*$",
            clause,
            re.IGNORECASE,
        )
        and not separate_no
    ):
        return None
    return re.sub(
        r"(?:[,;¿¡]|\b(?:and|y))\s*$", "", before, flags=re.IGNORECASE
    ).strip()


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


class CallerStopTurn:
    """Capture a final inference's tool proposals, never its speech or effects."""

    def __init__(self) -> None:
        self.ending = False
        self._proposals: list[FunctionCallFromLLM] | None = None
        self.settle: (
            Callable[[LLMContext, str, Sequence[FunctionCallFromLLM]], Awaitable[None]]
            | None
        ) = None

    def collect(self, calls: Sequence[FunctionCallFromLLM]) -> bool:
        if self._proposals is not None:
            self._proposals.extend(calls)
        # Never dispatch a late proposal from inference that outlived the deadline.
        return self.ending

    @staticmethod
    def _answer(context: LLMContext) -> str | None:
        messages = context.get_messages()
        last = messages[-1] if messages else None
        text = (
            last.get("content")
            if isinstance(last, dict) and last.get("role") == "user"
            else None
        )
        return answer_before_caller_stop(text) if isinstance(text, str) else None

    def protect(self, frame: LLMContextFrame) -> None:
        # A second user interjection can cancel an ordinary LLM request.
        # Once a finalized turn asks to stop, let its bounded settlement finish.
        if (
            self.settle is not None
            and not frame.speculation
            and self._answer(frame.context) is not None
        ):
            frame.interruptible = False

    async def process(
        self,
        context: LLMContext,
        infer: Callable[[LLMContext], Awaitable[None]],
    ) -> None:
        if self.ending:
            return
        answer = self._answer(context)
        if answer is None or self.settle is None:
            await infer(context)
            return

        self.ending = True
        messages = context.get_messages()
        proposals = []
        if answer:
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

            try:
                if not await bounded_final_answer(
                    propose(), FINAL_ANSWER_INFERENCE_SECONDS, "inference"
                ):
                    proposals.clear()
            finally:
                self._proposals = None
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
