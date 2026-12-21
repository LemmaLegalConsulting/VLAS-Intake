import asyncio
import copy
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import aiofiles
from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
)
from openai import (
    APIError as OpenAIAPIError,
)
from openai import (
    RateLimitError as OpenAIRateLimitError,
)
from pipecat.flows import ActionConfig, FlowManager, NodeConfig
from pipecat.flows.types import FlowsDirectFunctionWrapper, NodeEntered
from pipecat.frames.frames import (
    BackgroundWorkFinishedFrame,
    BackgroundWorkStartedFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    STTUpdateSettingsFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserIdleTimeoutUpdateFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.runner.types import DailyDialinRequest, RunnerArguments
from pipecat.services.llm_service import FunctionCallFromLLM, FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.daily.transport import (
    DailyDialinSettings,
    DailyParams,
    DailyTransport,
)
from pipecat.turns.user_mute import (
    AlwaysUserMuteStrategy,
    FunctionCallUserMuteStrategy,
)
from pipecat.turns.user_start.external_user_turn_start_strategy import (
    ExternalUserTurnStartStrategy,
)
from pipecat.turns.user_stop.external_user_turn_stop_strategy import (
    ExternalUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from pydantic import ValidationError

from intake_bot import caller_stop
from intake_bot.all_llm_flow import context_message, prepare_node
from intake_bot.all_llm_response import (
    UnusableLLMResponseError,
    parse_json_tool_markup,
    validated_response_stream,
)
from intake_bot.call_audio import (
    NodeTransitionMuteStrategy,
    farewell_frames,
    terminal_farewell_text,
)
from intake_bot.caller_stop import (
    CALLER_ENDED_NODE,
    MODEL_ENDING_TOOLS,
    CallerStopTurn,
    StopClarificationSpeakFrame,
    TransitionStopInterruptionFrame,
    final_answer_call,
)
from intake_bot.contact_safety import CONTACT_TOOLS, whole_contact_reply
from intake_bot.models.legalserver import LegalServerOverall
from intake_bot.nodes import case_type
from intake_bot.nodes.nodes import (
    NodeDependencies,
    caller_ended_conversation,
    end_conversation,
    language_selection_resume_frames,
    node_start,
    resume_language_selection_audio,
    sms_service,
)
from intake_bot.nodes.readback import (
    READBACK_INVALIDATING_TOOLS,
    SERVICE_AREA_PENDING_KEY,
    TURN_EVIDENCE_TOOLS,
    final_answer_error,
    final_service_area_is_grounded,
    matching_pending_readback_prompt,
    service_area_decision_is_grounded,
    service_area_question,
    transition_readback_error,
)
from intake_bot.nodes.utils import save_state_to_json
from intake_bot.nodes.validator import IntakeValidator

# PIPECAT_TOOL_STREAM_WORKAROUND TODO(remove): see the module's deletion checklist.
from intake_bot.pipecat_tool_stream_workaround import UnsupportedToolStreamError
from intake_bot.readback_turn import (
    READBACK_ACTION,
    ReadbackTurns,
    caller_inference_reply,
    protected_caller_reply,
    readback_action,
)
from intake_bot.services.flux_stt import FLUX_MULTILINGUAL_MODEL, IntakeFluxSTTService
from intake_bot.services.flux_tts import (
    IntakeFluxTTSService,
    OpeningSpeakFrame,
)
from intake_bot.services.gemma_classifier import (
    GemmaCaseClassifier,
    OpenAIClassifierChat,
)
from intake_bot.services.legalserver import save_intake_legalserver
from intake_bot.telemetry import TelemetryRecorder, get_telemetry
from intake_bot.tool_markup import ToolMarkupSanitizer, find_tool_markup_start
from intake_bot.utils.call_logging import call_logging_context, transcript_log_path
from intake_bot.utils.daily_dialin import (
    looks_like_daily_dialin_body,
    normalize_daily_dialin_body,
)
from intake_bot.utils.daily_recording import configure_daily_recording
from intake_bot.utils.ev import (
    ev_is_true,
    get_bedrock_mantle_base_url,
    get_bedrock_project_id,
    get_deepgram_tts_voice,
    get_ev,
    require_ev,
)
from intake_bot.utils.globals import DEBUG
from intake_bot.utils.llm_response_logging import log_llm_response
from intake_bot.utils.node_prompts import NodePrompts

DEFAULT_BEDROCK_MODEL = "google.gemma-4-26b-a4b"
DEFAULT_BEDROCK_SERVICE_TIER = "default"

# Evidence tools that record a single field and are only accepted while that
# field's node is current, so a stale or guessed call is ignored.
_NODE_BOUND_EVIDENCE_TOOLS = (
    frozenset({"record_date_of_birth", "record_ssn_last_4", "record_service_area"})
    | CONTACT_TOOLS
)

TransportSetup = Callable[
    [BaseTransport, PipelineWorker, FlowManager, str], Awaitable[None]
]


def _tools_by_name(context: LLMContext) -> dict[str, Any]:
    tools = getattr(context.tools, "standard_tools", ())
    return {tool.name: tool for tool in tools}


def _is_task_message(content: str) -> bool:
    """Return whether a user-role message is flow instructions, not caller text."""
    stripped = content.lstrip()
    return stripped.startswith("[Instructions]") or "[User Prompt]" in stripped


def _caller_text_argument(tool: str) -> str | None:
    if tool == "review_household":
        return "correction"
    if tool in case_type.CASE_TOOL_NODES:
        return "caller_text"
    return None


def schedule_flow_initialization(
    flow_manager: FlowManager,
    initial_node: NodeConfig | None,
    call_id: str,
) -> asyncio.Task:
    """Initialize a flow outside the transport processor task."""

    async def initialize() -> None:
        try:
            # Transport connection callbacks can fire before PipelineWorker has
            # consumed StartFrame. Flow initialization queues TTS, context, and
            # tool frames, so doing it earlier can leave those frames stranded
            # ahead of the live pipeline (and the first user turn then sees no
            # record_language tools). run_bot installs a stable readiness event;
            # the private Pipecat event is only a compatibility fallback for
            # callers that construct a flow manager directly.
            pipeline_ready_event = getattr(flow_manager, "_pipeline_ready_event", None)
            if pipeline_ready_event is None:
                worker = getattr(flow_manager, "worker", None) or getattr(
                    flow_manager, "_worker", None
                )
                pipeline_ready_event = getattr(worker, "_pipeline_start_event", None)
            if pipeline_ready_event is not None and not pipeline_ready_event.is_set():
                await pipeline_ready_event.wait()
            await flow_manager.initialize(initial_node)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - background initialization must report failures
            logger.exception(f"Flow initialization failed for call {call_id}")

    task = asyncio.create_task(initialize(), name=f"flow-init-{call_id}")
    cast(Any, flow_manager)._initialization_task = task
    return task


class _FinalAnswerWorker:
    async def queue_frame(self, frame: Frame) -> None:
        # Recording a final language choice still uses its ordinary handler;
        # there is no next turn for which to reconfigure STT.
        if not isinstance(frame, STTUpdateSettingsFrame):
            raise TypeError("Final-answer handlers cannot queue live frames")


@dataclass
class _FinalAnswerFlow:
    """Give audited recording handlers only draft state and validation inputs."""

    state: dict[str, Any]
    current_node: str | None
    _node_dependencies: NodeDependencies | None
    worker: _FinalAnswerWorker = field(default_factory=_FinalAnswerWorker)


class StateContextFlowManager(FlowManager):
    _transcript_handler: Any = None
    _telemetry: TelemetryRecorder | None = None
    _pipeline_ready_event: asyncio.Event | None = None
    _flow_context_ready_event: asyncio.Event | None = None
    _node_dependencies: Any = None
    _opening_tts_prompts: dict[str, asyncio.Future[bool]] | None = None

    def _track_language_resume_task(self, task: asyncio.Task[None]) -> None:
        self._language_resume_tasks.add(task)

        def _done(completed: asyncio.Task[None]) -> None:
            self._language_resume_tasks.discard(completed)
            if not completed.cancelled() and (exc := completed.exception()) is not None:
                logger.error("Language selection audio resume failed: {}", exc)

        task.add_done_callback(_done)

    def _interrupt_opening_tts(self) -> None:
        for task in tuple(self._language_resume_tasks):
            if not task.done():
                task.cancel()
        for finished in (self._opening_tts_prompts or {}).values():
            if not finished.done():
                finished.set_result(False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._language_resume_tasks: set[asyncio.Task[None]] = set()
        self._active_answer_handlers: dict[str, Any] = {}
        self._last_rejected_ending_source: object = None
        self._transition_mute: NodeTransitionMuteStrategy | None = None
        self.readback_turns = ReadbackTurns()
        cast(Any, self._llm)._readback_turns = self.readback_turns
        self.readback_turns.bind_context(
            self._context_aggregator.user(), self._context_aggregator.assistant()
        )
        self.register_action(READBACK_ACTION, self._readback_say)
        stop: CallerStopTurn | None = getattr(self._llm, "caller_stop", None)
        if stop is not None:
            stop.capture_readback_reply = lambda: (
                self.readback_turns.current_readback_reply(
                    caller_inference_reply.get(), self.current_node
                )
            )
            stop.settle = self._settle_caller_stop
            stop.try_final_answer = self._try_record_final_answer
            stop.speak = self._speak_stop_frame
            stop.resume_scripted_prompt = self._resume_scripted_intake_prompt
            stop.is_spanish = lambda: (
                self.state.get("language", {}).get("language", "English").lower()
                == "spanish"
            )

        @self.event_handler("on_node_entered")
        async def record_entered_step(
            manager: FlowManager, entered: NodeEntered
        ) -> None:
            if recorder := get_telemetry(manager):
                recorder.record_step(entered.node)

    async def _create_transition_func(self, name, handler):
        self._active_answer_handlers[name] = handler
        transition = await super()._create_transition_func(name, handler)
        if text_arg := _caller_text_argument(name):
            household_review = name == "review_household"
            original_transition = transition
            source_attr = (
                "_last_household_review_source"
                if household_review
                else "_last_case_type_source"
            )
            nodes = (
                {"record_income"}
                if household_review
                else case_type.CASE_TOOL_NODES[name]
            )

            async def with_caller_text(params: FunctionCallParams) -> None:
                # Never trust a tool argument to supply the transcript. Each new
                # tool dispatch must be backed by a fresh caller message on its node.
                source = next(
                    (
                        msg
                        for msg in reversed(params.context.get_messages())
                        if isinstance(msg, dict) and msg.get("role") == "user"
                    ),
                    None,
                )
                text = source.get("content") if source is not None else None
                if (
                    self.current_node not in nodes
                    or source is getattr(self, source_attr, None)
                    or not isinstance(text, str)
                    or not text.strip()
                    or _is_task_message(text)
                    or text.startswith("Confirmed intake facts and current draft.")
                ):
                    await params.result_callback(
                        {"status": "ignored"},
                        properties=FunctionCallResultProperties(
                            run_llm=False,
                            on_context_updated=self._check_and_execute_transition,
                        ),
                    )
                    return
                setattr(self, source_attr, source)
                await original_transition(
                    replace(params, arguments={**params.arguments, text_arg: text})
                )

            transition = with_caller_text

        async def grouped_transition(params: FunctionCallParams) -> None:
            stop = getattr(params.llm, "caller_stop", None)
            messages = params.context.get_messages()

            async def grouped_result(
                result, *, properties=None, after_context_updated=None
            ):
                properties = properties or FunctionCallResultProperties()
                if stop is not None and stop.ending:
                    # A result from the previous turn cannot advance a call that is ending.
                    self._pending_transition = None
                    properties = replace(properties, run_llm=False)
                # Pipecat Flows still sets run_llm=True on stay-on-node results,
                # overriding native group_id grouping in the aggregator. Only
                # the batch's final result requests continuation; a pending edge
                # owns the next run.
                last = getattr(params.llm, "_intake_tool_batch_last", {}).pop(
                    params.tool_call_id, True
                )
                if properties.run_llm is not False:
                    properties = replace(
                        properties, run_llm=last and not self._pending_transition
                    )
                if after_context_updated is not None:

                    async def on_updated() -> None:
                        await self._check_and_execute_transition()
                        if stop is None or not stop.ending:
                            await after_context_updated()

                    on_context_updated = on_updated
                else:
                    on_context_updated = self._check_and_execute_transition
                properties = replace(properties, on_context_updated=on_context_updated)
                if (
                    self._pending_transition
                    and (transition_mute := getattr(self, "_transition_mute", None))
                    is not None
                ):
                    # Arm before FunctionCallResultFrame reaches LLMUserAggregator so
                    # FunctionCallUserMuteStrategy never drops mute before _set_node runs.
                    transition_mute.arm()
                await params.result_callback(result, properties=properties)

            if name in MODEL_ENDING_TOOLS:
                source = next(
                    (
                        msg
                        for msg in reversed(messages)
                        if isinstance(msg, dict) and msg.get("role") == "user"
                    ),
                    None,
                )
                retry = (
                    source is not None
                    and source is not self._last_rejected_ending_source
                )
                self._last_rejected_ending_source = source
                await grouped_result(
                    {
                        "status": "ignored",
                        "error": "No direct request to end the call. Return to the current question.",
                    },
                    properties=FunctionCallResultProperties(run_llm=retry),
                )
                return
            if stop is not None and stop.ending:
                await grouped_result(
                    {"status": "ignored"},
                    properties=FunctionCallResultProperties(run_llm=False),
                )
                return
            if (name in TURN_EVIDENCE_TOOLS and self._pending_transition) or (
                name in _NODE_BOUND_EVIDENCE_TOOLS and self.current_node != name
            ):
                await grouped_result(
                    {"status": "ignored"},
                    properties=FunctionCallResultProperties(run_llm=False),
                )
                return
            reply = (
                self.readback_turns.take_call(
                    params.tool_call_id, params.arguments, self.current_node
                )
                if name in TURN_EVIDENCE_TOOLS
                else None
            )
            if name in CONTACT_TOOLS and not whole_contact_reply(
                reply, params.arguments.get("caller_quote")
            ):
                await grouped_result(
                    {"status": "ignored"},
                    properties=FunctionCallResultProperties(run_llm=False),
                    after_context_updated=self._resume_scripted_intake_prompt,
                )
                return
            if name == "record_service_area" and not service_area_decision_is_grounded(
                params.arguments, self.state, reply
            ):
                # Do not spend a locality retry on an unsupported model decision.
                await grouped_result(
                    {
                        "status": "ignored",
                        "error": "No grounded incident-location decision.",
                    },
                    properties=FunctionCallResultProperties(run_llm=False),
                    after_context_updated=self._resume_scripted_intake_prompt,
                )
                return
            if error := transition_readback_error(
                name, params.arguments, messages, self.state, reply
            ):
                if (
                    prompt := matching_pending_readback_prompt(
                        name, params.arguments, self.state
                    )
                ) and (
                    reply is not None
                    and (reply.readback is None or reply.readback.frame.text != prompt)
                ):
                    node = self.current_node

                    async def reissue_readback() -> None:
                        if self.current_node == node:
                            await self._readback_say(readback_action(prompt), self)

                    await grouped_result(
                        {"status": "ignored", "error": error},
                        properties=FunctionCallResultProperties(run_llm=False),
                        after_context_updated=reissue_readback,
                    )
                    return
                await grouped_result({"status": "error", "error": error})
                return
            if name in READBACK_INVALIDATING_TOOLS:
                self.readback_turns.reset()
            arguments = params.arguments
            if name in TURN_EVIDENCE_TOOLS and name not in CONTACT_TOOLS:
                arguments = {
                    key: value
                    for key, value in arguments.items()
                    if key != "caller_quote"
                }
            await transition(
                replace(params, arguments=arguments, result_callback=grouped_result)
            )

        return grouped_transition

    async def _apply_final_answer(
        self,
        context: LLMContext,
        answer: str,
        proposals: Sequence[FunctionCallFromLLM],
        *,
        from_clarification: bool = False,
    ) -> tuple[Literal["none", "saved", "rejected", "failed"], str | None]:
        proposal = final_answer_call(context, proposals)
        if proposal is None:
            return "none", None
        name = proposal.function_name
        case_tool = name in case_type.CASE_TOOL_NODES
        replacement_field = None
        if from_clarification:
            if name in {case_type.ANSWER_TOOL, case_type.CORRECTION_TOOL}:
                # A code derived from the prior issue cannot prove this reply
                # answered its question. Nor does a code prove replacement intent.
                return "rejected", name
            # Only these paths independently check the actual transcript (or
            # classify its verbatim legal facts) and commit a verified result.
            # Refusals, model-supplied flags, and draft-only tools are not proof.
            replacement_field = (
                "case_type"
                if case_tool
                else {
                    "record_phone_type": "phone",
                    "record_assets_receives_benefits": "assets_benefits_answer",
                    "record_service_area": "service_area",
                }.get(name)
            )
            if replacement_field is None:
                return "rejected", name
        arguments = dict(proposal.arguments)
        if text_arg := _caller_text_argument(name):
            arguments[text_arg] = answer
        if from_clarification and case_tool:
            # Do not let an excerpt omit the qualifying words in a correction.
            arguments.pop("case_description", None)
        handler = self._active_answer_handlers.get(name)
        messages = context.get_messages()
        stop = getattr(self._llm, "caller_stop", None)
        held = stop.held_readback_reply if stop is not None else None
        reply = self.readback_turns.current_readback_reply(
            held or caller_inference_reply.get(),
            self.current_node,
            held_for_stop=held is not None,
        )
        if reply is not None:
            reply = replace(reply, text=answer)
        if name == "record_service_area" and not final_service_area_is_grounded(
            arguments, answer, messages, self.state, reply
        ):
            return "rejected", name
        if handler is None or final_answer_error(
            name,
            arguments,
            messages,
            answer,
            self.state,
            from_clarification=from_clarification,
            reply=reply,
        ):
            return "rejected", name
        if name in TURN_EVIDENCE_TOOLS:
            arguments.pop("caller_quote", None)
        status = await self._record_final_answer(
            handler,
            arguments,
            retain_income=name == "review_household",
            case_tool=case_tool,
            case_correction=name == case_type.CORRECTION_TOOL,
            replacement_field=replacement_field,
        )
        return status, name

    async def _try_record_final_answer(
        self,
        context: LLMContext,
        answer: str,
        proposals: Sequence[FunctionCallFromLLM],
        from_clarification: bool,
    ) -> bool:
        status, _ = await self._apply_final_answer(
            context, answer, proposals, from_clarification=from_clarification
        )
        return status == "saved"

    async def _settle_caller_stop(
        self, context: LLMContext, answer: str, proposals: Sequence[FunctionCallFromLLM]
    ) -> None:
        step = self.current_node
        stop = getattr(self._llm, "caller_stop", None)
        from_clarification = bool(stop and stop.last_answer_from_clarification)
        inference_failed = bool(stop and stop.last_inference_failed)
        status, name = await self._apply_final_answer(
            context, answer, proposals, from_clarification=from_clarification
        )
        saved = status == "saved"
        failed = inference_failed or status == "failed"
        review_node = (
            case_type.ISSUE_NODE
            if saved and name == case_type.CORRECTION_TOOL
            else step
        )
        issue = case_type.unclassified_issue_for_review(
            self.state, review_node, "" if from_clarification or failed else answer
        )
        if issue and not (failed and issue.strip() == answer.strip()):
            self.state["caller_unclassified_issue"] = issue
        if (
            answer
            and step != "record_ssn_last_4"
            and not from_clarification
            and (
                (
                    not saved
                    and (
                        failed
                        or name == "finish_adverse_parties"
                        or step
                        in {
                            "record_name",
                            "record_names",
                            "record_phone_number",
                            "record_date_of_birth",
                            "record_address",
                            "record_service_area",
                        }
                    )
                )
                or (saved and name == "review_household")
            )
        ):
            self.state["caller_unconfirmed_answer"] = {
                "step": step,
                "reply": answer,
            }
        self._pending_transition = None
        _, goodbye = await caller_ended_conversation(self)
        if goodbye is not None:
            await self.set_node_from_config(goodbye)

    async def _record_final_answer(
        self,
        handler,
        arguments: dict[str, Any],
        *,
        retain_income: bool = False,
        case_tool: bool = False,
        case_correction: bool = False,
        replacement_field: str | None = None,
    ) -> Literal["saved", "rejected", "failed"]:
        # Late work has no live state or result callback to mutate. Commit only
        # a settled handler's validated state, never its proposed transition.
        before = copy.deepcopy(self.state)
        draft = _FinalAnswerFlow(
            copy.deepcopy(before), self.current_node, self._node_dependencies
        )

        async def record() -> Literal["saved", "rejected", "failed"]:
            flow = cast(FlowManager, draft)
            response = (
                await handler.invoke(arguments, flow)
                if isinstance(handler, FlowsDirectFunctionWrapper)
                else await handler(arguments, flow)
            )
            result = response[0] if isinstance(response, tuple) else response
            status = result.get("status") if isinstance(result, dict) else None
            if status in {"error", "ignored"}:
                return "rejected"
            saved_case = draft.state.get("case_type", {}) if case_tool else {}
            if (
                status == "success"
                and saved_case.get("review_reason") == "classifier_unavailable"
            ):
                return "failed"
            if (
                case_correction
                and before.get("case_type", {}).get("legal_problem_code")
                and (
                    saved_case.get("requires_review")
                    or not saved_case.get("legal_problem_code")
                )
            ):
                return "rejected"
            if replacement_field == "assets_benefits_answer":
                # A verified “no” takes the next assets step and commits the
                # answer, but does not yet return an assets summary result.
                if (
                    draft.state.get(replacement_field)
                    is not arguments["receives_benefits"]
                ):
                    return "rejected"
            elif replacement_field is not None:
                if status != "success" or replacement_field not in draft.state:
                    return "rejected"
                if replacement_field == "service_area" and not (
                    draft.state["service_area"].get("outcome")
                    in {"exact_match", "unserved"}
                    and draft.state["service_area"].get("location")
                ):
                    return "rejected"
                if case_tool and not (
                    saved_case.get("is_eligible") is True
                    and saved_case.get("legal_problem_code")
                ):
                    return "rejected"
            return "saved"

        outcome = await caller_stop.bounded_final_answer(
            record(), caller_stop.FINAL_ANSWER_HANDLER_SECONDS, "handler"
        )
        if outcome != "saved":
            return outcome or "failed"
        if retain_income and "income" in before:
            # The correction is unverified and no revised roster will be
            # confirmed. Keep earlier income with the existing roster.
            draft.state["income"] = before["income"]
        changed = {
            key
            for key in before.keys() | draft.state.keys()
            if key not in before
            or key not in draft.state
            or before[key] != draft.state[key]
        }
        if any(
            key in self.state
            and (key not in before or self.state[key] != before[key])
            or key in before
            and key not in self.state
            for key in changed
        ):
            return "rejected"
        for key in changed:
            if key in draft.state:
                self.state[key] = copy.deepcopy(draft.state[key])
            else:
                self.state.pop(key, None)
        return "saved"

    async def _speak_stop_frame(self, frame: TTSSpeakFrame) -> None:
        if (
            isinstance(frame, StopClarificationSpeakFrame)
            and self._transcript_handler is not None
        ):
            await self._transcript_handler.save_assistant_tts(frame.text)
        await self._llm.push_frame(frame)

    async def _resume_scripted_intake_prompt(self) -> bool:
        if self.current_node == "record_language" and not self.state.get("language"):
            if self._opening_tts_prompts is None:
                for frame in language_selection_resume_frames(self):
                    await self._llm.push_frame(frame)
            else:
                # Audio completion is downstream of this LLM turn. Return first;
                # switching voices before the first completion closes its socket.
                self._interrupt_opening_tts()
                self._track_language_resume_task(
                    asyncio.create_task(resume_language_selection_audio(self))
                )
            return True
        if self.current_node == case_type.ISSUE_NODE:
            language = self.state.get("language", {}).get("language", "English")
            await self._llm.push_frame(TTSSpeakFrame(case_type.issue_prompt(language)))
            return True
        if self.current_node == "record_service_area":
            pending = self.state.get(SERVICE_AREA_PENDING_KEY)
            if pending:
                await self._readback_say(readback_action(pending["prompt"]), self)
            else:
                self.readback_turns.reset()
                language = self.state.get("language", {}).get("language", "English")
                await self._llm.push_frame(
                    TTSSpeakFrame(service_area_question((), language))
                )
            return True
        if prompt := self.readback_turns.pending_prompt(self.current_node):
            await self._readback_say(readback_action(prompt), self)
            return True
        return False

    async def _readback_say(self, action: ActionConfig, _flow: FlowManager) -> None:
        # Same audio path as Flows' tts_say; only these app-issued frames carry a
        # unique ID that can authorize a reply, independent of their text.
        assert self.current_node is not None
        await self.worker.queue_frame(
            self.readback_turns.issue(self.current_node, action["text"])
        )

    async def _set_node(
        self, node_id: str, node_config: NodeConfig, *, via: str | None = None
    ) -> None:
        stop = getattr(self._llm, "caller_stop", None)
        if via is not None and stop is not None and stop.ending:
            return
        self.readback_turns.reset()
        self._active_answer_handlers = {}
        node_config = prepare_node(node_config, self.state)
        # FlowManager's bare LLMService annotation defaults to the base adapter,
        # but its runtime value can use a concrete adapter like OpenAI's.
        llm = cast(object, self._llm)
        if isinstance(llm, AllLLMService):
            llm._intake_language = self.state.get("language", {}).get(
                "language", "English"
            )
        if node_id == case_type.ISSUE_NODE:
            language = self.state.get("language", {}).get("language", "English")
            node_config = case_type.initial_node(node_config, language)
        elif node_id == "record_adverse_parties":
            node_config = case_type.with_correction_tool(node_config)
        if self._flow_context_ready_event is not None:
            self._flow_context_ready_event.clear()

        transition_mute = getattr(self, "_transition_mute", None)
        farewell_text = terminal_farewell_text(node_config)
        if farewell_text is not None:
            if transition_mute is not None:
                transition_mute.disarm()
            # Install the terminal node without Flows' deferred post-action
            # handler: FlowManager awaits pre_actions (tts_say) before
            # registering post_actions, missing the first BotStoppedSpeakingFrame.
            # Queue both frames without waiting on the LLM that's settling a stop.
            terminal_node = cast(
                NodeConfig,
                {**node_config, "pre_actions": [], "post_actions": []},
            )
            await super()._set_node(node_id, terminal_node, via=via)
            if stop is None or not stop.ending or node_id == CALLER_ENDED_NODE:
                voice = (
                    self.state.get("tts_voice")
                    if self._opening_tts_prompts is not None
                    else None
                )
                await self.worker.queue_frames(farewell_frames(farewell_text, voice))
            return

        if via is not None and transition_mute is not None:
            # Hold mute past FunctionCallResultFrame until the bot starts
            # speaking the new prompt so trailing speech cannot leak across nodes.
            transition_mute.arm()

        post_context_actions = cast(
            list[ActionConfig] | None, node_config.get("post_context_actions")
        )
        try:
            if not post_context_actions:
                await super()._set_node(node_id, node_config, via=via)
                return

            for action in post_context_actions:
                self._register_action_from_config(action)

            context_node = {**node_config, "pre_actions": []}
            await super()._set_node(node_id, cast(NodeConfig, context_node), via=via)
            await self._execute_actions(pre_actions=post_context_actions)
        except Exception:
            if transition_mute is not None:
                transition_mute.disarm()
            raise

    def _build_state_context_message(self) -> dict | None:
        return context_message(self.state)

    async def _update_llm_context(
        self,
        role_message,
        role_messages,
        task_messages,
        functions,
        strategy=None,
    ):
        effective_task_messages = list(task_messages)

        case_question = any(
            message.get("content", "").startswith(case_type.TASK_MARKER)
            for message in effective_task_messages
            if isinstance(message, dict)
        )
        if not case_question:
            state_context_message = self._build_state_context_message()
            if state_context_message is not None:
                effective_task_messages.insert(0, state_context_message)

        if effective_task_messages:
            # Chat templates handle one explicit current task more reliably
            # than several developer messages without a user turn after RESET.
            effective_task_messages = [
                {
                    "role": "user",
                    "content": "\n\n".join(
                        message.get("content", "")
                        for message in effective_task_messages
                    ),
                }
            ]

        try:
            await super()._update_llm_context(
                role_message,
                role_messages,
                effective_task_messages,
                functions,
                strategy,
            )
        finally:
            if self._flow_context_ready_event is not None:
                self._flow_context_ready_event.set()


class TranscriptHandler:
    """Handles real-time transcript processing and output.

    Maintains a list of conversation messages and outputs them either to a log
    or to a file as they are received. Each message includes its timestamp and role.
    """

    def __init__(self, output_file: str | None = None):
        self.output_file: str | None = output_file
        logger.debug(
            f"""TranscriptHandler initialized {"with output_file=" + output_file if output_file else "with log output only"}"""
        )

    async def save_transcript_message(
        self, role: str, content: str, timestamp: str = ""
    ):
        timestamp_str = f"""[{timestamp}] """ if timestamp else ""
        line = f"""{timestamp_str}{role}: {content}"""

        logger.debug(f"""Transcript: {line}""")

        if self.output_file:
            try:
                async with aiofiles.open(self.output_file, "a", encoding="utf-8") as f:
                    await f.write(line + "\n")
            except Exception as e:  # noqa: BLE001 - transcript logging is best effort
                logger.error(f"""Error saving transcript message to file: {e}""")

    async def save_assistant_tts(self, content: str) -> None:
        if not content or not content.strip():
            return

        timestamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        await self.save_transcript_message("assistant", content, timestamp)

    async def on_user_transcript(
        self, aggregator, strategy, message: UserTurnStoppedMessage
    ):
        await self.save_transcript_message(
            "user", message.content or "", message.timestamp
        )

    async def on_assistant_transcript(
        self, aggregator, message: AssistantTurnStoppedMessage
    ):
        if not message.content or not message.content.strip():
            return
        await self.save_transcript_message(
            "assistant", message.content, message.timestamp
        )


class IdleRetryHandler:
    """Tracks idle reminders and returns the next frames to queue."""

    def __init__(
        self, prompts: NodePrompts | None = None, prompt_prefix: str = "idle_retry"
    ):
        self._retry_count = 0
        self._prompts = prompts or NodePrompts()
        self._prompt_prefix = prompt_prefix

    def reset(self) -> None:
        self._retry_count = 0

    def next_frames(self, language: str) -> list[TTSSpeakFrame | EndFrame]:
        self._retry_count += 1

        if self._retry_count == 1:
            msg = self._prompts.get_spoken_prompt(
                f"{self._prompt_prefix}_first", language
            )
            return [TTSSpeakFrame(msg, append_to_context=False)]

        if self._retry_count == 2:
            msg = self._prompts.get_spoken_prompt(
                f"{self._prompt_prefix}_second", language
            )
            return [TTSSpeakFrame(msg, append_to_context=False)]

        goodbye = self._prompts.get_spoken_prompt(
            f"{self._prompt_prefix}_goodbye", language
        )

        return [TTSSpeakFrame(goodbye, append_to_context=False), EndFrame()]


class AdaptiveIdleTimeout:
    """Extends the user idle timeout after longer assistant turns."""

    def __init__(
        self,
        base_timeout_secs: float,
        max_timeout_secs: float,
        words_per_extra_second: float,
    ):
        self.base_timeout_secs = base_timeout_secs
        self.max_timeout_secs = max(base_timeout_secs, max_timeout_secs)
        self.words_per_extra_second = max(words_per_extra_second, 1.0)

    def timeout_for_content(self, content: str) -> float:
        word_count = len(content.split())
        extra_timeout_secs = min(
            self.max_timeout_secs - self.base_timeout_secs,
            float(int(word_count / self.words_per_extra_second)),
        )
        return self.base_timeout_secs + extra_timeout_secs


async def bot(runner_args: RunnerArguments):
    """Main bot entry point for Daily local and Pipecat Cloud runtimes."""
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    logger.info(
        f"""Inbound bot invoked. body_type={type(runner_args.body).__name__}, body_keys={sorted(body.keys())}, room_url_present={bool(getattr(runner_args, "room_url", None))}"""
    )

    def build_daily_participant_initializer(log_message: str):
        async def configure_daily_transport(transport, worker, flow_manager, call_id):
            flow_initialized = False

            @transport.event_handler("on_first_participant_joined")
            async def on_first_participant_joined(transport, participant):
                nonlocal flow_initialized
                if flow_initialized:
                    return

                flow_initialized = True
                logger.info(log_message.format(call_id=call_id))
                schedule_flow_initialization(flow_manager, node_start(), call_id)

        return configure_daily_transport

    if not looks_like_daily_dialin_body(body):
        logger.info(
            "No Daily dial-in metadata detected; starting standard Pipecat Cloud WebRTC session."
        )
        transport = DailyTransport(
            getattr(runner_args, "room_url", ""),
            getattr(runner_args, "token", ""),
            "VLAS Intake Bot",
            params=DailyParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        )
        if ev_is_true("ENABLE_AUDIO_RECORDING"):
            configure_daily_recording(
                transport, getattr(runner_args, "room_url", ""), get_ev("DAILY_API_KEY")
            )
        await run_bot(
            transport,
            call_id="sandbox-session",
            caller_phone_number="",
            handle_sigint=runner_args.handle_sigint,
            configure_transport=build_daily_participant_initializer(
                "First Daily WebRTC participant joined call {call_id}"
            ),
        )
        return

    try:
        request = DailyDialinRequest.model_validate(normalize_daily_dialin_body(body))
    except (ValidationError, ValueError):
        logger.error(
            "Invalid Daily dial-in request. Use Pipecat Cloud's official DailyDialinRequest format with dialin_settings, daily_api_key, and daily_api_url."
        )
        return

    daily_dialin_settings = DailyDialinSettings(
        call_id=request.dialin_settings.call_id,
        call_domain=request.dialin_settings.call_domain,
    )

    caller_phone_number = request.dialin_settings.From or ""
    call_id = request.dialin_settings.call_id

    transport = DailyTransport(
        getattr(runner_args, "room_url", ""),
        getattr(runner_args, "token", ""),
        "VLAS Intake Bot",
        params=DailyParams(
            api_key=request.daily_api_key,
            api_url=request.daily_api_url,
            dialin_settings=daily_dialin_settings,
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    )

    if ev_is_true("ENABLE_AUDIO_RECORDING"):
        configure_daily_recording(
            transport, getattr(runner_args, "room_url", ""), request.daily_api_key
        )

    configure_daily_transport = build_daily_participant_initializer(
        "First PSTN participant joined call {call_id}"
    )

    async def configure_daily_transport_with_dialin_error(
        transport, worker, flow_manager, call_id
    ):
        await configure_daily_transport(transport, worker, flow_manager, call_id)

        @transport.event_handler("on_dialin_error")
        async def on_dialin_error(transport, data):
            logger.error(f"""Dial-in error: {data}""")
            await worker.cancel()

    await run_bot(
        transport,
        call_id,
        caller_phone_number,
        runner_args.handle_sigint,
        configure_transport=configure_daily_transport_with_dialin_error,
    )


def _get_flux_settings(call_id: str) -> dict:
    default_eager_eot = "0.3" if call_id.startswith("ws-test") else "0.6"
    # Deepgram Flux requires eot_threshold to be between 0.5 and 1.0; 0.5 is
    # the most eager valid value for responsive websocket test calls.
    default_eot = "0.5" if call_id.startswith("ws-test") else "0.6"
    default_eot_timeout = "1500" if call_id.startswith("ws-test") else "800"
    default_min_conf = "0.1" if call_id.startswith("ws-test") else "0.5"
    return {
        "eager_eot_threshold": float(
            get_ev("DEEPGRAM_FLUX_EAGER_EOT_THRESHOLD", default_eager_eot)
        ),
        "eot_threshold": float(get_ev("DEEPGRAM_FLUX_EOT_THRESHOLD", default_eot)),
        "eot_timeout_ms": int(
            get_ev("DEEPGRAM_FLUX_EOT_TIMEOUT_MS", default_eot_timeout)
        ),
        "min_confidence": float(
            get_ev("DEEPGRAM_FLUX_MIN_CONFIDENCE", default_min_conf)
        ),
    }


def build_context_aggregator(
    *,
    user_idle_timeout_secs: float,
    external_turn_stop_timeout_secs: float,
    strict_user_muting: bool = False,
    user_waiting_timeout_secs: float = 0,
    transition_mute_strategy: NodeTransitionMuteStrategy | None = None,
) -> LLMContextAggregatorPair:
    """Build the shared user/assistant context pair for audio and text runtimes."""
    context = LLMContext()
    user_mute_strategies: list[Any] = [FunctionCallUserMuteStrategy()]
    if transition_mute_strategy is not None:
        user_mute_strategies.append(transition_mute_strategy)
    if strict_user_muting:
        user_mute_strategies.append(AlwaysUserMuteStrategy())
    return LLMContextAggregatorPair(
        context,
        assistant_params=LLMAssistantAggregatorParams(),
        user_params=LLMUserAggregatorParams(
            user_mute_strategies=user_mute_strategies,
            user_idle_timeout=user_idle_timeout_secs,
            user_waiting_timeout=user_waiting_timeout_secs,
            user_turn_strategies=UserTurnStrategies(
                start=[ExternalUserTurnStartStrategy()],
                # Pipecat 1.15+ defaults to StrategyMode.ALL: a second stop
                # strategy would also have to decide before the turn can end.
                stop=[
                    ExternalUserTurnStopStrategy(
                        timeout=external_turn_stop_timeout_secs
                    )
                ],
            ),
        ),
    )


def register_waiting_reassurance(
    user: LLMUserAggregator,
    get_language: Callable[[], str],
    queue_frame: Callable[[TTSSpeakFrame], Awaitable[None]],
) -> None:
    """Speak at most once while one or more async tools are in flight."""
    work_ids: set[str] = set()
    reassured = False
    prompts = NodePrompts()

    @user.event_handler("on_before_process_frame")
    async def track_waiting_work(aggregator: LLMUserAggregator, frame: Frame) -> None:
        nonlocal reassured
        if isinstance(frame, BackgroundWorkStartedFrame):
            work_ids.add(frame.work_id)
        elif isinstance(frame, BackgroundWorkFinishedFrame):
            work_ids.discard(frame.work_id)
            if not work_ids:
                reassured = False

    @user.event_handler("on_user_waiting")
    async def reassure(aggregator: LLMUserAggregator) -> None:
        nonlocal reassured
        if not work_ids or reassured:
            return
        reassured = True
        text = prompts.get_spoken_prompt(
            "classifier_waiting_reassurance", get_language()
        )
        await queue_frame(TTSSpeakFrame(text, append_to_context=False))


@dataclass(frozen=True)
class _IntakeChatTarget:
    model: str
    base_url: str
    api_key: str = field(repr=False)
    service_tier: str | None = None
    project: str | None = None


def _app_owned_case_tool(context: LLMContext) -> str | None:
    tools = _tools_by_name(context)
    for name in (case_type.ANSWER_TOOL, case_type.ISSUE_TOOL):
        if name in tools:
            return name
    return None


async def _dispatch_case_turn(llm, context: LLMContext, tool_name: str) -> None:
    await llm.run_function_calls(
        [
            FunctionCallFromLLM(
                context=context,
                tool_call_id=f"case-turn-{uuid.uuid4().hex[:8]}",
                function_name=tool_name,
                arguments={},
            )
        ]
    )


class AllLLMService(OpenAILLMService):
    """Bedrock Mantle OpenAI-compatible intake LLM service.

    Retains provider-compatibility safeguards needed to stream tool calls safely
    (normalization, metadata logging, markup sanitizing, and bounded retry).
    All intake questions and answers are owned by the model and Flows prompts.
    """

    _markup_context: LLMContext | None = None
    _markup_buffer: str = ""
    _telemetry: Any = None
    _intake_language: str = "English"
    _intake_chat_target: _IntakeChatTarget | None = None
    _response_dispatched: bool = False
    _readback_turns: ReadbackTurns | None = None

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("run_in_parallel", False)
        super().__init__(**kwargs)
        self._tool_markup_sanitizer = ToolMarkupSanitizer()
        self.caller_stop = CallerStopTurn()
        self._intake_tool_batch_last: dict[str, bool] = {}
        self.uncommitted_response_text = ""
        self.rejected_response_text = ""

    def reset_response_diagnostics(self) -> None:
        self.uncommitted_response_text = ""
        self.rejected_response_text = ""

    def _observe_response_text(self, text: str) -> None:
        self.uncommitted_response_text += text

    def _remember_rejected_response_text(self) -> None:
        if self.uncommitted_response_text:
            self.rejected_response_text = self.uncommitted_response_text

    async def run_function_calls(self, function_calls) -> None:
        calls = list(function_calls)
        self._response_dispatched = bool(calls)
        if self.caller_stop.collect(calls):
            return
        if self._readback_turns is not None:
            self._readback_turns.remember_calls(calls, TURN_EVIDENCE_TOOLS)
        for index, call in enumerate(calls):
            self._intake_tool_batch_last[call.tool_call_id] = index == len(calls) - 1
        await super().run_function_calls(calls)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if self.caller_stop.ending and isinstance(frame, (LLMTextFrame, ErrorFrame)):
            return
        if direction == FrameDirection.DOWNSTREAM:
            if (
                self.caller_stop.ending
                and isinstance(frame, InterruptionFrame)
                and not isinstance(frame, TransitionStopInterruptionFrame)
            ):
                # Some transports also clear their remote playout buffer on an
                # interruption, independently of local audio frame protection.
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                self._tool_markup_sanitizer = ToolMarkupSanitizer()
            sanitizer = self._tool_markup_sanitizer
            if isinstance(frame, LLMTextFrame):
                frame.text = sanitizer.feed(frame.text)
                if not frame.text:
                    return
            elif isinstance(frame, LLMFullResponseEndFrame):
                remaining = sanitizer.feed("", final=True)
                if remaining:
                    await super().push_frame(LLMTextFrame(remaining), direction)
        await super().push_frame(frame, direction)

    async def _push_llm_text(self, text: str) -> None:
        if self._markup_context is None:
            await super()._push_llm_text(text)
            return
        # Keep prose until markup, too, has been validated. A failed attempt
        # cannot retract text already spoken to the caller.
        self._markup_buffer += text

    async def get_chat_completions(self, context: LLMContext) -> Any:
        stream = await super().get_chat_completions(context)
        return validated_response_stream(
            log_llm_response(
                stream,
                call_id=(
                    self._telemetry.call_id if self._telemetry is not None else ""
                ),
                model=str(self._settings.model),
            ),
            observe_text=self._observe_response_text,
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        with protected_caller_reply(frame, self.caller_stop):
            await super().process_frame(frame, direction)

    async def _process_context(self, context: LLMContext) -> None:
        if self._speculation_gate.is_speculating:
            await self._process_context_with_markup_fallback(context)
            return
        await self.caller_stop.process(
            context, self._process_context_with_markup_fallback
        )

    async def _process_context_with_markup_fallback(self, context: LLMContext) -> None:
        """Retry a rejected inference once with the same facts, never repaired arguments."""
        code = "unusable_response"
        for attempt in range(2):
            self._response_dispatched = False
            self.uncommitted_response_text = ""
            try:
                await self._process_response_attempt(context)
                self.uncommitted_response_text = ""
                return
            except (
                UnsupportedToolStreamError,
                UnusableLLMResponseError,
                OpenAIAPIError,
            ) as error:
                code = (
                    str(error)
                    if isinstance(
                        error, (UnsupportedToolStreamError, UnusableLLMResponseError)
                    )
                    else type(error).__name__
                )
                self._remember_rejected_response_text()
                if isinstance(error, OpenAIAPIError):
                    logger.warning(
                        "AllLLM response rejected: attempt={} reason={} status={} detail={}",
                        attempt + 1,
                        code,
                        getattr(error, "status_code", None),
                        str(error),
                    )
                else:
                    logger.warning(
                        "AllLLM response rejected: attempt={} reason={}",
                        attempt + 1,
                        code,
                    )
                if self._telemetry is not None:
                    self._telemetry.record_fallback("llm_response_rejected")
                case_tool = _app_owned_case_tool(context)
                if case_tool:
                    if not self._response_dispatched:
                        await _dispatch_case_turn(self, context, case_tool)
                    return
                # Never replay a batch that may already have produced effects.
                # Permanent provider errors (e.g. auth) are not repaired by retry.
                status = getattr(error, "status_code", None)
                if self._response_dispatched or (
                    status is not None and status < 500 and status != 429
                ):
                    break
                if isinstance(error, OpenAIAPIError) and attempt == 0:
                    await asyncio.sleep(0.05)
        if self.caller_stop.ending:
            # Settlement must distinguish a failed inference from a successful
            # attempt that decided not to propose a write.
            raise RuntimeError(f"Final answer inference failed: {code}")
        message = (
            "Lo siento, tengo un problema técnico al procesar la respuesta. Por favor, inténtelo de nuevo en un momento."
            if self._intake_language == "Spanish"
            else "I'm sorry, I'm having a technical problem processing the response. Please try again in a moment."
        )
        await self.push_error(
            error_msg=f"LLM response failed after bounded recovery: {code}"
        )
        await super()._push_llm_text(message)

    def _finish_markup_buffering(self) -> str:
        buffer = self._markup_buffer
        self._markup_context = None
        self._markup_buffer = ""
        return buffer

    async def _process_response_attempt(self, context: LLMContext) -> None:
        case_tool = _app_owned_case_tool(context)
        self._markup_context = context
        self._markup_buffer = ""
        try:
            logger.info(
                "Conversational LLM request: call_id={} model={}",
                self._telemetry.call_id if self._telemetry is not None else "",
                self._settings.model,
            )
            await super()._process_context(context)
        finally:
            buffer = self._finish_markup_buffering()

        language_step = "record_language" in _tools_by_name(context)
        if case_tool and self._response_dispatched:
            return  # The interaction layer owns the only spoken question here.
        if not buffer or (start := find_tool_markup_start(buffer, final=True)) is None:
            if case_tool:
                await _dispatch_case_turn(self, context, case_tool)
            elif buffer:
                # Re-asks on record_language must switch TTS voice between English
                # and Spanish instead of reading Spanish in the English voice.
                if (
                    language_step
                    and await self.caller_stop.maybe_resume_scripted_prompt()
                ):
                    return
                await super()._push_llm_text(buffer)
            return
        if self._response_dispatched:
            raise UnusableLLMResponseError("mixed_native_and_markup")
        parsed = parse_json_tool_markup(buffer[start:])
        if parsed is not None:
            name, arguments = parsed
            if name in _tools_by_name(context):
                if start and not case_tool and not language_step:
                    await super()._push_llm_text(buffer[:start])
                logger.info("AllLLM recovered unparsed tool-call markup for {}", name)
                await self.run_function_calls(
                    [
                        FunctionCallFromLLM(
                            context=context,
                            tool_call_id=f"all-llm-markup-{uuid.uuid4().hex[:8]}",
                            function_name=name,
                            arguments=arguments,
                        )
                    ]
                )
                return
        if case_tool:
            await _dispatch_case_turn(self, context, case_tool)
            return
        raise UnusableLLMResponseError("unparseable_tool_markup")


_CLASSIFIER_CAPACITY = asyncio.Semaphore(4)


def _validate_mantle_endpoint(base_url: str) -> str:
    endpoint = urlsplit(base_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError(f"Invalid Bedrock Mantle base URL: {base_url!r}")
    if (
        endpoint.hostname.startswith("bedrock-mantle.")
        and endpoint.path.rstrip("/") != "/openai/v1"
    ):
        raise ValueError(
            "Gemma 4 on Bedrock Mantle requires the regional /openai/v1 route"
        )
    return base_url


def _bedrock_mantle_base_url() -> str:
    return _validate_mantle_endpoint(get_bedrock_mantle_base_url())


def _bedrock_llm_model(model: str | None = None) -> str:
    if model is not None:
        return model
    return get_ev("BEDROCK_LLM_MODEL", DEFAULT_BEDROCK_MODEL).strip()


def _bedrock_service_tier() -> str:
    return get_ev("BEDROCK_SERVICE_TIER", DEFAULT_BEDROCK_SERVICE_TIER).strip()


def _bedrock_project_id() -> str:
    return get_bedrock_project_id()


def _build_conversational_llm(model: str | None = None) -> AllLLMService:
    api_key = require_ev("AWS_BEARER_TOKEN_BEDROCK")
    base_url = _bedrock_mantle_base_url()
    resolved_model = _bedrock_llm_model(model)
    service_tier = _bedrock_service_tier()
    project = _bedrock_project_id()
    settings = OpenAILLMService.Settings(
        model=resolved_model,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
    )
    llm = AllLLMService(
        api_key=api_key,
        base_url=base_url,
        project=project,
        service_tier=service_tier,
        settings=settings,
    )
    llm._intake_chat_target = _IntakeChatTarget(
        model=resolved_model,
        base_url=base_url,
        api_key=api_key,
        service_tier=service_tier,
        project=project,
    )
    return llm


@asynccontextmanager
async def open_case_classifier(
    llm: Any, *, stubbed: bool = False
) -> AsyncGenerator[GemmaCaseClassifier | None]:
    """Own a dedicated nonstreaming classifier client on the conversational target."""
    if stubbed:
        yield None
        return
    target = getattr(llm, "_intake_chat_target", None)
    if not isinstance(target, _IntakeChatTarget):
        raise TypeError(
            "Case classifier requires an initialized Bedrock Mantle conversational target"
        )
    _validate_mantle_endpoint(target.base_url)
    async with AsyncOpenAI(
        api_key=target.api_key,
        base_url=target.base_url,
        project=target.project,
        max_retries=0,
    ) as client:
        yield GemmaCaseClassifier(
            OpenAIClassifierChat(
                client,
                target.model,
                capacity=_CLASSIFIER_CAPACITY,
                service_tier=target.service_tier,
            )
        )


def register_intake_persistence(
    worker: PipelineWorker, flow_manager: FlowManager, telemetry: TelemetryRecorder
) -> None:
    """Save once through the production pipeline-finished hook."""

    @worker.event_handler("on_pipeline_finished")
    async def on_pipeline_finished(worker, frame):
        telemetry.record_completion()
        await save_state_to_json(flow_manager.state)
        ls_result = await save_intake_legalserver(flow_manager.state)
        if ls_result.overall == LegalServerOverall.FAILED:
            logger.error(f"LegalServer save failed: {ls_result.message}")
        elif ls_result.overall == LegalServerOverall.DEGRADED:
            logger.warning(f"LegalServer save degraded: {ls_result.message}")
        elif ls_result.overall == LegalServerOverall.SKIPPED:
            logger.info(f"LegalServer save skipped: {ls_result.message}")
        else:
            logger.info(f"LegalServer save complete: {ls_result.message}")


async def run_bot(
    transport: BaseTransport,
    call_id: str,
    caller_phone_number: str,
    handle_sigint: bool,
    configure_transport: TransportSetup | None = None,
    user_idle_timeout_secs: float | None = None,
    strict_user_muting: bool = False,
    cancel_on_disconnect: bool = False,
    deepgram_mip_opt_in: bool = False,
):
    """
    Main function to set up and run the VLAS intake bot.

    Local WebSocket sessions opt into cancellation on disconnect because there
    is no peer left to consume queued output. Other transports keep draining.
    """
    async with AsyncExitStack() as exit_stack:
        exit_stack.enter_context(call_logging_context(call_id))

        if caller_phone_number:
            logger.info("Handling incoming call")

        flux_settings = _get_flux_settings(call_id)
        flux_eager_eot_threshold = flux_settings["eager_eot_threshold"]
        flux_eot_threshold = flux_settings["eot_threshold"]
        flux_eot_timeout_ms = flux_settings["eot_timeout_ms"]
        flux_min_confidence = flux_settings["min_confidence"]

        deepgram_api_key = require_ev("DEEPGRAM_API_KEY")
        flux_model = get_ev("DEEPGRAM_STT_MODEL", FLUX_MULTILINGUAL_MODEL)
        stt = IntakeFluxSTTService(
            api_key=deepgram_api_key,
            mip_opt_out=not deepgram_mip_opt_in,
            ttfs_p99_latency=float(get_ev("DEEPGRAM_STT_TTFS_P99_LATENCY", "0.35")),
            settings=IntakeFluxSTTService.Settings(
                model=flux_model,
                language_hints=(
                    [Language.EN, Language.ES]
                    if flux_model == FLUX_MULTILINGUAL_MODEL
                    else None
                ),
                eager_eot_threshold=flux_eager_eot_threshold,
                eot_threshold=flux_eot_threshold,
                eot_timeout_ms=flux_eot_timeout_ms,
                min_confidence=flux_min_confidence,
            ),
        )

        tts_voice = get_deepgram_tts_voice()
        tts = IntakeFluxTTSService(
            api_key=deepgram_api_key,
            mip_opt_out=not deepgram_mip_opt_in,
            settings=IntakeFluxTTSService.Settings(voice=tts_voice),
        )

        llm = _build_conversational_llm()
        classifier = await exit_stack.enter_async_context(open_case_classifier(llm))

        resolved_user_idle_timeout_secs = user_idle_timeout_secs
        if resolved_user_idle_timeout_secs is None:
            resolved_user_idle_timeout_secs = float(
                get_ev("USER_IDLE_TIMEOUT_SECS", "15.0")
            )

        external_turn_stop_timeout_secs = float(
            get_ev("EXTERNAL_TURN_STOP_TIMEOUT_SECS", "0.2")
        )
        waiting_timeout_secs = float(get_ev("USER_WAITING_TIMEOUT_SECS", "0"))
        transition_mute_strategy = NodeTransitionMuteStrategy(llm, llm.caller_stop)
        context_aggregator = build_context_aggregator(
            user_idle_timeout_secs=resolved_user_idle_timeout_secs,
            user_waiting_timeout_secs=waiting_timeout_secs,
            external_turn_stop_timeout_secs=external_turn_stop_timeout_secs,
            strict_user_muting=strict_user_muting,
            transition_mute_strategy=transition_mute_strategy,
        )

        logger.info(
            f"""Using user idle timeout of {resolved_user_idle_timeout_secs:.1f}s and external turn stop timeout of {external_turn_stop_timeout_secs:.2f}s for call {call_id}"""
        )

        adaptive_idle_timeout = AdaptiveIdleTimeout(
            base_timeout_secs=resolved_user_idle_timeout_secs,
            max_timeout_secs=float(
                get_ev(
                    "USER_IDLE_TIMEOUT_MAX_SECS",
                    str(max(resolved_user_idle_timeout_secs, 25.0)),
                )
            ),
            words_per_extra_second=float(
                get_ev("USER_IDLE_TIMEOUT_WORDS_PER_EXTRA_SECOND", "12.0")
            ),
        )

        transcript_handler = None
        if ev_is_true("ENABLE_TRANSCRIPTS"):
            transcript_file = None
            if ev_is_true("LOG_TO_FILE") and DEBUG:
                transcript_file = transcript_log_path(call_id)
                logger.info(f"""Logging transcript to file: {transcript_file}""")
            if DEBUG:
                transcript_handler = TranscriptHandler(output_file=transcript_file)

                context_aggregator.user().event_handler("on_user_turn_stopped")(
                    transcript_handler.on_user_transcript
                )

                context_aggregator.assistant().event_handler(
                    "on_assistant_turn_stopped"
                )(transcript_handler.on_assistant_transcript)

        output = transport.output()
        pipeline = Pipeline(
            [
                transport.input(),
                stt,  # Speech-To-Text
                context_aggregator.user(),
                llm,  # LLM
                tts,  # Text-To-Speech
                output,
                context_aggregator.assistant(),
            ]
        )

        enable_tail_worker = ev_is_true("ENABLE_TAIL_RUNNER")
        observers: list[Any] = []
        if not enable_tail_worker and ev_is_true("ENABLE_TAIL_OBSERVER"):
            from pipecat_tail import TailObserver

            observers.append(TailObserver())

        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=8000,
                audio_out_sample_rate=8000,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            idle_timeout_secs=None,
            observers=cast(Any, observers),
        )

        whisker_server: Any | None = None
        if ev_is_true("ENABLE_WHISKER"):
            from pipecat_whisker import WhiskerServer

            whisker_server = WhiskerServer()
            worker.add_observer(whisker_server.create_observer(worker))

            @worker.event_handler("on_pipeline_finished")
            async def _stop_whisker(_worker, _frame):
                await whisker_server.cancel()

        flow_manager = StateContextFlowManager(
            worker=worker,
            llm=cast(Any, llm),
            context_aggregator=context_aggregator,
            global_functions=[
                caller_ended_conversation,
                end_conversation,
            ],
        )
        flow_context_ready_event = asyncio.Event()
        flow_context_ready_event.set()
        flow_manager._flow_context_ready_event = flow_context_ready_event
        cast(Any, llm)._flow_context_ready_event = flow_context_ready_event

        flow_manager._node_dependencies = NodeDependencies(
            IntakeValidator(classifier), sms_service
        )
        flow_manager.state["call_id"] = call_id
        flow_manager.state["phone"] = caller_phone_number
        flow_manager.state["tts_voice"] = tts_voice
        flow_manager.state["_user_turn_started_count"] = 0
        flow_manager._transition_mute = transition_mute_strategy
        flow_manager.readback_turns.bind_output(output, tts=tts)
        llm_model = str(llm._settings.model)
        chat_target = getattr(llm, "_intake_chat_target", None)
        service_tier = chat_target.service_tier if chat_target is not None else None
        logger.info(
            "Conversational LLM configured: call_id={} provider=bedrock-mantle model={} service_tier={}",
            call_id,
            llm_model,
            service_tier,
        )
        telemetry = TelemetryRecorder(
            call_id=call_id, provider="bedrock-mantle", model=llm_model
        )
        flow_manager._telemetry = telemetry
        if isinstance(llm, AllLLMService):
            llm._telemetry = telemetry
        flow_manager._transcript_handler = transcript_handler
        pipeline_ready_event = asyncio.Event()
        flow_manager._pipeline_ready_event = pipeline_ready_event

        @worker.event_handler("on_pipeline_started")
        async def mark_pipeline_ready(_worker, _frame):
            pipeline_ready_event.set()

        opening_prompts: dict[str, asyncio.Future[bool]] = {}
        flow_manager._opening_tts_prompts = opening_prompts
        worker.add_reached_downstream_filter((TTSStoppedFrame,))

        @worker.event_handler("on_frame_reached_downstream")
        async def collect_tts_stopped(_worker, frame):
            if (
                isinstance(frame, TTSStoppedFrame)
                and frame.context_id is not None
                and (finished := opening_prompts.get(frame.context_id)) is not None
                and not finished.done()
            ):
                finished.set_result(True)

        idle_retry_handler = IdleRetryHandler()
        empty_turn_retry_handler = IdleRetryHandler(prompt_prefix="empty_turn_retry")
        turn_started_at: float | None = None

        async def queue_idle_frames_with_transcript(
            frames: list[TTSSpeakFrame | EndFrame],
        ) -> None:
            for frame in frames:
                if isinstance(frame, TTSSpeakFrame):
                    if transcript_handler is not None:
                        await transcript_handler.save_assistant_tts(frame.text)
                    if not flow_manager.state.get("language"):
                        # Recovery before language selection is scripted in English.
                        frame = OpeningSpeakFrame(
                            text=frame.text,
                            append_to_context=frame.append_to_context,
                            voice=tts_voice,
                            is_current=lambda: not flow_manager.state.get("language"),
                        )
                await worker.queue_frame(frame)

        if waiting_timeout_secs > 0:
            register_waiting_reassurance(
                context_aggregator.user(),
                lambda: flow_manager.state.get("language", {}).get(
                    "language", "English"
                ),
                worker.queue_frame,
            )

        @context_aggregator.user().event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal turn_started_at
            turn_started_at = datetime.now(UTC).timestamp()
            flow_manager.state["_user_turn_started_count"] = (
                flow_manager.state.get("_user_turn_started_count", 0) + 1
            )
            flow_manager._interrupt_opening_tts()
            idle_retry_handler.reset()

        @context_aggregator.user().event_handler("on_user_turn_stopped")
        async def on_empty_user_turn_recovery(
            aggregator, strategy, message: UserTurnStoppedMessage
        ):
            if not message.content or not message.content.strip():
                logger.warning(
                    f"""Empty user turn detected for call {call_id}; triggering empty-turn recovery"""
                )
                language = flow_manager.state.get("language", {}).get(
                    "language", "English"
                )
                await queue_idle_frames_with_transcript(
                    empty_turn_retry_handler.next_frames(language)
                )
            else:
                empty_turn_retry_handler.reset()

        @context_aggregator.user().event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            language = flow_manager.state.get("language", {}).get("language", "English")
            await queue_idle_frames_with_transcript(
                idle_retry_handler.next_frames(language)
            )

        @context_aggregator.assistant().event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(
            aggregator, message: AssistantTurnStoppedMessage
        ):
            nonlocal turn_started_at
            if turn_started_at is not None:
                telemetry.record_turn_latency(
                    datetime.now(UTC).timestamp() - turn_started_at
                )
                turn_started_at = None
            timeout_secs = adaptive_idle_timeout.timeout_for_content(message.content)
            if timeout_secs > resolved_user_idle_timeout_secs:
                logger.debug(
                    f"""Extending user idle timeout to {timeout_secs:.1f}s after assistant turn with {len(message.content.split())} words"""
                )
            await worker.queue_frame(UserIdleTimeoutUpdateFrame(timeout=timeout_secs))

        if configure_transport is not None:
            await configure_transport(transport, worker, flow_manager, call_id)

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info(f"""Client disconnected for call {call_id}""")
            flow_manager._interrupt_opening_tts()
            initialization_task = getattr(flow_manager, "_initialization_task", None)
            if initialization_task is not None and not initialization_task.done():
                initialization_task.cancel()
            if cancel_on_disconnect:
                # A closed local WebSocket has no listener for queued output.
                # EndFrame can wait forever behind a stalled provider request;
                # CancelFrame interrupts processing and tears down the services.
                await worker.cancel(reason="WebSocket client disconnected")
            else:
                await worker.stop_when_done()

        register_intake_persistence(worker, flow_manager, telemetry)

        _llm_error_count = 0
        _last_llm_error_time = 0.0

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, error):
            nonlocal _llm_error_count, _last_llm_error_time
            transition_mute_strategy.disarm()
            error_name = type(error).__name__
            error_msg = str(error)
            logger.warning(
                f"Pipeline error in call {call_id}: {error_name}: {error_msg}"
            )
            error_name_lower = error_name.lower()
            error_msg_lower = error_msg.lower()
            if isinstance(
                error,
                (
                    OpenAIAPIError,
                    OpenAIRateLimitError,
                    APIConnectionError,
                    APITimeoutError,
                ),
            ) or (
                "completion" in error_msg_lower
                or "llm" in error_name_lower
                or "openai" in error_name_lower
            ):
                now = datetime.now(UTC).timestamp()
                if now - _last_llm_error_time < 30.0:
                    _llm_error_count += 1
                else:
                    _llm_error_count = 1
                _last_llm_error_time = now
                if _llm_error_count >= 3:
                    logger.error(
                        f"Too many LLM completion errors ({_llm_error_count}) in call {call_id}; ending call"
                    )
                    language = flow_manager.state.get("language", {}).get(
                        "language", "English"
                    )
                    if language == "Spanish":
                        msg = "Lo siento, tenemos problemas técnicos. Por favor, intente llamar de nuevo más tarde. ¡Gracias y adiós!"
                    else:
                        msg = "I'm sorry, we are experiencing technical difficulties. Please try calling again later. Thank you and goodbye!"
                    await worker.queue_frames(
                        [
                            TTSSpeakFrame(msg),
                            EndFrame(),
                        ]
                    )

        try:
            runner = WorkerRunner(handle_sigint=handle_sigint, force_gc=True)
            if enable_tail_worker:
                from pipecat_tail import TailWorker

                await runner.add_workers(worker, TailWorker(worker))
            else:
                await runner.add_workers(worker)
            if whisker_server is not None:
                await runner.add_workers(whisker_server)
            await runner.run()
        finally:
            flow_manager._interrupt_opening_tts()
            pending_tasks = [
                task
                for task in (
                    getattr(flow_manager, "_initialization_task", None),
                    *getattr(flow_manager, "_language_resume_tasks", ()),
                )
                if task is not None
            ]
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
