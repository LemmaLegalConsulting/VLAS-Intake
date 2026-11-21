import ast
import asyncio
import inspect
import json
import re
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, ClassVar, cast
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
from pipecat.flows import ActionConfig, ContextStrategy, FlowManager, NodeConfig
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallResultProperties,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserIdleTimeoutUpdateFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.runner.types import DailyDialinRequest, RunnerArguments
from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.tts import DeepgramTTSService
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

from intake_bot.all_llm_response import (
    UnusableLLMResponseError,
    parse_json_tool_markup,
    validated_response_stream,
)
from intake_bot.models.legalserver import LegalServerOverall
from intake_bot.nodes import case_type
from intake_bot.nodes.nodes import (
    GUIDED_INTAKE_STATE_KEY,
    NodeDependencies,
    caller_ended_conversation,
    end_conversation,
    node_start,
    sms_service,
)
from intake_bot.nodes.utils import save_state_to_json
from intake_bot.nodes.validator import IntakeValidator

# PIPECAT_TOOL_STREAM_WORKAROUND TODO(remove): see the module's deletion checklist.
from intake_bot.pipecat_tool_stream_workaround import (
    UnsupportedToolStreamError,
    normalize_tool_stream,
)
from intake_bot.services.gemma_classifier import (
    GemmaCaseClassifier,
    OpenAIClassifierChat,
)
from intake_bot.services.legalserver import save_intake_legalserver
from intake_bot.telemetry import TelemetryRecorder
from intake_bot.tool_markup import ToolMarkupSanitizer, find_tool_markup_start
from intake_bot.utils.call_logging import call_logging_context, transcript_log_path
from intake_bot.utils.daily_dialin import (
    looks_like_daily_dialin_body,
    normalize_daily_dialin_body,
)
from intake_bot.utils.ev import ev_is_true, get_deepgram_tts_voices, get_ev, require_ev
from intake_bot.utils.globals import DEBUG
from intake_bot.utils.llm_response_logging import log_llm_response
from intake_bot.utils.node_prompts import NodePrompts

TransportSetup = Callable[
    [BaseTransport, PipelineWorker, FlowManager, str], Awaitable[None]
]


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


class StateContextFlowManager(FlowManager):
    _transcript_handler: Any = None
    _telemetry: TelemetryRecorder | None = None
    _pipeline_ready_event: asyncio.Event | None = None
    _flow_context_ready_event: asyncio.Event | None = None
    _llm_prompt_profile: str | None = None
    _phone_llm_role_message: str = ""
    _phone_llm_active_tool_names: frozenset[str] = frozenset()
    _tts_stopped_queue: asyncio.Queue[None] | None = None
    _tts_stopped_sequence: int = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if isinstance(self._llm, AllLLMService):
            self._llm_prompt_profile = "all_llm"

        def with_flow_manager(
            handler: Callable[[dict], Awaitable[None]],
        ) -> Callable[[dict, FlowManager], Awaitable[None]]:
            async def handle_action(action: dict, flow_manager: FlowManager) -> None:
                await handler(action)

            return handle_action

        # Pipecat 1.15 warns about its own single-argument built-in handlers.
        # Adapt only those legacy signatures; leave fixed versions and custom
        # handlers alone, and retain Pipecat's action sequencing/completion.
        for action_type in ("tts_say", "end_conversation", "function"):
            handler = self._action_manager._action_handlers[action_type]
            if len(inspect.signature(handler).parameters) == 1:
                self.register_action(action_type, with_flow_manager(handler))

    @property
    def _uses_gemma_classifier(self) -> bool:
        return self._node_dependencies is not None and isinstance(
            getattr(self._node_dependencies.validator, "classifier", None),
            GemmaCaseClassifier,
        )

    async def _create_transition_func(self, name, handler):
        transition = await super()._create_transition_func(name, handler)
        if self._uses_gemma_classifier and name in case_type.CASE_TOOL_NODES:
            original_transition = transition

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
                    self.current_node not in case_type.CASE_TOOL_NODES[name]
                    or source is getattr(self, "_last_case_type_source", None)
                    or not isinstance(text, str)
                    or not text.strip()
                    or PhoneLLMService._is_task_message(text)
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
                self._last_case_type_source = source
                await original_transition(
                    replace(params, arguments={**params.arguments, "caller_text": text})
                )

            transition = with_caller_text
        if self._llm_prompt_profile != "all_llm":
            return transition

        async def grouped_transition(params: FunctionCallParams) -> None:
            async def grouped_result(result, *, properties=None):
                properties = properties or FunctionCallResultProperties()
                # Flows 1.16 forces run_llm=True for every stay-on-node result.
                # Serial sibling calls may not be in-progress yet, so native
                # grouping alone cannot coalesce them. Only the batch's final
                # result requests continuation; a pending edge owns the next run.
                last = getattr(params.llm, "_intake_tool_batch_last", {}).pop(
                    params.tool_call_id, True
                )
                if properties.run_llm is not False:
                    properties = replace(
                        properties, run_llm=last and not self._pending_transition
                    )
                properties = replace(
                    properties, on_context_updated=self._check_and_execute_transition
                )
                await params.result_callback(result, properties=properties)

            await transition(replace(params, result_callback=grouped_result))

        return grouped_transition

    async def _set_node(self, node_id: str, node_config: NodeConfig) -> None:
        if self._llm_prompt_profile == "all_llm":
            from intake_bot.all_llm_flow import prepare_node

            node_config = prepare_node(node_config, self.state)
            if isinstance(self._llm, AllLLMService):
                self._llm._intake_language = self.state.get("language", {}).get(
                    "language", "English"
                )
        if self._uses_gemma_classifier:
            self.state["_case_classifier_development"] = True
            cast(Any, self._llm)._case_classifier_development = True
            if node_id == case_type.ISSUE_NODE:
                language = self.state.get("language", {}).get("language", "English")
                node_config = case_type.initial_node(node_config, language)
            elif node_id == "record_adverse_parties":
                node_config = case_type.with_correction_tool(node_config)
        if self._flow_context_ready_event is not None:
            self._flow_context_ready_event.clear()

        recorder = getattr(self, "_telemetry", None)
        if isinstance(recorder, TelemetryRecorder):
            recorder.record_step(node_id)

        # A node transition queues an immediate LLM run by default. Mark that
        # run as an opening turn so the PhoneLLM adapter cannot mistake the
        # caller's answer to the previous node for an answer to this node.
        if getattr(
            self, "_llm_prompt_profile", None
        ) == "phone_llm" and node_config.get("respond_immediately", True):
            phone_llm = getattr(self, "_llm", None)
            if phone_llm is not None:
                cast(Any, phone_llm)._phone_llm_opening_pending = True

        post_context_actions = cast(
            list[ActionConfig] | None, node_config.get("post_context_actions")
        )
        if not post_context_actions:
            await super()._set_node(node_id, node_config)
            return

        for action in post_context_actions:
            self._register_action_from_config(action)

        context_node = {**node_config, "pre_actions": []}
        await super()._set_node(node_id, cast(NodeConfig, context_node))
        await self._execute_actions(pre_actions=post_context_actions)

    _node_dependencies: Any = None
    _tts_services: dict[Language, Any] | None = None
    _STATE_CONTEXT_EXCLUDED_TOP_LEVEL_KEYS = frozenset(
        {
            "_transcript_handler",
            "_adverse_parties_follow_up_requested",
            "call_id",
            "people",
            "sms_messages",
            "status",
            "error",
            "tts_voice",
        }
    )

    def _trim_state_context_value(self, value):
        if value is None:
            return None

        if isinstance(value, dict):
            trimmed = {}
            for key, item in value.items():
                if isinstance(key, str) and key.startswith("_"):
                    continue
                trimmed_item = self._trim_state_context_value(item)
                if trimmed_item is None:
                    continue
                if trimmed_item == "":
                    continue
                if trimmed_item == []:
                    continue
                if trimmed_item == {}:
                    continue
                trimmed[key] = trimmed_item
            return trimmed or None

        if isinstance(value, list):
            trimmed = [
                item
                for item in (self._trim_state_context_value(item) for item in value)
                if item not in (None, "", [], {})
            ]
            return trimmed or None

        return value

    def _build_state_context_message(self) -> dict | None:
        if self._llm_prompt_profile == "all_llm":
            from intake_bot.all_llm_flow import context_message

            return context_message(self.state)
        trimmed_state = {}
        for key, value in self.state.items():
            if key in self._STATE_CONTEXT_EXCLUDED_TOP_LEVEL_KEYS:
                continue
            if isinstance(key, str) and key.startswith("_"):
                continue

            if (
                key == "case_type"
                and self._uses_gemma_classifier
                and isinstance(value, dict)
            ):
                value = {"case_description": value.get("case_description")}
            trimmed_value = self._trim_state_context_value(value)
            if trimmed_value in (None, "", [], {}):
                continue
            trimmed_state[key] = trimmed_value

        self._attach_people_aliases(trimmed_state)

        if not trimmed_state:
            return None

        return {
            "role": "developer",
            "content": (
                "Caller data collected so far. Use this structured state for continuity and relevance. "
                "Treat it as the current known intake state, not as wording to repeat verbatim.\n"
                f"{json.dumps(trimmed_state, ensure_ascii=True, separators=(',', ':'))}"
            ),
        }

    def _attach_people_aliases(self, trimmed_state: dict) -> None:
        """Expose registry nicknames next to the household roster.

        The people registry itself stays out of the model context, but nicknames
        are useful both to the model and to the PhoneLLM deterministic gate, so
        they are attached to the household member entries that are already in
        the context.
        """
        people = self.state.get("people")
        records = people.get("people") if isinstance(people, dict) else None
        if not isinstance(records, list):
            return
        aliases_by_name: dict[str, list[str]] = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            name = record.get("full_name") or record.get("organization_name")
            aliases = record.get("aliases")
            if isinstance(name, str) and isinstance(aliases, list):
                cleaned = [
                    alias for alias in aliases if isinstance(alias, str) and alias
                ]
                if cleaned:
                    aliases_by_name[name] = cleaned
        if not aliases_by_name:
            return
        household = trimmed_state.get("household_members")
        members = household.get("members") if isinstance(household, dict) else None
        if not isinstance(members, list):
            return
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("name"), str):
                continue
            aliases = aliases_by_name.get(member["name"])
            if aliases:
                member["aliases"] = aliases

    async def _update_llm_context(
        self,
        role_message,
        role_messages,
        task_messages,
        functions,
        strategy=None,
    ):
        update_config = strategy or self._context_strategy
        effective_task_messages = list(task_messages)

        case_question = self._uses_gemma_classifier and any(
            message.get("content", "").startswith(case_type.TASK_MARKER)
            for message in effective_task_messages
            if isinstance(message, dict)
        )
        if not case_question and (
            self._llm_prompt_profile == "all_llm"
            or (
                self._current_node is not None
                and update_config.strategy == ContextStrategy.RESET
            )
        ):
            state_context_message = self._build_state_context_message()
            if state_context_message is not None:
                effective_task_messages.insert(0, state_context_message)

        if self._llm_prompt_profile == "all_llm" and effective_task_messages:
            # Local chat templates handle one explicit current task more reliably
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

        if getattr(self, "_llm_prompt_profile", None) == "phone_llm":
            advertised_functions = getattr(functions, "standard_tools", None)
            if advertised_functions is None:
                advertised_functions = (
                    functions if isinstance(functions, (list, tuple)) else ()
                )
            active_tool_names = frozenset(
                name
                for function in advertised_functions
                if (
                    name := getattr(function, "name", None)
                    or getattr(function, "__name__", None)
                )
            )
            self._phone_llm_active_tool_names = active_tool_names
            phone_llm = getattr(self, "_llm", None)
            if phone_llm is not None:
                cast(Any, phone_llm)._phone_llm_active_tool_names = active_tool_names

            role_message = self._phone_llm_role_message
            phone_task_messages = []
            for message in effective_task_messages:
                if not isinstance(message, dict):
                    phone_task_messages.append(message)
                    continue
                phone_message = dict(message)
                content = phone_message.get("content")
                if isinstance(content, str) and content.startswith(
                    NodePrompts.ACKNOWLEDGMENT_PREFIX
                ):
                    phone_message["content"] = content[
                        len(NodePrompts.ACKNOWLEDGMENT_PREFIX) :
                    ]
                if phone_message.get("role") == "system":
                    phone_message["role"] = "user"
                phone_task_messages.append(phone_message)
            effective_task_messages = phone_task_messages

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

    Attributes:
        messages: List of all processed transcript messages
        output_file: Optional path to file where transcript is saved. If None, outputs to log only.
    """

    def __init__(self, output_file: str | None = None):
        """Initialize handler with optional file output.

        Args:
            output_file: Path to output file. If None, outputs to log only.
        """
        self.output_file: str | None = output_file
        logger.debug(
            f"""TranscriptHandler initialized {"with output_file=" + output_file if output_file else "with log output only"}"""
        )

    async def save_transcript_message(
        self, role: str, content: str, timestamp: str = ""
    ):
        """Save a single transcript message.

        Outputs the message to the log and optionally to a file.
        """
        timestamp_str = f"""[{timestamp}] """ if timestamp else ""
        line = f"""{timestamp_str}{role}: {content}"""

        # Always log the message
        logger.debug(f"""Transcript: {line}""")

        # Optionally write to file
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
        """Handle new user transcript message."""
        await self.save_transcript_message(
            "user", message.content or "", message.timestamp
        )

    async def on_assistant_transcript(
        self, aggregator, message: AssistantTurnStoppedMessage
    ):
        """Handle new assistant transcript message."""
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
) -> LLMContextAggregatorPair:
    """Build the shared user/assistant context pair for audio and text runtimes."""
    context = LLMContext()
    user_mute_strategies: list[Any] = [FunctionCallUserMuteStrategy()]
    if strict_user_muting:
        user_mute_strategies.append(AlwaysUserMuteStrategy())
    return LLMContextAggregatorPair(
        context,
        assistant_params=LLMAssistantAggregatorParams(),
        user_params=LLMUserAggregatorParams(
            user_mute_strategies=user_mute_strategies,
            user_idle_timeout=user_idle_timeout_secs,
            user_turn_strategies=UserTurnStrategies(
                start=[ExternalUserTurnStartStrategy()],
                # Pipecat 1.15 defaults to StrategyMode.ALL: a second stop
                # strategy would also have to decide before the turn can end.
                stop=[
                    ExternalUserTurnStopStrategy(
                        timeout=external_turn_stop_timeout_secs
                    )
                ],
            ),
        ),
    )


@dataclass(frozen=True)
class _IntakeChatTarget:
    model: str
    base_url: str
    api_key: str = field(repr=False)
    disable_thinking: bool


def _app_owned_case_tool(llm, context: LLMContext) -> str | None:
    if not getattr(llm, "_case_classifier_development", False):
        return None
    tools = PhoneLLMService._tools_by_name(context)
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
    """OpenAI-compatible intake service with no deterministic question/extraction gate.

    This keeps only the provider-compatibility behaviour needed to stream tool calls
    safely (normalization, metadata logging, markup sanitizing, and markup recovery).
    All intake questions and answers are left to the model and the Flows prompt set.
    """

    _markup_context: LLMContext | None = None
    _markup_buffer: str = ""
    _telemetry: Any = None
    _intake_language: str = "English"
    _intake_chat_target: _IntakeChatTarget | None = None
    _response_dispatched: bool = False

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("run_in_parallel", False)
        super().__init__(**kwargs)
        self._tool_markup_sanitizer = ToolMarkupSanitizer()
        self._intake_tool_batch_last: dict[str, bool] = {}
        self.uncommitted_response_text = ""
        self.rejected_response_text = ""

    def reset_response_diagnostics(self) -> None:
        self.uncommitted_response_text = ""
        self.rejected_response_text = ""

    def _observe_response_text(self, text: str) -> None:
        self.uncommitted_response_text += text

    async def run_function_calls(self, function_calls) -> None:
        calls = list(function_calls)
        self._response_dispatched = bool(calls)
        for index, call in enumerate(calls):
            self._intake_tool_batch_last[call.tool_call_id] = index == len(calls) - 1
        await super().run_function_calls(calls)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if direction == FrameDirection.DOWNSTREAM:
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

    async def _process_context(self, context: LLMContext) -> None:
        await self._process_context_with_markup_fallback(context)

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
                if self.uncommitted_response_text:
                    self.rejected_response_text = self.uncommitted_response_text
                logger.warning(
                    "AllLLM response rejected: attempt={} reason={}", attempt + 1, code
                )
                if self._telemetry is not None:
                    self._telemetry.record_fallback("llm_response_rejected")
                case_tool = _app_owned_case_tool(self, context)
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
        message = (
            "Lo siento, tengo un problema técnico al procesar la respuesta. Por favor, inténtelo de nuevo en un momento."
            if self._intake_language == "Spanish"
            else "I'm sorry, I'm having a technical problem processing the response. Please try again in a moment."
        )
        await self.push_error(
            error_msg=f"LLM response failed after bounded recovery: {code}"
        )
        await super()._push_llm_text(message)

    async def _process_response_attempt(self, context: LLMContext) -> None:
        case_tool = _app_owned_case_tool(self, context)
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
            buffer = self._markup_buffer
            self._markup_context = None
            self._markup_buffer = ""

        if case_tool and self._response_dispatched:
            return  # The interaction layer owns the only spoken question here.
        if not buffer or (start := find_tool_markup_start(buffer, final=True)) is None:
            if case_tool:
                await _dispatch_case_turn(self, context, case_tool)
            elif buffer:
                await super()._push_llm_text(buffer)
            return
        if self._response_dispatched:
            raise UnusableLLMResponseError("mixed_native_and_markup")
        parsed = parse_json_tool_markup(buffer[start:])
        if parsed is not None:
            name, arguments = parsed
            if name in PhoneLLMService._tools_by_name(context):
                if start and not case_tool:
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


class PhoneLLMService(OpenAILLMService):
    """OpenAI-compatible PhoneLLM service with a deterministic language gate.

    PhoneLLM is fast, but its small-model tool selection is not reliable enough
    for the first finite-choice question. Handle that one choice locally and
    leave the rest of the intake flow on PhoneLLM.
    """

    _intake_chat_target: _IntakeChatTarget | None = None
    _markup_case_tool: str | None = None

    def __init__(self, **kwargs: Any) -> None:
        # Intake handlers mutate shared draft state (for example several income
        # packets from one caller answer), so function calls must run in order.
        kwargs.setdefault("run_in_parallel", False)
        super().__init__(**kwargs)
        self._tool_markup_sanitizer = ToolMarkupSanitizer()

    _LANGUAGE_ALIASES: ClassVar[dict[str, str]] = {
        "english": "English",
        "ingles": "English",
        "inglés": "English",
        "spanish": "Spanish",
        "espanol": "Spanish",
        "español": "Spanish",
    }
    _LANGUAGE_PROMPT: ClassVar[str] = (
        "Would you like to continue in English or Spanish?"
    )
    _PHONE_TYPE_ALIASES: ClassVar[dict[str, str]] = {
        "mobile": "mobile",
        "cell": "mobile",
        "cell phone": "mobile",
        "cellphone": "mobile",
        "cellular": "mobile",
        "celular": "mobile",
        "movil": "mobile",
        "home": "home",
        "home phone": "home",
        "house": "home",
        "casa": "home",
        "work": "work",
        "work phone": "work",
        "business": "work",
        "business phone": "work",
        "office": "work",
        "trabajo": "work",
        "other": "other",
        "otro": "other",
        "fax": "fax",
    }
    _BOOLEAN_TOOLS: ClassVar[dict[str, str]] = {
        "record_domestic_violence": "is_experiencing",
        "confirm_household_composition": "confirmed",
        "record_assets_receives_benefits": "receives_benefits",
        "record_citizenship": "is_a_us_citizen",
        "record_income_more": "has_more",
        "confirm_income_no_other": "confirmed",
        "confirm_income_summary": "confirmed",
        "record_assets_presence": "has_countable_assets",
    }
    _EMPTY_ASSET_TOOLS: ClassVar[frozenset[str]] = frozenset(
        {
            "record_assets_cash_accounts",
            "record_assets_investments",
            "record_assets_other_property",
        }
    )
    _YES_WORDS: ClassVar[frozenset[str]] = frozenset(
        {"yes", "yeah", "yep", "correct", "right", "sure", "si", "sí"}
    )
    _NO_WORDS: ClassVar[frozenset[str]] = frozenset({"no", "nope", "nah", "negative"})
    _YES_PHRASES: ClassVar[frozenset[str]] = frozenset(
        {
            "that s correct",
            "that is correct",
            "that s right",
            "that is right",
            "yes that s correct",
            "yes that is correct",
            "yes that s right",
            "yes that is right",
            "correct",
            "right",
            "ok",
            "okay",
            "sure",
            "absolutely",
            "exactly",
            "confirmed",
            "confirm",
            "that s it",
            "you got it",
        }
    )
    _NO_PHRASES: ClassVar[frozenset[str]] = frozenset(
        {
            "that s wrong",
            "that is wrong",
            "that s not right",
            "that is not right",
            "that s incorrect",
            "that is incorrect",
            "not correct",
            "not right",
            "incorrect",
            "wrong",
        }
    )
    _COUNT_WORDS: ClassVar[dict[str, int]] = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "couple": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    _NUMBER_WORD_VALUES: ClassVar[dict[str, int]] = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "fifty": 50,
        "sixty": 60,
        "seventy": 70,
        "eighty": 80,
        "ninety": 90,
        "hundred": 100,
        "thousand": 1000,
        "grand": 1000,
    }
    _INCOME_PERIOD_MAP: ClassVar[dict[str, str]] = {
        "year": "Annually",
        "yearly": "Annually",
        "annual": "Annually",
        "annually": "Annually",
        "month": "Monthly",
        "monthly": "Monthly",
        "week": "Weekly",
        "weekly": "Weekly",
        "biweekly": "Biweekly",
        "bi weekly": "Biweekly",
        "semi monthly": "Semi-Monthly",
        "semimonthly": "Semi-Monthly",
        "twice a month": "Semi-Monthly",
        "quarter": "Quarterly",
        "quarterly": "Quarterly",
    }
    _INCOME_CATEGORY_PATTERNS: ClassVar[tuple[tuple[str, str], ...]] = (
        (
            "Social Security Retirement",
            r"social\s+security\s+retirement|ss\s+retirement",
        ),
        (
            "Social Security Disability",
            r"social\s+security\s+disability|\bssdi\b|ss\s+disability",
        ),
        ("SSI/SSDI combo", r"ssi\s*/\s*ssdi|ssi\s+ssdi"),
        ("Child Support", r"child\s+support"),
        ("Spousal Support", r"spousal\s+support|alimony"),
        ("Unemployment Compensation", r"unemployment(?:\s+compensation)?"),
        ("Food Stamps", r"food\s+stamps?|\bsnap\b"),
        ("TANF", r"\btanf\b"),
        ("SSI", r"\bssi\b"),
        ("Workers Compensation", r"workers?'?\s+comp(?:ensation)?"),
        ("Veterans Benefits", r"veterans?\s+benefits?|\bva\s+benefits?\b"),
        ("Pension/Retirement (Not Soc. Sec.)", r"pension|\bretirement\b"),
        ("Trust/Dividends/Annuity", r"\btrust\b|dividends?|annuity"),
        (
            "Employment",
            r"employment|salary|wages?|odd\s+jobs?|\bwork(?:ing)?\b|\bjob\b",
        ),
    )
    _flow_context_ready_event: asyncio.Event | None = None
    _phone_llm_active_tool_names: frozenset[str] = frozenset()
    _phone_llm_opening_pending: bool = False
    _telemetry: Any = None
    _markup_context: LLMContext | None = None
    _markup_buffer: str = ""
    _QWEN_FUNCTION_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"<function=([\w.\-]+)>(.*?)</function>", re.DOTALL
    )
    _QWEN_PARAMETER_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"<parameter=([\w.\-]+)>(.*?)</parameter>", re.DOTALL
    )
    _INLINE_CALL_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"call:([\w.\-]+)\s*(\{.*?\})", re.DOTALL
    )
    _DID_NOT_CATCH_PROMPT: ClassVar[str] = (
        "Sorry, I didn't catch that. Could you say that again?"
    )
    _DV_EXCLUSION_DECLINE_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?:no|nope|nah|nobody|no one)\b"
        r"|\b(?:doesn\s*t|does not|didn\s*t|did not)\s+live\b"
        r"|\bnot\s+with\s+me\b"
        r"|\b(?:rather\s+not|prefer\s+not|skip)\b"
    )
    _RELATIONSHIP_WORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "husband",
            "wife",
            "spouse",
            "partner",
            "boyfriend",
            "girlfriend",
            "fiance",
            "fiancee",
            "ex",
            "brother",
            "sister",
            "stepbrother",
            "stepsister",
            "son",
            "daughter",
            "stepson",
            "stepdaughter",
            "child",
            "kid",
            "baby",
            "mother",
            "father",
            "stepmother",
            "stepfather",
            "grandmother",
            "grandfather",
            "aunt",
            "uncle",
            "cousin",
            "nephew",
            "niece",
            "roommate",
            "friend",
        }
    )
    _RELATIONSHIP_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"\bmy\s+(?P<rel>(?:(?:"
        + "|".join(sorted(_RELATIONSHIP_WORDS, key=len, reverse=True))
        + r")\s*)+)",
        re.IGNORECASE,
    )
    _DV_EXCLUSION_STOPWORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "yes",
            "yeah",
            "yep",
            "no",
            "nope",
            "nah",
            "ok",
            "okay",
            "sure",
            "maybe",
            "none",
            "nobody",
            "nothing",
            "skip",
            "pass",
        }
    )
    _RELATIONSHIP_GROUP_WORDS: ClassVar[dict[str, frozenset[str]]] = {
        "spouse": frozenset(
            {
                "husband",
                "wife",
                "spouse",
                "partner",
                "boyfriend",
                "girlfriend",
                "fiance",
                "fiancee",
            }
        ),
        "child": frozenset({"son", "daughter", "child", "children", "kid", "kids"}),
        "parent": frozenset({"mother", "father", "mom", "dad", "parent", "parents"}),
        "sibling": frozenset({"brother", "sister", "siblings"}),
        "adult": frozenset({"adult", "adults"}),
    }
    _ADULT_RELATIONSHIP_WORDS: ClassVar[dict[str, str]] = {
        "mother": "mother",
        "mom": "mother",
        "mommy": "mother",
        "mama": "mother",
        "father": "father",
        "dad": "father",
        "daddy": "father",
        "papa": "father",
        "husband": "spouse",
        "wife": "spouse",
        "spouse": "spouse",
        "partner": "spouse",
        "boyfriend": "spouse",
        "girlfriend": "spouse",
        "fiance": "spouse",
        "fiancee": "spouse",
        "brother": "brother",
        "sister": "sister",
        "roommate": "roommate",
        "friend": "friend",
        "aunt": "aunt",
        "uncle": "uncle",
        "cousin": "cousin",
        "grandmother": "grandmother",
        "grandfather": "grandfather",
        "nephew": "nephew",
        "niece": "niece",
        "parent": "parent",
    }
    _PLURAL_ADULT_RELATIONSHIP_WORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "brothers",
            "sisters",
            "parents",
            "friends",
            "roommates",
            "aunts",
            "uncles",
            "cousins",
            "nephews",
            "nieces",
            "grandparents",
        }
    )
    _GLOBAL_REPEAT_PHRASES: ClassVar[frozenset[str]] = frozenset(
        {
            "repeat",
            "repeat that",
            "repeat the question",
            "can you repeat that",
            "could you repeat that",
            "can you say that again",
            "could you say that again",
            "say that again",
            "say it again",
            "say again",
            "one more time",
            "i didn t catch that",
            "i did not catch that",
            "i missed that",
            "pardon",
            "what was that",
            "what did you say",
            "come again",
            "what",
            "huh",
            "sorry",
        }
    )
    _GLOBAL_END_PHRASES: ClassVar[frozenset[str]] = frozenset(
        {
            "stop",
            "stop the interview",
            "end the call",
            "end this call",
            "hang up",
            "goodbye",
            "good bye",
        }
    )

    @staticmethod
    def _tools_by_name(context: LLMContext) -> dict[str, Any]:
        tools = getattr(context.tools, "standard_tools", ())
        return {tool.name: tool for tool in tools}

    @staticmethod
    def _last_message(context: LLMContext, role: str) -> str | None:
        for message in reversed(context.get_messages()):
            if not isinstance(message, dict) or message.get("role") != role:
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
        return None

    @staticmethod
    def _is_task_message(content: str) -> bool:
        """Return whether a user-role message is flow instructions, not caller text."""
        stripped = content.lstrip()
        return stripped.startswith("[Instructions]") or "[User Prompt]" in stripped

    @classmethod
    def _caller_messages(cls, context: LLMContext) -> list[str]:
        return [
            content
            for message in context.get_messages()
            if isinstance(message, dict)
            and message.get("role") == "user"
            and isinstance(content := message.get("content"), str)
            and not cls._is_task_message(content)
        ]

    @classmethod
    def _last_caller_message(cls, context: LLMContext) -> str | None:
        caller_messages = cls._caller_messages(context)
        return caller_messages[-1] if caller_messages else None

    @classmethod
    def _previous_caller_message(cls, context: LLMContext) -> str | None:
        caller_messages = cls._caller_messages(context)
        return caller_messages[-2] if len(caller_messages) > 1 else None

    @classmethod
    def _function_call_after_last_caller(
        cls, context: LLMContext, function_name: str
    ) -> bool:
        """Return whether this caller turn has already invoked a function.

        A validation error leaves the flow on the same node. Without this
        boundary check, the local gate would submit the same caller answer
        again when Pipecat asks the LLM to respond to the tool result.
        """
        messages = context.get_messages()
        last_caller_index = None
        for index, message in enumerate(messages):
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(content := message.get("content"), str)
                and not cls._is_task_message(content)
            ):
                last_caller_index = index

        if last_caller_index is None:
            return False

        for message in messages[last_caller_index + 1 :]:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict) and function.get("name") == function_name:
                    return True
        return False

    @staticmethod
    def _normalize_spoken_text(content: str) -> str:
        return re.sub(r"[^a-záéíóúñü0-9+]+", " ", content.casefold()).strip()

    @classmethod
    def _language_value(cls, content: str) -> str | None:
        normalized = cls._normalize_spoken_text(content)
        if any(word in normalized.split() for word in ("not", "no", "neither")):
            return None
        matches = {
            alias
            for word in normalized.split()
            for alias, language in cls._LANGUAGE_ALIASES.items()
            if word == alias
        }
        if len(matches) != 1:
            return None
        return cls._LANGUAGE_ALIASES[matches.pop()]

    @classmethod
    def _ssn_value(
        cls, context: LLMContext, content: str
    ) -> tuple[str, str | None] | None:
        source = cls._confirmation_source(context, content)
        normalized = source.casefold()
        match = re.search(
            r"(?:last\s+(?:four|4)|social\s+security(?:\s+number)?)[^0-9]*"
            r"(\d[\s-]?\d[\s-]?\d[\s-]?\d)\b",
            normalized,
        )
        if match is None and re.fullmatch(
            r"\s*\d[\s-]?\d[\s-]?\d[\s-]?\d\s*[.!]?\s*", source
        ):
            match = re.search(r"(\d[\s-]?\d[\s-]?\d[\s-]?\d)", source)
        if match is not None:
            digits = re.sub(r"\D", "", match.group(1))
            if len(digits) == 4:
                return digits, None

        if re.search(
            r"\b(?:refuse|refused|prefer\s+not|won't|will\s+not)\b", normalized
        ):
            return "", "refused"
        if re.search(r"\b(?:do\s+not|don't|does\s+not|not)\s+know\b", normalized):
            return "", "does_not_know"
        return None

    @classmethod
    def _date_of_birth_value(cls, context: LLMContext, content: str) -> str | None:
        source = cls._confirmation_source(context, content)
        month_names = {
            name: index
            for index, names in enumerate(
                (
                    ("january", "jan"),
                    ("february", "feb"),
                    ("march", "mar"),
                    ("april", "apr"),
                    ("may",),
                    ("june", "jun"),
                    ("july", "jul"),
                    ("august", "aug"),
                    ("september", "sep", "sept"),
                    ("october", "oct"),
                    ("november", "nov"),
                    ("december", "dec"),
                ),
                start=1,
            )
            for name in names
        }
        month_pattern = "|".join(sorted(month_names, key=len, reverse=True))
        match = re.search(
            rf"\b(?P<month>{month_pattern})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
            rf"(?:,?\s+|\s*,\s*)(?P<year>\d{{4}})\b",
            source.casefold(),
        )
        if match is None:
            match = re.search(
                r"\b(?P<month>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{4})\b",
                source,
            )
        if match is None:
            return None
        month = match.group("month")
        month_number = (
            int(month) if month.isdigit() else month_names.get(month.casefold())
        )
        if month_number is None:
            return None
        return f"{int(match.group('year')):04d}-{month_number:02d}-{int(match.group('day')):02d}"

    @classmethod
    def _phone_type_value(cls, content: str) -> str | None:
        normalized = cls._normalize_spoken_text(content)
        if any(word in normalized.split() for word in ("not", "no", "neither")):
            return None
        matches = {
            value
            for alias, value in cls._PHONE_TYPE_ALIASES.items()
            if re.search(rf"(?:^| ){re.escape(alias)}(?:$| )", normalized)
        }
        return next(iter(matches)) if len(matches) == 1 else None

    @classmethod
    def _boolean_value(cls, content: str) -> bool | None:
        normalized = cls._normalize_spoken_text(content)
        words = normalized.split()
        if normalized in cls._YES_WORDS or (words and words[0] in cls._YES_WORDS):
            return True
        if normalized in cls._NO_WORDS or (words and words[0] in cls._NO_WORDS):
            return False
        if normalized in cls._YES_PHRASES:
            return True
        if normalized in cls._NO_PHRASES:
            return False
        return None

    @classmethod
    def _state_snapshot(cls, context: LLMContext) -> dict[str, Any] | None:
        for message in context.get_messages():
            if not isinstance(message, dict) or message.get("role") != "developer":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            try:
                state = json.loads(content.rsplit("\n", 1)[-1])
            except json.JSONDecodeError:
                continue
            if isinstance(state, dict):
                return state
        return None

    @classmethod
    def _state_phone_number(cls, context: LLMContext) -> str | None:
        state = cls._state_snapshot(context)
        phone = state.get("phone") if state is not None else None
        if isinstance(phone, str) and phone.strip():
            return phone.strip()
        if isinstance(phone, dict):
            number = phone.get("phone_number")
            if isinstance(number, str) and number.strip():
                return number.strip()
        return None

    @classmethod
    def _confirmation_source(cls, context: LLMContext, content: str) -> str:
        """Use the answer being confirmed rather than the bare yes/no reply."""
        if cls._boolean_value(content) is True:
            assistant = cls._last_message(context, "assistant") or ""
            if any(
                phrase in assistant.casefold()
                for phrase in ("correct", "accurate", "right", "sound right")
            ):
                return cls._previous_caller_message(context) or assistant
        return content

    @classmethod
    def _asset_value(
        cls, context: LLMContext, content: str, tool_name: str
    ) -> list[dict[str, int]] | None:
        category_patterns: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
            "record_assets_cash_accounts": (
                ("Savings account", (r"savings?(?:\s+account)?",)),
                (
                    "Checking account",
                    (r"checking(?:\s+account)?", r"current\s+account"),
                ),
                ("Cash", (r"cash", r"money\s+in\s+cash")),
            ),
            "record_assets_investments": (
                ("Stocks", (r"stocks?", r"shares?")),
                ("Bonds", (r"bonds?",)),
                ("Crypto", (r"crypto(?:currency)?",)),
            ),
            "record_assets_other_property": (
                ("Jewelry", (r"jewelry", r"jewellery")),
                ("Business assets", (r"business\s+assets?",)),
                ("Truck", (r"truck", r"pickup")),
                ("Land", (r"(?:vacant\s+)?land",)),
            ),
        }
        patterns = category_patterns.get(tool_name)
        if patterns is None:
            return None

        source = cls._confirmation_source(context, content)
        normalized = source.casefold()
        amount_pattern = r"(?<![\d,])\$?\s*(\d[\d,]*(?:\.\d+)?)"
        entries: list[dict[str, int]] = []

        for label, aliases in patterns:
            amount: int | None = None
            for alias in aliases:
                before = re.search(
                    rf"{amount_pattern}\s*(?:in|from|of|worth)?\s*"
                    rf"(?:a|an|my)?\s*{alias}",
                    normalized,
                    re.IGNORECASE,
                )
                after = re.search(
                    rf"{alias}[^.!?]{{0,70}}?{amount_pattern}",
                    normalized,
                    re.IGNORECASE,
                )
                match = before or after
                if match is None:
                    continue
                value_text = match.group(1)
                try:
                    amount = int(float(value_text.replace(",", "")))
                except ValueError:
                    amount = None
                if amount is not None:
                    break

            if amount is None:
                continue
            if label in {"Cash", "Truck", "Land"} and re.search(
                rf"(?:primary|main)\s+transportation[^.!?]*{label.casefold()}",
                normalized,
            ):
                continue
            entries.append({label: amount})

        if entries:
            return entries

        category_mentions = [
            alias
            for _label, aliases in patterns
            for alias in aliases
            if re.search(alias, normalized, re.IGNORECASE)
        ]
        generic_category_patterns = {
            "record_assets_cash_accounts": r"\b(?:cash|checking|savings|money)\b",
            "record_assets_investments": r"\binvestments?\b",
            "record_assets_other_property": r"\b(?:property|assets?)\b",
        }
        generic_pattern = generic_category_patterns.get(tool_name)
        if generic_pattern and re.search(generic_pattern, normalized):
            category_mentions.append(generic_pattern)
        if category_mentions and re.search(
            r"\b(?:no|none|nothing|without|don['’]?t|do\s+not|does['’]?nt|does\s+not)\b",
            normalized,
        ):
            return []

        if cls._boolean_value(content) is False:
            assistant = cls._last_message(context, "assistant") or ""
            if not any(
                phrase in assistant.casefold()
                for phrase in ("correct", "accurate", "right", "sound right")
            ):
                return []
        return None

    @classmethod
    def _case_description_value(cls, context: LLMContext, content: str) -> str:
        description = content.strip()
        previous = cls._previous_caller_message(context)
        if previous is None:
            return description
        normalized = cls._normalize_spoken_text(description)
        is_short_clarification = len(description.split()) <= 5 or normalized in {
            "family",
            "housing",
            "employment",
            "benefits",
            "consumer",
            "consumer issue",
            "something else",
        }
        if is_short_clarification and len(previous.split()) > len(description.split()):
            return f"{previous.strip()} {description}"
        return description

    @classmethod
    def _prior_function_arguments(
        cls, context: LLMContext, function_name: str
    ) -> dict[str, Any] | None:
        for message in reversed(context.get_messages()):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tool_call in reversed(tool_calls):
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if (
                    not isinstance(function, dict)
                    or function.get("name") != function_name
                ):
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        continue
                return arguments if isinstance(arguments, dict) else None
        return None

    @classmethod
    def _adverse_party_initial_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        """Extract the opposing party before relying on local tool selection."""
        state = cls._state_snapshot(context) or {}
        if isinstance(state.get("adverse_parties"), dict):
            return None
        if cls._prior_function_arguments(context, "record_adverse_parties") is not None:
            return None

        source = content
        if cls._boolean_value(content) is True:
            source = cls._previous_caller_message(context) or ""
        if not source.strip():
            return None

        organization_pattern = re.compile(
            r"\b(?:[A-Z][A-Za-z&.'-]*\s+){0,5}"
            r"(?:LLC|L\.L\.C\.|Associates|Services|Properties|Company|Inc\.?|Corp\.?)\b"
        )
        organizations: list[str] = []
        for match in organization_pattern.finditer(source):
            organization = " ".join(match.group(0).strip(" ,.;:").split())
            if organization and organization not in organizations:
                organizations.append(organization)

        person_pattern = re.compile(
            r"\b([A-Z][A-Za-z'-]+\s+[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?)\b"
        )
        people: list[str] = []
        organization_spans = [
            match.span() for match in organization_pattern.finditer(source)
        ]
        for match in person_pattern.finditer(source):
            if any(start <= match.start() < end for start, end in organization_spans):
                continue
            name = " ".join(match.group(1).strip(" ,.;:").split())
            if name.casefold() in {
                "the opposing party",
                "the other party",
                "other person involved",
                "my phone number",
                "date of birth",
            }:
                continue
            if name not in people:
                people.append(name)

        # Prefer a name after an explicit party cue when capitalized prose also
        # contains unrelated names (for example a caller's own name).
        cue_match = re.search(
            r"(?:opposing\s+part(?:y|ies)|other\s+person|other\s+part(?:y|ies)|"
            r"landlord|ex[- ]?wife|husband|boss)\b[^.!?]*?\b(?:is|are|named|:)?\s*"
            r"(?P<names>[A-Z][^.!?]*)",
            source,
            re.IGNORECASE,
        )
        if cue_match:
            cue_source = cue_match.group("names")
            cue_people = [
                " ".join(match.group(1).strip(" ,.;:").split())
                for match in person_pattern.finditer(cue_source)
            ]
            if cue_people:
                people = cue_people + [
                    name for name in people if name not in cue_people
                ]

        organization_keys = {
            cls._normalize_spoken_text(organization) for organization in organizations
        }
        people = [
            name
            for name in people
            if cls._normalize_spoken_text(name) not in organization_keys
            and name.split()[-1].casefold()
            not in {
                "llc",
                "l.l.c.",
                "associates",
                "services",
                "properties",
                "company",
                "inc",
                "corp",
            }
        ]

        parties: list[dict[str, Any]] = [
            {"organization_name": organization} for organization in organizations
        ]
        for name in people:
            parts = name.split()
            if len(parts) < 2 or len(parts) > 3:
                continue
            party = {"first": parts[0], "last": parts[-1]}
            if len(parts) == 3:
                party["middle"] = parts[1]
            parties.append(party)

        phone_match = re.search(
            r"(?<!\d)(?:\+?1[\s.-]*)?(?:\(\d{3}\)|\d{3})[\s.-]*"
            r"\d{3}[\s.-]*\d{4}(?!\d)",
            source,
        )
        if phone_match and parties:
            phone: dict[str, str] = {"number": phone_match.group(0).strip()}
            phone_type = next(
                (
                    value
                    for marker, value in (
                        ("mobile", "mobile"),
                        ("cell", "mobile"),
                        ("home", "home"),
                        ("business", "business"),
                        ("work", "business"),
                        ("fax", "fax"),
                    )
                    if marker in source.casefold()
                ),
                None,
            )
            if phone_type is not None:
                phone["type"] = phone_type
            # If an organization and an individual are both present, a phone
            # mentioned in the answer is most naturally the individual's.
            target = next((party for party in parties if "first" in party), parties[0])
            target["phones"] = [phone]

        if not parties:
            return None
        # The extraction must be tied to an opposing-party answer; otherwise a
        # stray capitalized sentence should not be recorded as an adverse party.
        if not re.search(
            r"\b(?:opposing|adverse|other\s+person|other\s+part|landlord|"
            r"husband|wife|boss|employer|collector|company|properties|services|"
            r"associates|LLC)\b",
            source,
            re.IGNORECASE,
        ):
            return None
        has_optional_details = any(
            any(field in party for field in ("phones", "dob", "suffix"))
            for party in parties
        )
        return {
            "adverse_parties": parties,
            "optional_details_confirmed": has_optional_details,
        }

    @classmethod
    def _adverse_party_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        assistant = cls._last_message(context, "assistant") or ""
        assistant_history = " ".join(
            message
            for message in (
                item.get("content")
                for item in context.get_messages()
                if isinstance(item, dict) and item.get("role") == "assistant"
            )
            if isinstance(message, str)
        )
        assistant_lower = assistant.casefold()
        assistant_history_lower = assistant_history.casefold()
        if not any(
            phrase in assistant_history_lower
            for phrase in (
                "phone number",
                "date of birth",
                "suffix",
                "optional details",
            )
        ):
            return None

        normalized = content.casefold()
        previous_arguments = cls._prior_function_arguments(
            context, "record_adverse_parties"
        )
        parties = (
            previous_arguments.get("adverse_parties") if previous_arguments else None
        )
        phone_match = re.search(
            r"(?<!\d)(?:\+?1[\s.-]*)?(?:\(\d{3}\)|\d{3})[\s.-]*"
            r"\d{3}[\s.-]*\d{4}(?!\d)",
            content,
        )
        if phone_match and isinstance(parties, list):
            updated_parties = [
                dict(party) for party in parties if isinstance(party, dict)
            ]
            if updated_parties:
                phone: dict[str, str] = {"number": phone_match.group(0).strip()}
                phone_type = next(
                    (
                        value
                        for marker, value in (
                            ("mobile", "mobile"),
                            ("cell", "mobile"),
                            ("home", "home"),
                            ("business", "business"),
                            ("work", "business"),
                            ("fax", "fax"),
                        )
                        if marker in normalized
                    ),
                    None,
                )
                if phone_type is not None:
                    phone["type"] = phone_type
                target = next(
                    (party for party in updated_parties if "first" in party),
                    updated_parties[0],
                )
                target["phones"] = [phone]
                return {
                    "adverse_parties": updated_parties,
                    "optional_details_confirmed": True,
                }

        has_unknown_detail = (
            re.search(r"\b(?:no|none|nothing)\b", normalized) is not None
            or "do not know" in normalized
            or "don't know" in normalized
            or "does not know" in normalized
        )
        if not has_unknown_detail:
            return None
        if not isinstance(parties, list):
            name_match = re.search(
                r"(?:for|about)\s+(?P<name>[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,2})",
                assistant,
            )
            if not name_match:
                return None
            name_parts = name_match.group("name").split()
            parties = [{"first": name_parts[0], "last": name_parts[-1]}]
            if len(name_parts) == 3:
                parties[0]["middle"] = name_parts[1]

        # A caller's own date of birth must never be assigned to the opposing
        # party. This is especially important when the caller corrects a
        # mistaken read-back by saying "that is my date of birth".
        cleaned_parties: list[dict[str, Any]] = []
        for party in parties:
            if not isinstance(party, dict):
                continue
            cleaned = dict(party)
            has_explicit_date = re.search(
                r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
                r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|"
                r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b[^.!?]*\b\d{1,4}\b|"
                r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
                normalized,
            )
            if "my date of birth" in normalized or not has_explicit_date:
                cleaned.pop("dob", None)
            cleaned_parties.append(cleaned)
        if not cleaned_parties:
            return None

        all_optional_fields_mentioned = all(
            term in normalized for term in ("phone", "date of birth")
        ) and ("suffix" in normalized or "any of those" in normalized)
        date_correction_after_phone = (
            "date of birth" in normalized
            and ("do not know" in normalized or "don't know" in normalized)
            and any(
                "phone" in caller.casefold() and "no" in caller.casefold()
                for caller in cls._caller_messages(context)[:-1]
            )
        )
        no_additional_details = cls._boolean_value(content) is False and (
            re.search(
                r"\b(?:anything|nothing)\s+else\b|\b(?:that|this)\s+is\s+all\b|"
                r"\bthat'?s\s+all\b|\bno\s+more\b",
                normalized,
            )
            is not None
            or re.search(
                r"\b(?:anything|nothing)\s+else\b|\b(?:any|no)\s+more\b|"
                r"\badd\b",
                assistant_lower,
            )
            is not None
        )
        if (
            not all_optional_fields_mentioned
            and not date_correction_after_phone
            and not no_additional_details
        ):
            return None
        return {
            "adverse_parties": cleaned_parties,
            "optional_details_confirmed": True,
        }

    @classmethod
    def _household_member_names(
        cls, context: LLMContext
    ) -> list[tuple[str, bool, str | None]]:
        state = cls._state_snapshot(context) or {}
        household = state.get("household_members")
        members = household.get("members") if isinstance(household, dict) else None
        if not isinstance(members, list):
            return []
        result: list[tuple[str, bool, str | None]] = []
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("name"), str):
                continue
            result.append(
                (
                    member["name"].strip(),
                    member.get("is_caller") is True,
                    member.get("adverse_party_name")
                    if isinstance(member.get("adverse_party_name"), str)
                    else None,
                )
            )
        return result

    @classmethod
    def _income_member_name(
        cls,
        phrase: str,
        members: list[tuple[str, bool, str | None]],
    ) -> str | None:
        normalized_phrase = cls._normalize_spoken_text(phrase)
        if normalized_phrase in {"i", "me", "my", "you", "your", "caller"}:
            for name, is_caller, _ in members:
                if is_caller:
                    return name
            return None
        for name, _, _ in members:
            normalized_name = cls._normalize_spoken_text(name)
            if normalized_name == normalized_phrase:
                return name
            first_name = normalized_name.split()[0]
            if (
                normalized_phrase == first_name
                or first_name in normalized_phrase.split()
            ):
                return name
        return None

    @classmethod
    def _income_amount_needs_clarification(cls, text: str) -> bool:
        return bool(
            re.search(
                r"\b(?:varies|sometimes|depends|about|around|roughly|"
                r"a little over|less than|between)\b",
                cls._normalize_spoken_text(text),
            )
        )

    @classmethod
    def _income_source_needs_clarification(cls, text: str) -> bool:
        """Do not infer an exact amount or current source from qualified answers."""
        return cls._income_amount_needs_clarification(text) or bool(
            re.search(
                r"\b(?:tips|under the table|seasonal|stopped working|laid off)\b",
                cls._normalize_spoken_text(text),
            )
        )

    @classmethod
    def _income_zero_fallback_needs_clarification(cls, text: str) -> bool:
        # A contrast can deny one source while affirming another. It cannot
        # establish zero income, even when the positive source lacks an amount.
        return cls._income_source_needs_clarification(text) or bool(
            re.search(r"\b(?:but|except)\b", cls._normalize_spoken_text(text))
        )

    @classmethod
    def _amount_and_period(cls, text: str) -> tuple[int | None, str]:
        amount_match = re.search(r"(?<![\d,])\$?\s*(\d[\d,]*(?:\.\d+)?)", text)
        amount: int | None = None
        if amount_match is not None:
            try:
                amount = int(float(amount_match.group(1).replace(",", "")))
            except ValueError:
                amount = None
        if amount is None:
            amount = cls._word_amount(text)
        period_match = re.search(
            r"(?:per|a|each)\s+(month|year|week|quarter)|"
            r"\b(monthly|yearly|annual|annually|weekly|biweekly|bi weekly|"
            r"semi monthly|semimonthly|twice a month|quarterly|every other week|"
            r"every two weeks|fortnightly)\b",
            text,
            re.IGNORECASE,
        )
        period = ""
        if period_match is not None:
            token = next(group for group in period_match.groups() if group)
            normalized_token = " ".join(token.casefold().replace("-", " ").split())
            if normalized_token in {
                "every other week",
                "every two weeks",
                "fortnightly",
            }:
                period = "Biweekly"
            else:
                period = cls._INCOME_PERIOD_MAP.get(normalized_token, "")
        return amount, period

    @classmethod
    def _word_amount(cls, text: str) -> int | None:
        """Parse spoken amounts like 'twelve hundred' or 'eight fifty'.

        Number words are read in runs so unrelated numbers elsewhere in the
        sentence ('two kids and twelve hundred dollars') are not combined.
        The short '<ones> <change>' money form ('eight fifty' -> 850) is only
        used when a currency or period cue is present, because it is otherwise
        ambiguous.
        """
        normalized = cls._normalize_spoken_text(text)
        runs: list[list[int]] = []
        current_run: list[int] = []
        for token in normalized.split():
            value = cls._NUMBER_WORD_VALUES.get(token)
            if value is None:
                if current_run:
                    runs.append(current_run)
                    current_run = []
            else:
                current_run.append(value)
        if current_run:
            runs.append(current_run)
        if not runs:
            return None

        has_money_context = bool(
            re.search(
                r"\b(?:dollars?|bucks|grand|month|monthly|week|weekly|year|"
                r"yearly|annual|annually|quarter|quarterly)\b",
                normalized,
            )
        )
        best: int | None = None
        for run in runs:
            value = cls._number_run_value(run, allow_short_money=has_money_context)
            if value is not None and (best is None or value > best):
                best = value
        return best

    @classmethod
    def _number_run_value(
        cls, run: list[int], *, allow_short_money: bool
    ) -> int | None:
        if any(value >= 100 for value in run):
            total = 0
            current = 0
            for value in run:
                if value == 100:
                    current = (current or 1) * 100
                elif value == 1000:
                    total += (current or 1) * 1000
                    current = 0
                else:
                    current += value
            return (total + current) or None

        if not allow_short_money:
            # Without a scale word or money context, a bare number word ('one'
            # in 'no one') must not become an amount.
            return None
        if len(run) >= 2:
            head, rest = run[0], sum(run[1:])
            if 1 <= head <= 19 and 1 <= rest <= 99:
                return head * 100 + rest
        return sum(run) or None

    @classmethod
    def _income_category(cls, text: str) -> str | None:
        normalized = cls._normalize_spoken_text(text)
        return next(
            (
                category
                for category, pattern in cls._INCOME_CATEGORY_PATTERNS
                if re.search(pattern, normalized)
            ),
            None,
        )

    @classmethod
    def _household_member_records(cls, context: LLMContext) -> list[dict[str, Any]]:
        state = cls._state_snapshot(context) or {}
        household = state.get("household_members")
        members = household.get("members") if isinstance(household, dict) else None
        if not isinstance(members, list):
            return []
        return [
            member
            for member in members
            if isinstance(member, dict) and isinstance(member.get("name"), str)
        ]

    @classmethod
    def _relationship_group(cls, relationship: str) -> str:
        normalized = relationship.casefold()
        for group, keywords in cls._RELATIONSHIP_GROUP_WORDS.items():
            if any(keyword in normalized for keyword in keywords):
                return group
        return ""

    @classmethod
    def _inferred_adult_relationships(cls, normalized: str) -> set[str] | None:
        """Adult relationships the caller named without a count.

        Returns None when the answer mentions a plural adult relationship
        (which needs an explicit count) or names no adult relationships at all.
        """
        words = normalized.split()
        if any(word in cls._PLURAL_ADULT_RELATIONSHIP_WORDS for word in words):
            return None
        found = {
            cls._ADULT_RELATIONSHIP_WORDS[word]
            for word in words
            if word in cls._ADULT_RELATIONSHIP_WORDS
        }
        return found or None

    @classmethod
    def _income_receivers_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        records = cls._household_member_records(context)
        if not records:
            return None
        normalized = cls._normalize_spoken_text(content)
        words = set(normalized.split())
        if re.search(
            r"\b(?:not sure|don t know|do not know|ask me later|"
            r"(?:daughter|son) s (?:mother|father))\b",
            normalized,
        ):
            return None

        receivers: list[str] = []
        for record in records:
            name = record["name"]
            if (
                record.get("is_caller") is True
                and words
                & {
                    "i",
                    "me",
                    "myself",
                    "mine",
                }
                or cls._member_name_tokens(record) & words
            ):
                receivers.append(name)
        if receivers:
            return {"receivers": receivers}

        everyone = re.search(
            r"\b(?:everyone|everybody|all of us|all of them|the whole household|"
            r"both of us|all the adults)\b",
            normalized,
        )
        if everyone or (re.search(r"\bboth\b", normalized) and len(records) == 2):
            return {"receivers": [record["name"] for record in records]}

        for group, keywords in cls._RELATIONSHIP_GROUP_WORDS.items():
            if not (words & keywords):
                continue
            matched = [
                record["name"]
                for record in records
                if (
                    group == "adult"
                    and cls._relationship_group(record.get("relationship", ""))
                    != "child"
                )
                or (
                    group != "adult"
                    and cls._relationship_group(record.get("relationship", "")) == group
                )
            ]
            if not matched:
                return None
            if (
                group == "parent"
                and len(matched) > 1
                and words & {"mother", "father", "mom", "dad", "parent"}
            ):
                return None
            negated = re.search(
                rf"\b(?:{'|'.join(sorted(keywords))})\b[^.]*?"
                r"\b(?:don\s*t|doesn\s*t|do not|does not|no|not)\b",
                normalized,
            )
            if negated:
                return None
            return {"receivers": matched}

        if cls._income_zero_fallback_needs_clarification(content):
            return None
        if re.search(
            r"\b(?:no one|nobody|none|no income|no benefits|not receiving|"
            r"doesn\s*t receive|don\s*t receive|does not receive|do not receive)\b",
            normalized,
        ) or words & {"no", "nope"}:
            return {"receivers": [], "no_one_receives": True}
        return None

    @classmethod
    def _member_name_tokens(cls, record: dict[str, Any]) -> set[str]:
        """First tokens of a member's recorded name and any nicknames."""
        candidates: list[str] = []
        name = record.get("name")
        if isinstance(name, str):
            candidates.append(name)
        aliases = record.get("aliases")
        if isinstance(aliases, list):
            candidates.extend(alias for alias in aliases if isinstance(alias, str))
        return {
            token
            for candidate in candidates
            for token in cls._normalize_spoken_text(candidate).split()[:1]
        }

    @classmethod
    def _income_more_value(cls, content: str) -> bool | None:
        normalized = cls._normalize_spoken_text(content)
        if re.search(
            r"\b(?:that s all|that s it|that s everything|nothing else|"
            r"nothing more|no more|no other|all done|nothing|none)\b",
            normalized,
        ):
            return False
        if re.search(
            r"\b(?:also|another|plus|one more|as well|there s more|more)\b",
            normalized,
        ):
            return True
        return cls._boolean_value(content)

    @classmethod
    def _income_packets_value(
        cls, context: LLMContext, content: str
    ) -> list[dict[str, Any]] | None:
        """Parse every income clause in one caller answer.

        A caller may give more than one source at once ("she gets $400 SSI and
        $200 food stamps"). Each clause becomes its own packet so the flow can
        record one function call per source.
        """
        if not cls._household_member_names(context):
            return None
        normalized = cls._normalize_spoken_text(content)
        if cls._income_source_needs_clarification(content):
            # No approved conversion from a range, bound, or variable amount to
            # the single whole-dollar value. Let the model ask for clarification.
            return None
        if re.search(r"social\s+security", normalized) and not re.search(
            r"retirement|disability|ssdi|\bssi\b", normalized
        ):
            # Ambiguous Social Security is handled by the clarification flow.
            return None
        clauses = re.split(r"(?<!\d),(?!\d)|;|\band\b", content, flags=re.IGNORECASE)
        packets: list[dict[str, Any]] = []
        for clause in clauses:
            packet = cls._income_clause_packet(clause)
            if packet is not None:
                packets.append(packet)
        return packets or None

    @classmethod
    def _income_clause_packet(cls, clause: str) -> dict[str, Any] | None:
        category = cls._income_category(clause)
        amount, period = cls._amount_and_period(clause)
        if category is None and amount is None:
            return None
        packet: dict[str, Any] = {}
        if category is not None:
            packet["category"] = category
        if amount is not None:
            packet["amount"] = amount
        if period:
            packet["period"] = period
        return packet

    @classmethod
    def _income_packet_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        packets = cls._income_packets_value(context, content)
        return packets[0] if packets else None

    @classmethod
    def _social_security_clarification(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        """Combine an earlier amount with the clarification answer."""
        last_assistant = (cls._last_message(context, "assistant") or "").casefold()
        if "retirement" not in last_assistant or "disability" not in last_assistant:
            return None
        normalized = cls._normalize_spoken_text(content)
        if "retirement" in normalized:
            category = "Social Security Retirement"
        elif "disability" in normalized:
            category = "Social Security Disability"
        elif "ssi" in normalized.split():
            category = "SSI"
        else:
            return None
        previous_answer = cls._previous_caller_message(context) or ""
        if cls._income_source_needs_clarification(previous_answer):
            return None
        amount, period = cls._amount_and_period(previous_answer)
        packet: dict[str, Any] = {"category": category}
        if amount is not None:
            packet["amount"] = amount
        if period:
            packet["period"] = period
        return packet

    @classmethod
    def _income_clarification_response(cls, context: LLMContext) -> str | None:
        user_content = cls._last_caller_message(context)
        if user_content is None:
            return None
        if cls._function_call_after_last_caller(context, "record_income_source"):
            return None
        normalized = cls._normalize_spoken_text(user_content)
        if not re.search(r"social\s+security", normalized):
            return None
        if re.search(r"retirement|disability|ssdi|\bssi\b", normalized):
            return None
        last_assistant = (cls._last_message(context, "assistant") or "").casefold()
        if "retirement" in last_assistant and "disability" in last_assistant:
            return None
        return "Is that Social Security retirement, disability, or SSI?"

    @classmethod
    def _income_correction_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        records = cls._household_member_records(context)
        if not records:
            return None
        normalized = cls._normalize_spoken_text(content)
        if cls._income_source_needs_clarification(content):
            return None
        if re.search(r"\bchild support (?:is )?for\b", normalized):
            # A beneficiary is not necessarily the person receiving the payment.
            return None
        words = set(normalized.split())
        person: str | None = None
        for record in records:
            name = record["name"]
            if record.get("is_caller") is True and words & {
                "i",
                "me",
                "my",
                "myself",
            }:
                person = name
                break
            if cls._member_name_tokens(record) & words:
                person = name
                break
        if person is None:
            return None
        category = cls._income_category(content)
        amount, period = cls._amount_and_period(content)
        remove = bool(
            re.search(
                r"\b(?:remove|delete|take\s+out|no\s+longer|doesn\s*t\s+get|"
                r"does\s+not\s+get|not\s+receiving)\b",
                normalized,
            )
        )
        if category is None and amount is None and not remove:
            return None
        correction: dict[str, Any] = {"person_name": person}
        if category is not None:
            correction["category"] = category
        if amount is not None:
            correction["amount"] = amount
        if period:
            correction["period"] = period
        if remove:
            correction["remove"] = True
        return correction

    @classmethod
    def _income_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, dict[str, dict[str, int | str]]] | None:
        members = cls._household_member_names(context)
        if not members:
            return None
        source = cls._confirmation_source(context, content)
        normalized_source = source.casefold()
        amount_pattern = r"(?<![\d,])\$?\s*(\d[\d,]*(?:\.\d+)?)"
        period_map = {
            "year": "Annually",
            "yearly": "Annually",
            "annual": "Annually",
            "month": "Monthly",
            "monthly": "Monthly",
            "week": "Weekly",
            "weekly": "Weekly",
            "biweekly": "Biweekly",
            "quarter": "Quarterly",
            "quarterly": "Quarterly",
        }
        category_patterns = (
            ("Child Support", r"child\s+support"),
            ("Social Security Retirement", r"social\s+security\s+retirement"),
            ("Social Security Disability", r"social\s+security\s+disability"),
            ("Unemployment Compensation", r"unemployment(?:\s+compensation)?"),
            ("Food Stamps", r"food\s+stamps?|snap"),
            ("TANF", r"\btanf\b"),
            ("SSI/SSDI combo", r"ssi\s*/\s*ssdi|ssi\s+ssdi"),
            ("SSI", r"\bssi\b"),
            ("Employment", r"employment|salary|wages?|odd\s+jobs?"),
        )
        income: dict[str, dict[str, dict[str, int | str]]] = {}
        clauses = re.split(r"(?<!\d),(?!\d)|;|\band\b", source, flags=re.IGNORECASE)
        for clause in clauses:
            amount_match = re.search(amount_pattern, clause)
            if amount_match is None:
                continue
            try:
                amount = int(float(amount_match.group(1).replace(",", "")))
            except ValueError:
                continue
            category = next(
                (
                    category
                    for category, pattern in category_patterns
                    if re.search(pattern, clause, re.IGNORECASE)
                ),
                None,
            )
            if category is None:
                continue
            period_match = re.search(
                r"(?:per|a)\s+(month|year|week)|\b(monthly|yearly|annual|weekly|biweekly|quarterly)\b",
                clause,
                re.IGNORECASE,
            )
            period = "Monthly"
            if period_match:
                period = period_map[
                    next(group for group in period_match.groups() if group)
                ]

            before_amount = clause[: amount_match.start()]
            member_phrase = before_amount
            member = None
            for marker in (" receives ", " receive ", " earns ", " earn ", " makes "):
                if marker in before_amount.casefold():
                    member_phrase = before_amount.split(marker, 1)[0]
                    break
            member = cls._income_member_name(member_phrase.strip(), members)
            if member is None:
                member = cls._income_member_name("I", members)
            if member is None:
                continue
            income.setdefault(member, {})[category] = {
                "amount": amount,
                "period": period,
            }

        for name, is_caller, adverse_party_name in members:
            if adverse_party_name:
                continue
            if re.search(
                rf"{re.escape(name)}[^.!?]*\b(?:no income|does not have any income|doesn't have any income)",
                normalized_source,
                re.IGNORECASE,
            ) or (
                is_caller
                and name not in income
                and re.search(
                    r"\b(?:no income|don't have any income|do not have any income|none)\b",
                    normalized_source,
                )
            ):
                income[name] = {
                    "No Household Income": {"amount": 0, "period": "Monthly"}
                }

        for name, _is_caller, adverse_party_name in members:
            if not adverse_party_name and name not in income:
                income[name] = {
                    "No Household Income": {"amount": 0, "period": "Monthly"}
                }

        if income:
            return income
        return None

    @classmethod
    def _address_confirmation_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, str] | None:
        last_assistant = cls._last_message(context, "assistant") or ""
        confirmed = cls._boolean_value(content) is True
        if confirmed and not any(
            phrase in last_assistant.casefold()
            for phrase in ("correct", "accurate", "all right", "sound right")
        ):
            return None
        if not confirmed and "record_address" not in last_assistant:
            return None

        source = (
            content
            if "record_address" in last_assistant and not confirmed
            else last_assistant
        )
        descriptor_match = re.search(
            r"street\s+as\s+(?P<street>.*?),\s*city\s+as\s+(?P<city>.*?),\s*"
            r"state\s+as\s+(?P<state>.*?),\s*(?:ZIP|zip)\s+code\s+as\s+"
            r"(?P<zip>\d{5}),\s*(?:and\s+)?county\s+as\s+(?P<county>[^.?]+)",
            source,
            re.IGNORECASE,
        )
        if descriptor_match:
            values = {
                key: value.strip(" ,.")
                for key, value in descriptor_match.groupdict().items()
            }
            street_match = re.match(
                r"(?P<street>.*?),\s*(?P<street_2>"
                r"(?:apt\.?|apartment|suite|unit|#)\s*[^,]+)$",
                values["street"],
                re.IGNORECASE,
            )
            if street_match:
                values["street"] = street_match.group("street").strip()
                values["street_2"] = street_match.group("street_2").strip()
            if values["county"].casefold().startswith("in ") or not values[
                "county"
            ].casefold().endswith("county"):
                if values["state"].casefold() == "virginia":
                    values["state"] = "VA"
                values["county"] = re.sub(
                    r"^(?:in|the\s+county\s+of)\s+",
                    "",
                    values["county"],
                    flags=re.IGNORECASE,
                ).strip()
            return values

        address_match = re.search(
            r"(?P<street>\d+\s+[^,]+?)(?:,\s*(?P<street_2>"
            r"(?:apt\.?|apartment|suite|unit|#)\s*[^,]+))?,\s*"
            r"(?P<city>[^,]+),\s*(?P<state>[A-Za-z .]+?)\s+(?P<zip>\d{5}),\s*"
            r"(?P<county>[^,.?]+)",
            source,
            re.IGNORECASE,
        )
        if not address_match:
            return None
        values = {
            key: value.strip(" ,.")
            for key, value in address_match.groupdict().items()
            if value is not None
        }
        if values["state"].casefold() == "virginia":
            values["state"] = "VA"
        values["county"] = re.sub(
            r"^(?:in|the\s+county\s+of)\s+", "", values["county"], flags=re.IGNORECASE
        ).strip()
        return values

    @classmethod
    def _household_members_confirmation(
        cls, context: LLMContext, content: str
    ) -> list[dict[str, Any]] | None:
        state = cls._state_snapshot(context)
        composition = state.get("household_composition") if state is not None else None
        expected_count = None
        if isinstance(composition, dict):
            adults = composition.get("number_of_adults")
            children = composition.get("number_of_children")
            if isinstance(adults, int) and isinstance(children, int):
                expected_count = adults + children

        assistant_messages: list[str] = []
        for message in reversed(context.get_messages()):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            message_content = message.get("content")
            if isinstance(message_content, str):
                assistant_messages.append(message_content)
        normal_confirmation = next(
            (
                message
                for message in assistant_messages
                if "household members are" in message.casefold()
            ),
            None,
        )
        latest_assistant = assistant_messages[0] if assistant_messages else ""
        sources: list[str] = []
        if normal_confirmation is not None:
            sources.append(normal_confirmation)
        if "record_household_members" in latest_assistant:
            sources.append(latest_assistant)
        # If the caller supplies every missing name in one answer, record the
        # complete list directly. This avoids asking the small model to invent
        # surnames or adverse-party relationships.
        direct_members = cls._household_members_from_answer(content)
        if direct_members:
            caller_names = state.get("names") if state is not None else None
            caller_name = None
            if isinstance(caller_names, dict):
                names = caller_names.get("names")
                if isinstance(names, list) and names:
                    first_name = names[0]
                    if isinstance(first_name, dict):
                        parts = [
                            value
                            for part in ("first", "middle", "last", "suffix")
                            if isinstance(value := first_name.get(part), str)
                            and value.strip()
                        ]
                        caller_name = " ".join(parts)
            candidate: list[dict[str, Any]] = []
            if caller_name:
                candidate.append(
                    {"name": caller_name, "relationship": "self", "is_caller": True}
                )
            candidate.extend(
                {**member, "is_caller": False} for member in direct_members
            )
            if expected_count is not None and len(candidate) > expected_count:
                adverse_state = state.get("adverse_parties") if state else None
                adverse_parties = (
                    adverse_state.get("adverse_parties")
                    if isinstance(adverse_state, dict)
                    else None
                )
                adverse_names = {
                    cls._normalize_spoken_text(
                        " ".join(
                            value
                            for part in ("first", "middle", "last", "suffix")
                            if isinstance(party, dict)
                            and isinstance(value := party.get(part), str)
                            and value.strip()
                        )
                    )
                    for party in adverse_parties or []
                    if isinstance(party, dict)
                }
                filtered = [
                    member
                    for member in candidate
                    if member.get("is_caller")
                    or cls._normalize_spoken_text(str(member.get("name", "")))
                    not in adverse_names
                ]
                if len(filtered) == expected_count:
                    candidate = filtered
            if expected_count is None or len(candidate) == expected_count:
                return candidate

        if (
            cls._boolean_value(content) is not True
            and "record_household_members" not in latest_assistant
        ):
            return None
        if not sources and cls._boolean_value(content) is not True:
            return None

        members: list[dict[str, Any]] = []
        for source in sources:
            segment_match = re.search(
                r"household members are\s+(.*?)(?:is that|are you sure|\?)",
                source,
                re.IGNORECASE,
            )
            segment = segment_match.group(1) if segment_match else source
            matches = re.findall(
                r"([A-Z][A-Za-z'-]*(?:\s+[A-Z][A-Za-z'-]*)*)\s+\(([^)]+)\)",
                segment,
            )
            if not matches:
                matches = re.findall(
                    r"name:<\|\"\|>([^<]+)<\|\"\|>,relationship:<\|\"\|>([^<]+)",
                    source,
                )
            if matches:
                members = [
                    {
                        "name": name.strip(),
                        "relationship": relationship.strip(),
                        "is_caller": relationship.strip().casefold() == "self",
                    }
                    for name, relationship in matches
                ]
                break

        if not members and "record_household_members" in latest_assistant:
            pairs = re.findall(
                r"([A-Za-z][A-Za-z' -]+?)\s+is\s+my\s+([A-Za-z-]+)", content
            )
            caller_names = state.get("names") if state is not None else None
            caller_name = None
            if isinstance(caller_names, dict):
                names = caller_names.get("names")
                if isinstance(names, list) and names:
                    first_name = names[0]
                    if isinstance(first_name, dict):
                        parts: list[str] = []
                        for part in ("first", "middle", "last", "suffix"):
                            value = first_name.get(part)
                            if isinstance(value, str):
                                parts.append(value)
                        caller_name = " ".join(parts)
            if caller_name:
                members.append(
                    {"name": caller_name, "relationship": "self", "is_caller": True}
                )
            members.extend(
                {
                    "name": name.strip(),
                    "relationship": relationship.strip(),
                    "is_caller": False,
                }
                for name, relationship in pairs
            )

        # A small caller model often answers a natural confirmation instead of
        # reproducing the parenthesized member format from the prompt. Recover
        # those names locally before allowing the tool call to go to the model.
        if not members and cls._boolean_value(content) is True:
            caller_names = state.get("names") if state is not None else None
            caller_name = None
            if isinstance(caller_names, dict):
                names = caller_names.get("names")
                if isinstance(names, list) and names:
                    first_name = names[0]
                    if isinstance(first_name, dict):
                        parts = [
                            value
                            for part in ("first", "middle", "last", "suffix")
                            if isinstance(value := first_name.get(part), str)
                            and value.strip()
                        ]
                        caller_name = " ".join(parts)

            natural_sources = [
                cls._previous_caller_message(context),
                normal_confirmation,
            ]
            for source in natural_sources:
                if not isinstance(source, str):
                    continue
                extracted = cls._household_members_from_answer(source)
                if not extracted:
                    continue
                candidate: list[dict[str, Any]] = []
                if caller_name:
                    candidate.append(
                        {
                            "name": caller_name,
                            "relationship": "self",
                            "is_caller": True,
                        }
                    )
                candidate.extend({**member, "is_caller": False} for member in extracted)
                # Do not use an under-complete natural extraction: the remote
                # model can still ask for the one missing member in that case.
                if expected_count is None or len(candidate) == expected_count:
                    members = candidate
                    break

        if expected_count is not None and len(members) != expected_count:
            return None
        return members or None

    @classmethod
    def _no_income_confirmation(
        cls, context: LLMContext, content: str
    ) -> dict[str, dict[str, dict[str, int | str]]] | None:
        if cls._boolean_value(content) is not True:
            return None
        assistant = cls._last_message(context, "assistant") or ""
        if "no income" not in assistant.casefold():
            return None
        state = cls._state_snapshot(context)
        household = state.get("household_members") if state is not None else None
        members = household.get("members") if isinstance(household, dict) else None
        if not isinstance(members, list):
            return None

        income: dict[str, dict[str, dict[str, int | str]]] = {}
        for member in members:
            if not isinstance(member, dict):
                return None
            name = member.get("name")
            if not isinstance(name, str) or not name.strip():
                return None
            income[name] = {"No Household Income": {"amount": 0, "period": "Monthly"}}
        return income or None

    @classmethod
    def _household_members_from_answer(cls, content: str) -> list[dict[str, str]]:
        """Extract plainly stated household names for the composition function."""
        members: list[dict[str, str]] = []
        name_pattern = r"[A-Z][A-Za-z'-]*"
        ignored_names = {
            "I",
            "My",
            "Our",
            "The",
            "And",
            "Age",
            "Aged",
            "Under",
            "From",
            "With",
        }

        def add_member(name: str, relationship: str) -> None:
            cleaned = re.sub(r"\s*\([^)]*\)", "", name).strip(' ,;:."')
            cleaned = re.sub(
                r",?\s+(?:age|aged)\s+\d+.*$",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            if not re.fullmatch(
                rf"{name_pattern}(?:\s+{name_pattern}){{0,2}}", cleaned
            ):
                return
            if cleaned in ignored_names:
                return
            member = {"name": cleaned, "relationship": relationship}
            normalized_name = cls._normalize_spoken_text(cleaned)
            for existing in members:
                if cls._normalize_spoken_text(existing["name"]) != normalized_name:
                    continue
                if existing["relationship"] == "child" and relationship != "child":
                    existing["relationship"] = relationship
                return
            members.append(member)

        # Named singular relationships: "my daughter Brianna" and
        # "my son is Noah" / "my daughter named Olivia".
        singular_pattern = re.compile(
            rf"\b(?:my|our|a|an|one|the)\s+(?:[0-9]+(?:\s+|-)?year(?:\s+|-)?old\s+)?"
            rf"(?P<relationship>daughter|son|child|kid|boyfriend|girlfriend|"
            rf"partner|roommate)\b\s*(?:named|called|is)?\s*"
            rf"(?P<name>{name_pattern}(?:\s+{name_pattern}){{0,2}}?)"
            rf"(?=\s+(?:and|or)\b|[,.!?]|$)",
            re.IGNORECASE,
        )
        for match in singular_pattern.finditer(content):
            relationship = match.group("relationship").casefold()
            add_member(match.group("name"), relationship)

        relationship_pattern = re.compile(
            r"\b(?P<relationship>daughter|son|boyfriend|girlfriend|partner|"
            r"child|children|kid|kids)\b",
            re.IGNORECASE,
        )
        for match in relationship_pattern.finditer(content):
            relationship = match.group("relationship").casefold()
            relationship_value = (
                "child"
                if relationship
                in {"child", "children", "kid", "kids", "daughter", "son"}
                else relationship
            )
            tail = re.split(r"[.!?]", content[match.end() :], maxsplit=1)[0]
            if relationship in {"boyfriend", "girlfriend", "partner", "roommate"}:
                name_match = re.search(
                    rf"(?:named|called|is)?\s*(?P<name>{name_pattern}(?:\s+{name_pattern}){{0,2}})",
                    tail,
                    re.IGNORECASE,
                )
                if name_match:
                    add_member(name_match.group("name"), relationship_value)
                continue

            # A list after "children:" or "children are" is best handled by
            # its delimiters. This covers both "James and Thomas" and
            # "Michael, age 17; Sophie, age 12; and Emma, age 8".
            list_segment = tail.lstrip(" ,;:")
            list_segment = re.sub(
                r"^(?:are|named|called)\s+", "", list_segment, flags=re.IGNORECASE
            )
            for list_match in re.finditer(
                rf"(?:^|[,;:]|\band\s+)\s*(?P<name>{name_pattern})"
                rf"(?=\s*(?:,?\s*(?:age|aged)\b|[,;.]|\band\b|$))",
                list_segment,
                re.IGNORECASE,
            ):
                add_member(list_match.group("name"), relationship_value)

        return members

    @classmethod
    def _household_confirmation_value(
        cls, context: LLMContext, content: str
    ) -> bool | None:
        boolean_value = cls._boolean_value(content)
        composition = cls._household_composition_value(content)
        assistant = cls._last_message(context, "assistant") or ""
        proposed = cls._household_composition_value(assistant)
        if (
            composition is not None
            and proposed is not None
            and composition == proposed
            and any(
                phrase in assistant.casefold()
                for phrase in ("correct", "confirm", "household", "adult", "children")
            )
        ):
            return True

        if boolean_value is not None:
            return boolean_value
        return None

    @classmethod
    def _confirmed_household_composition_value(
        cls, context: LLMContext, content: str
    ) -> dict[str, Any] | None:
        if cls._boolean_value(content) is not True:
            return None

        messages = context.get_messages()
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            assistant_content = message.get("content")
            if not isinstance(assistant_content, str):
                continue
            composition = cls._household_composition_value(assistant_content)
            if composition is None or "correct" not in assistant_content.casefold():
                continue

            adults, children = composition
            arguments: dict[str, Any] = {
                "number_of_other_adults": adults,
                "number_of_children": children,
            }
            for prior in reversed(messages[:index]):
                if isinstance(prior, dict) and prior.get("role") == "user":
                    prior_content = prior.get("content")
                    if isinstance(prior_content, str):
                        known_members = cls._household_members_from_answer(
                            prior_content
                        )
                        if known_members:
                            arguments["known_members"] = known_members
                    break
            return arguments

        return None

    @classmethod
    def _household_counts(cls, content: str) -> tuple[int | None, int | None]:
        """Extract ``(other_adults, children)``; either may be ``None``."""
        normalized = cls._normalize_spoken_text(content)
        count_pattern = r"(?:0|[1-9][0-9]*|" + "|".join(cls._COUNT_WORDS) + r")"

        def find_count(pattern: str) -> int | None:
            match = re.search(pattern, normalized)
            if not match:
                return None
            value = match.group(1)
            return int(value) if value.isdigit() else cls._COUNT_WORDS[value]

        if re.fullmatch(
            r"(?:none|nobody|no one(?: else)?|nothing|not anyone|no)", normalized
        ):
            return 0, 0

        children = find_count(rf"\b({count_pattern})\s+(?:under\s+18\s+)?children?\b")
        if children is None:
            children = find_count(rf"\b({count_pattern})\s+kids?\b")
        if children is None and re.search(
            r"\b(?:no|zero|none)\s+(?:(?:under\s+18)\s+)?(?:children|kids)"
            r"(?:\s+under\s+18)?\b",
            normalized,
        ):
            children = 0
        if children is None and re.search(
            r"\b(?:don\s*t|do not|doesn\s*t|does not)\s+have\s+(?:any\s+)?"
            r"(?:children|kids)\b",
            normalized,
        ):
            children = 0
        if children is None and re.search(
            r"\b(?:my|a|an|one|1)\s+(?:[0-9]+\s*year\s*old\s+)?"
            r"(?:daughter|son|child|kid)\b",
            normalized,
        ):
            children = 1

        adults = find_count(rf"\b({count_pattern})\s+other\s+adults?\b")
        if adults is None and re.search(
            r"\b(?:no|zero)\s+other\s+adults?\b", normalized
        ):
            adults = 0
        if adults is None:
            total_adults = find_count(
                rf"\b({count_pattern})\s+adults?\s+(?:including|with)\s+"
                r"(?:myself|me|the caller)\b"
            )
            if total_adults is not None:
                adults = max(0, total_adults - 1)
        if (
            adults is None
            and re.search(
                r"\b(?:it\s+is|its|it)\s+me\b|\b(?:the|an?)?\s*only\s+adult\b|"
                r"\b(?:just|only)\s+me\b|\bone\s+adult\b",
                normalized,
            )
            and not re.search(
                r"\b(?:boyfriend|girlfriend|partner|roommate|husband|wife|spouse)\b",
                normalized,
            )
        ):
            adults = 0
            if children is None and not re.search(
                r"\b(?:brother|sister|mother|father|mom|dad|husband|wife|spouse|"
                r"son|daughter|child|kid|children|family|parent|adult|uncle|aunt|"
                r"cousin|nephew|niece|grandmother|grandfather)\b",
                normalized,
            ):
                children = 0
        if adults is None and re.search(r"\blive\s+alone\b", normalized):
            adults = 0
            if children is None:
                children = 0
        if adults is None:
            adults = find_count(
                rf"\b({count_pattern})\s+(?:of\s+)?(?:other\s+)?adults?\b"
            )
        if adults is None:
            inferred = cls._inferred_adult_relationships(normalized)
            if inferred is not None:
                adults = len(inferred)
                if (
                    inferred == {"spouse"}
                    and children is None
                    and not re.search(
                        r"\b(?:son|daughter|child|children|kid|kids|baby)\b",
                        normalized,
                    )
                ):
                    children = 0
        if (
            adults is None
            and children is not None
            and re.search(
                r"\b(?:live|it\s+is|it's)\b.*\b(?:children|kids|daughter|son)\b",
                normalized,
            )
        ):
            adults = 0

        return adults, children

    @classmethod
    def _household_missing_count_prompt(cls, content: str) -> str | None:
        """Ask for the one household count missing from a caller answer."""
        adults, children = cls._household_counts(content)
        if children is not None and adults is None:
            return "Besides you, how many other adults live in your household?"
        if adults is not None and children is None:
            return "How many children under 18 live in your household?"
        return None

    @classmethod
    def _household_composition_value(cls, content: str) -> tuple[int, int] | None:
        adults, children = cls._household_counts(content)
        if adults is None or children is None:
            return None
        return adults, children

    @classmethod
    def _household_composition_from_context(
        cls, context: LLMContext, content: str
    ) -> tuple[int, int] | None:
        """Combine answers when the two household counts were given separately."""
        composition = cls._household_composition_value(content)
        if composition is not None:
            return composition

        caller_messages = cls._caller_messages(context)
        if len(caller_messages) < 2:
            return None
        # A missing-count follow-up is a new assistant turn, so the answer that
        # supplies the other count is normally the immediately preceding caller
        # message. Try a few recent answers without allowing unrelated old turns
        # to dominate the extraction.
        for start in range(max(0, len(caller_messages) - 4), len(caller_messages) - 1):
            combined = " ".join(caller_messages[start:])
            composition = cls._household_composition_value(combined)
            if composition is not None:
                return composition
        return None

    @classmethod
    def _names_value(
        cls, context: LLMContext, content: str
    ) -> list[dict[str, str]] | None:
        """Extract an additional caller name before asking the local model."""
        normalized = content.casefold()
        if cls._boolean_value(content) is False and not re.search(
            r"\b(?:maiden|birth|former|previous|legal|nick)\s+name\b",
            normalized,
        ):
            return []

        type_aliases = (
            ("maiden name", "Maiden Name"),
            ("birth name", "Maiden Name"),
            ("former name", "Former Name"),
            ("previous name", "Former Name"),
            ("nickname", "Nickname"),
            ("legal name", "Legal Name"),
        )
        assistant_history = " ".join(
            message
            for message in (
                item.get("content")
                for item in context.get_messages()
                if isinstance(item, dict) and item.get("role") == "assistant"
            )
            if isinstance(message, str)
        ).casefold()
        hinted_type = next(
            (value for alias, value in type_aliases if alias in assistant_history),
            "Former Name",
        )

        def name_from(source: str) -> tuple[str, str] | None:
            name_pattern = r"[A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){1,3}"
            type_value = next(
                (value for alias, value in type_aliases if alias in source.casefold()),
                hinted_type,
            )
            match = re.search(
                rf"\b(?:my|the)\s+(?:maiden|birth|former|previous|legal|nick)"
                rf"\s+name(?:\s+(?:is|was))?\s*[:,-]?\s*(?P<name>{name_pattern})"
                rf"(?=\s*[,.!?]|$)",
                source,
                re.IGNORECASE,
            )
            if match is None:
                match = re.search(
                    rf"\b(?:my|the)\s+(?:maiden|birth|former|previous|legal|nick)"
                    rf"\s+name\b[^.!?]*?\b(?:is|was)\s*(?P<name>{name_pattern})"
                    rf"(?=\s*[,.!?]|$)",
                    source,
                    re.IGNORECASE,
                )
            if match is None:
                match = re.search(
                    rf"(?P<name>{name_pattern})\s*,?\s*(?:my\s+)?"
                    rf"(?:maiden|birth|former|previous|legal|nick)\s+name\b",
                    source,
                    re.IGNORECASE,
                )
            if match is None:
                simple_match = re.fullmatch(
                    rf"\s*(?P<name>{name_pattern})\s*[.!?]?\s*", source
                )
                if simple_match and type_value != "Former Name":
                    match = simple_match
            if match is None:
                return None
            candidate = " ".join(match.group("name").split())
            if any(
                not part[:1].isupper()
                or part.casefold() in {"such", "as", "a", "the", "type", "is", "and"}
                for part in candidate.split()
            ):
                return None
            return candidate, type_value

        sources = [content]
        previous = cls._previous_caller_message(context)
        if previous is not None:
            if any(alias in normalized for alias, _value in type_aliases):
                sources.append(f"{previous}, {content}")
            sources.append(previous)
        assistant = cls._last_message(context, "assistant") or ""
        if cls._boolean_value(content) is True and assistant:
            sources.append(assistant)

        extracted: tuple[str, str] | None = None
        for source in sources:
            extracted = name_from(source)
            if extracted is not None:
                break
        if extracted is None:
            return None

        name, name_type = extracted
        parts = name.split()
        if len(parts) == 1:
            state = cls._state_snapshot(context) or {}
            current = state.get("names")
            current_names = current.get("names") if isinstance(current, dict) else None
            if isinstance(current_names, list) and current_names:
                legal = current_names[0]
                if isinstance(legal, dict) and isinstance(legal.get("last"), str):
                    parts.append(legal["last"])
        if len(parts) < 2 or len(parts) > 4:
            return None

        result: dict[str, str] = {
            "first": parts[0],
            "last": parts[-1],
            "type": name_type,
        }
        if len(parts) > 2:
            result["middle"] = " ".join(parts[1:-1])
        return [result]

    def _deterministic_function_requests(
        self, context: LLMContext
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return every function call the current caller turn should produce.

        Most steps produce one call. A caller who gives several income sources
        in one answer produces one call per source; the flow runs them in the
        same turn and transitions once to the last returned node.
        """
        tools = self._tools_by_name(context)
        for name in getattr(self, "_phone_llm_active_tool_names", frozenset()):
            tools.setdefault(name, None)
        user_content = self._last_caller_message(context)
        if (
            "record_income_source" in tools
            and user_content is not None
            and not self._function_call_after_last_caller(
                context, "record_income_source"
            )
        ):
            words = set(self._normalize_spoken_text(user_content).split())
            if any(
                self._member_name_tokens(record) & words
                for record in self._household_member_records(context)
            ):
                # Named recipients need model attribution, including zero income.
                return []
            packets = self._income_packets_value(context, user_content)
            if packets is not None and len(packets) > 1:
                return [("record_income_source", packet) for packet in packets]
        request = self._deterministic_function_request(context)
        return [request] if request is not None else []

    def _deterministic_function_request(
        self, context: LLMContext
    ) -> tuple[str, dict[str, Any]] | None:
        tools = self._tools_by_name(context)
        for name in getattr(self, "_phone_llm_active_tool_names", frozenset()):
            tools.setdefault(name, None)

        user_content = self._last_caller_message(context)
        if not tools:
            return None

        if "record_language" in tools:
            return "record_language", {
                "language": (
                    self._language_value(user_content)
                    if user_content is not None
                    else None
                ),
            }

        if user_content is None:
            return None

        if "record_ssn_last_4" in tools:
            ssn_value = self._ssn_value(context, user_content)
            if ssn_value is not None:
                ssn, reason = ssn_value
                arguments: dict[str, Any] = {"ssn_last_4": ssn}
                if reason is not None:
                    arguments["ssn_unavailable_reason"] = reason
                return "record_ssn_last_4", arguments

        if "record_date_of_birth" in tools:
            date_of_birth = self._date_of_birth_value(context, user_content)
            if date_of_birth is not None:
                return "record_date_of_birth", {"date_of_birth": date_of_birth}

        if "record_names" in tools:
            names = self._names_value(context, user_content)
            if names is not None:
                return "record_names", {"names": names}

        if "record_service_area" in tools and not self._function_call_after_last_caller(
            context, "record_service_area"
        ):
            return "record_service_area", {"location": user_content.strip()}

        if "record_case_type" in tools:
            if _app_owned_case_tool(self, context) == case_type.ISSUE_TOOL:
                return case_type.ISSUE_TOOL, {}
            return "record_case_type", {
                "case_description": self._case_description_value(context, user_content)
            }

        if "record_adverse_parties" in tools:
            adverse_parties = self._adverse_party_value(context, user_content)
            if adverse_parties is None:
                adverse_parties = self._adverse_party_initial_value(
                    context, user_content
                )
            if adverse_parties is not None:
                return "record_adverse_parties", adverse_parties

        if "record_household_members" in tools:
            members = self._household_members_confirmation(context, user_content)
            if members is not None:
                return "record_household_members", {"members": members}

        if "confirm_household_composition" in tools:
            confirmation = self._household_confirmation_value(context, user_content)
            if confirmation is not None:
                return "confirm_household_composition", {"confirmed": confirmation}

        if "record_income" in tools:
            income = self._income_value(context, user_content)
            if income is not None:
                return "record_income", {"income": income}
            income = self._no_income_confirmation(context, user_content)
            if income is not None:
                return "record_income", {"income": income}

        if "record_income_who_receives" in tools:
            receivers = self._income_receivers_value(context, user_content)
            if receivers is not None:
                return "record_income_who_receives", receivers

        if "record_dv_exclusion" in tools and not self._function_call_after_last_caller(
            context, "record_dv_exclusion"
        ):
            normalized = self._normalize_spoken_text(user_content)
            if self._DV_EXCLUSION_DECLINE_RE.search(normalized):
                return "record_dv_exclusion", {}
            exclusion = self._dv_exclusion_value(user_content)
            if exclusion is not None:
                return "record_dv_exclusion", exclusion

        if (
            "record_income_source" in tools
            and not self._function_call_after_last_caller(
                context, "record_income_source"
            )
        ):
            # Packet rejection must not fall through to zero/unknown-income
            # fallbacks or reuse a prior Social Security amount.
            if self._income_source_needs_clarification(user_content):
                return None
            clarification = self._social_security_clarification(context, user_content)
            if clarification is not None:
                return "record_income_source", clarification
            packet = self._income_packet_value(context, user_content)
            if packet is not None and "amount" in packet:
                return "record_income_source", packet
            if self._income_zero_fallback_needs_clarification(user_content):
                return None
            normalized = self._normalize_spoken_text(user_content)
            if re.search(
                r"\b(?:no income|no money|doesn\s*t work|does not work|unemployed|"
                r"no job|not working|no earnings|no benefits|nothing)\b",
                normalized,
            ):
                return "record_income_source", {
                    "category": "No Household Income",
                    "amount": 0,
                    "period": "Monthly",
                }
            if re.search(
                r"\b(?:don\s*t know|do not know|not sure|no idea|rather not say|"
                r"prefer not to say|refuse)\b",
                normalized,
            ):
                return "record_income_source", {
                    "category": "Income Not Provided",
                    "amount": 0,
                    "period": "Monthly",
                }
            if packet is not None:
                return "record_income_source", packet

        if "record_income_more" in tools and not self._function_call_after_last_caller(
            context, "record_income_more"
        ):
            has_more = self._income_more_value(user_content)
            if has_more is not None:
                return "record_income_more", {"has_more": has_more}

        if (
            "confirm_income_summary" in tools
            and not self._function_call_after_last_caller(
                context, "confirm_income_summary"
            )
        ):
            normalized = self._normalize_spoken_text(user_content)
            if re.search(
                r"\b(?:but|actually|wait|change|wrong|incorrect|instead|"
                r"remove|take out|not right|except|not what i said|go back)\b",
                normalized,
            ) and not re.search(r"\bno changes\b", normalized):
                return "confirm_income_summary", {"confirmed": False}

        if (
            "record_income_correction" in tools
            and not self._function_call_after_last_caller(
                context, "record_income_correction"
            )
        ):
            correction = self._income_correction_value(context, user_content)
            if correction is not None:
                return "record_income_correction", correction

        if (
            "record_income_essential_expenses" in tools
            and not self._function_call_after_last_caller(
                context, "record_income_essential_expenses"
            )
            and user_content.strip()
        ):
            return "record_income_essential_expenses", {
                "explanation": user_content.strip()
            }

        if "record_address" in tools:
            address = self._address_confirmation_value(context, user_content)
            if address is not None:
                return "record_address", address

        if "record_household_composition" in tools:
            confirmed_composition = self._confirmed_household_composition_value(
                context, user_content
            )
            if confirmed_composition is not None:
                return "record_household_composition", confirmed_composition

            composition = self._household_composition_from_context(
                context, user_content
            )
            if composition is not None:
                adults, children = composition
                arguments: dict[str, Any] = {
                    "number_of_other_adults": adults,
                    "number_of_children": children,
                }
                known_members = self._household_members_from_answer(user_content)
                if known_members:
                    arguments["known_members"] = known_members
                return "record_household_composition", arguments

        for asset_tool in (
            "record_assets_cash_accounts",
            "record_assets_investments",
            "record_assets_other_property",
        ):
            if asset_tool not in tools:
                continue
            assets = self._asset_value(context, user_content, asset_tool)
            if assets is not None:
                return asset_tool, {"assets": assets}

        if "record_assets_list" in tools:
            confirmation = self._boolean_value(user_content)
            last_assistant = self._last_message(context, "assistant") or ""
            asset_summary = any(
                phrase in last_assistant.casefold()
                for phrase in (
                    "asset",
                    "savings",
                    "checking",
                    "jewelry",
                    "does that sound right",
                )
            )
            no_assets = (
                re.search(
                    r"\b(?:no|none|nothing|don't|do not|without)\b[^.!?]*"
                    r"\b(?:assets?|property|savings|cash|investments?)\b",
                    user_content,
                    re.IGNORECASE,
                )
                is not None
            )
            if (
                confirmation is True
                or no_assets
                or (
                    asset_summary
                    and re.search(r"\$?\s*\d[\d,]*", user_content) is not None
                )
            ):
                return "record_assets_list", {}

        empty_asset_tool = next(
            (name for name in self._EMPTY_ASSET_TOOLS if name in tools), None
        )
        if empty_asset_tool is not None and self._boolean_value(user_content) is False:
            return empty_asset_tool, {"assets": []}

        if "record_phone_type" in tools:
            phone_type = self._phone_type_value(user_content)
            if phone_type is not None:
                return "record_phone_type", {"phone_type": phone_type}

            confirmation = self._boolean_value(user_content)
            last_assistant = self._last_message(context, "assistant") or ""
            if confirmation is True and "correct" in last_assistant.casefold():
                phone_type = self._phone_type_value(last_assistant)
                if phone_type is not None:
                    return "record_phone_type", {"phone_type": phone_type}

        for referral_tool in (
            "send_general_referral_and_end",
            "send_case_type_referral_and_end",
            "send_over_limit_referral_and_end",
        ):
            if referral_tool not in tools:
                continue
            normalized = self._normalize_spoken_text(user_content)
            if re.search(r"\b(?:text|sms|message|mensaje|texto)\b", normalized):
                return referral_tool, {"delivery_method": "text"}
            if re.search(r"\b(?:phone|call|telephone|telefono|teléfono)\b", normalized):
                return referral_tool, {"delivery_method": "phone"}

        if "record_phone_number" in tools:
            confirmation = self._boolean_value(user_content)
            last_assistant = self._last_message(context, "assistant") or ""
            phone_number = self._state_phone_number(context)
            if (
                confirmation is True
                and phone_number is not None
                and "correct" in last_assistant.casefold()
            ):
                return "record_phone_number", {"phone_number": phone_number}

        for function_name, argument_name in self._BOOLEAN_TOOLS.items():
            if function_name not in tools:
                continue
            boolean_value = self._boolean_value(user_content)
            if boolean_value is None:
                return None
            arguments: dict[str, Any] = {argument_name: boolean_value}
            if function_name == "record_citizenship":
                arguments["answer_was_explicit"] = True
            return function_name, arguments

        return None

    def _global_interaction_request(
        self, context: LLMContext
    ) -> tuple[str, str] | None:
        """Handle bounded interaction controls before model inference.

        Only exact normalized phrases qualify so ordinary answers are never
        hijacked. Repeat replays the current step's question; stop ends the
        call through the flow's global function so persistence still runs.
        """
        user_content = self._last_caller_message(context)
        if user_content is None:
            return None
        if self._function_call_after_last_caller(context, "end_conversation"):
            return None
        normalized = self._normalize_spoken_text(user_content)
        if normalized in self._GLOBAL_END_PHRASES:
            if "end_conversation" in self._tools_by_name(context):
                return ("end", "")
            return None
        if normalized in self._GLOBAL_REPEAT_PHRASES:
            question = self._opening_prompt(context) or self._last_message(
                context, "assistant"
            )
            if question and question.strip():
                return ("repeat", question)
        return None

    def _record_extraction_outcome(self, source: str, tool: str = "") -> None:
        recorder = self._telemetry
        if isinstance(recorder, TelemetryRecorder):
            recorder.record_extraction(source, tool)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        # Recovery consumes tool calls before they become LLMTextFrames. This
        # final guard also covers assistant text emitted outside model inference.
        if direction == FrameDirection.DOWNSTREAM:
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

    async def run_function_calls(self, function_calls) -> None:
        calls = list(function_calls)
        if calls:
            self._phone_case_dispatched = True
        await super().run_function_calls(calls)

    async def _push_llm_text(self, text: str) -> None:
        """Stream text, but hold back unparsed tool-call markup.

        PhoneLLM occasionally emits its native ``call:name{...}`` tool syntax
        (sometimes wrapped in pipe-delimited tags) instead of the qwen3_coder
        XML the server parser expects. Those blocks arrive as ordinary content
        chunks, so without this guard they would be spoken to the caller.
        """
        if self._markup_context is None:
            await super()._push_llm_text(text)
            return
        if self._markup_case_tool:
            self._markup_buffer += text
            return
        text = self._markup_buffer + text
        self._markup_buffer = ""
        start = find_tool_markup_start(text)
        if start is None:
            await super()._push_llm_text(text)
            return
        if start > 0:
            await super()._push_llm_text(text[:start])
        self._markup_buffer = text[start:]

    async def get_chat_completions(self, context: LLMContext) -> Any:
        stream = await super().get_chat_completions(context)
        # PIPECAT_TOOL_STREAM_WORKAROUND TODO(remove): see the adapter module and
        # tests/test_pipecat_tool_stream_upstream.py before removing this wrapper.
        return normalize_tool_stream(
            log_llm_response(
                stream,
                call_id=self._telemetry.call_id if self._telemetry is not None else "",
                model=str(self._settings.model),
            )
        )

    async def _process_context_with_markup_fallback(self, context: LLMContext) -> None:
        """Run inference and recover tool calls that arrived as text markup."""
        case_tool = self._markup_case_tool = _app_owned_case_tool(self, context)
        self._phone_case_dispatched = False
        self._markup_context = context
        self._markup_buffer = ""
        try:
            logger.info(
                "Conversational LLM request: call_id={} model={}",
                self._telemetry.call_id if self._telemetry is not None else "",
                self._settings.model,
            )
            await super()._process_context(context)
        except UnsupportedToolStreamError as error:
            # PIPECAT_TOOL_STREAM_WORKAROUND TODO(remove): do not recover markup
            # from a rejected structured response or retry its possible effects.
            self._markup_buffer = ""
            logger.warning(
                "PIPECAT_TOOL_STREAM_WORKAROUND rejected response: "
                "call_id={} response_id={} reason={}",
                self._telemetry.call_id if self._telemetry is not None else "",
                error.response_id,
                error,
            )
            if case_tool:
                if not self._phone_case_dispatched:
                    await _dispatch_case_turn(self, context, case_tool)
            else:
                repair = self._opening_prompt(context) or self._DID_NOT_CATCH_PROMPT
                await super()._push_llm_text(repair)
            return
        except OpenAIAPIError:
            if not case_tool:
                raise
            if not self._phone_case_dispatched:
                await _dispatch_case_turn(self, context, case_tool)
            return
        finally:
            buffer = self._markup_buffer
            self._markup_context = None
            self._markup_buffer = ""
            self._markup_case_tool = None

        if case_tool and self._phone_case_dispatched:
            return
        if not buffer or (start := find_tool_markup_start(buffer, final=True)) is None:
            if case_tool:
                await _dispatch_case_turn(self, context, case_tool)
            elif buffer:
                await super()._push_llm_text(buffer)
            return

        parsed = self._parse_streamed_tool_call(
            buffer[start:] if case_tool else buffer, context
        )
        if parsed is not None:
            name, arguments = parsed
            active_tools = set(self._tools_by_name(context)) | set(
                getattr(self, "_phone_llm_active_tool_names", frozenset())
            )
            if name in active_tools:
                logger.info("PhoneLLM recovered unparsed tool-call markup for {}", name)
                await self.run_function_calls(
                    [
                        FunctionCallFromLLM(
                            context=context,
                            tool_call_id=f"phone-markup-{uuid.uuid4().hex[:8]}",
                            function_name=name,
                            arguments=arguments,
                        )
                    ]
                )
                return

        if case_tool:
            await _dispatch_case_turn(self, context, case_tool)
            return
        logger.warning(
            "PhoneLLM emitted unparseable tool-call markup; requesting a repeat"
        )
        repair = self._opening_prompt(context) or self._DID_NOT_CATCH_PROMPT
        await super()._push_llm_text(repair)

    @classmethod
    def _parse_streamed_tool_call(
        cls, text: str, context: LLMContext
    ) -> tuple[str, dict[str, Any]] | None:
        tools = cls._tools_by_name(context)
        function_match = cls._QWEN_FUNCTION_RE.search(text)
        if function_match is not None:
            name = function_match.group(1)
            properties = cls._tool_properties(tools, name)
            arguments: dict[str, Any] = {}
            for parameter_match in cls._QWEN_PARAMETER_RE.finditer(
                function_match.group(2)
            ):
                key = parameter_match.group(1)
                raw_value = parameter_match.group(2).strip("\n")
                arguments[key] = cls._coerce_tool_argument(
                    raw_value, properties.get(key)
                )
            return name, arguments

        inline_match = cls._INLINE_CALL_RE.search(text)
        if inline_match is not None:
            name = inline_match.group(1)
            properties = cls._tool_properties(tools, name)
            inline_arguments = cls._parse_inline_arguments(
                inline_match.group(2), properties
            )
            if inline_arguments is not None:
                return name, inline_arguments

        # Some OpenAI-compatible servers leak a JSON tool-call body as content,
        # for example <tool_call>{"name": ..., "arguments": {...}}</tool_call>
        # (Hermes/llama.cpp style). Parse it the same way so the guard is not
        # tied to one serving stack.
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match is not None:
            try:
                payload = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                function = payload.get("function")
                if isinstance(function, dict):
                    name = function.get("name")
                    json_arguments = function.get("arguments")
                else:
                    name = payload.get("name") or payload.get("tool")
                    json_arguments = payload.get("arguments") or payload.get(
                        "parameters"
                    )
                if isinstance(name, str) and isinstance(json_arguments, str):
                    try:
                        json_arguments = json.loads(json_arguments)
                    except json.JSONDecodeError:
                        json_arguments = None
                if isinstance(name, str) and isinstance(json_arguments, dict):
                    properties = cls._tool_properties(tools, name)
                    return name, {
                        str(key): cls._coerce_tool_argument(
                            value, properties.get(str(key))
                        )
                        for key, value in json_arguments.items()
                    }
        return None

    @staticmethod
    def _tool_properties(tools: dict[str, Any], name: str) -> dict[str, Any]:
        tool = tools.get(name)
        properties = getattr(tool, "properties", None)
        return properties if isinstance(properties, dict) else {}

    @classmethod
    def _parse_inline_arguments(
        cls, args_text: str, properties: dict[str, Any]
    ) -> dict[str, Any] | None:
        candidate = args_text.strip()
        if not candidate.startswith("{"):
            candidate = "{" + candidate + "}"
        quoted = re.sub(r"([{, ]\s*)([A-Za-z_][\w.\-]*)\s*:", r'\1"\2":', candidate)
        quoted = re.sub(r"\btrue\b", "True", quoted)
        quoted = re.sub(r"\bfalse\b", "False", quoted)
        quoted = re.sub(r"\bnull\b", "None", quoted)
        try:
            parsed = ast.literal_eval(quoted)
        except (ValueError, SyntaxError):
            return None
        if not isinstance(parsed, dict):
            return None
        return {
            str(key): cls._coerce_tool_argument(value, properties.get(str(key)))
            for key, value in parsed.items()
        }

    @classmethod
    def _coerce_tool_argument(cls, value: Any, schema: dict[str, Any] | None) -> Any:
        if schema is None:
            return cls._best_effort_literal(value) if isinstance(value, str) else value
        type_name = str(schema.get("type", "")).strip().lower()
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if type_name in {"boolean", "bool"}:
            return stripped.lower() in {"true", "1", "yes"}
        if type_name.startswith(("int", "uint")):
            try:
                return int(float(stripped))
            except ValueError:
                return stripped
        if type_name.startswith(("num", "float")):
            try:
                return float(stripped)
            except ValueError:
                return stripped
        if type_name in {"array", "object"} or type_name.startswith(("list", "dict")):
            return cls._best_effort_literal(stripped)
        return stripped

    @staticmethod
    def _best_effort_literal(value: str) -> Any:
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            pass
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value

    @classmethod
    def _dv_exclusion_value(cls, content: str) -> dict[str, str] | None:
        """Extract an excluded person's name and relationship from a short answer."""
        text = content.strip().rstrip(".!?")
        if not text:
            return None
        relationship = ""
        remainder = text
        relationship_match = cls._RELATIONSHIP_RE.search(text)
        if relationship_match is not None:
            relationship = " ".join(relationship_match.group("rel").split())
            remainder = (
                text[: relationship_match.start()]
                + " "
                + text[relationship_match.end() :]
            ).strip()
        name_words = [
            word
            for word in re.findall(r"\b[A-Z][a-z'\-]+\b", remainder)
            if word.casefold() not in cls._DV_EXCLUSION_STOPWORDS
        ]
        name = " ".join(name_words[:2])
        if not name and not relationship:
            stripped = remainder.strip(" ,")
            if (
                stripped
                and len(stripped.split()) <= 2
                and stripped.casefold() not in cls._DV_EXCLUSION_STOPWORDS
            ):
                return {"excluded_person_name": stripped}
            return None
        result: dict[str, str] = {}
        if name:
            result["excluded_person_name"] = name
        if relationship:
            result["excluded_person_relationship"] = relationship
        return result or None

    def _opening_prompt(self, context: LLMContext) -> str | None:
        for message in reversed(context.get_messages()):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str) or self._is_task_message(content) is False:
                continue
            if "[User Prompt]" not in content:
                continue
            prompt = content.split("[User Prompt]", 1)[1]
            if "[Additional Notes]" in prompt:
                prompt = prompt.split("[Additional Notes]", 1)[0]
            # Remove the optional translation instruction that precedes the
            # actual caller-facing question.
            while prompt.lstrip().startswith("("):
                opening = prompt.find(")")
                if opening < 0:
                    break
                prompt = prompt[opening + 1 :]
            prompt = prompt.strip()
            if not prompt:
                continue
            first_line = prompt.splitlines()[0].strip()
            if first_line.startswith("Ask what income or benefits"):
                return "What income or benefits do you receive?"
            if first_line.startswith(
                (
                    "Ask only",
                    "Ask one concise",
                    "Ask the caller",
                    "If ",
                    "Only ",
                    "Do not",
                    "Do NOT",
                )
            ):
                continue
            return first_line

        # A few context-aware nodes intentionally keep their caller-facing
        # question in the spoken-prompt catalog rather than duplicating it in
        # the long tool instructions.  Use that catalog as a deterministic
        # fallback so a new node never falls through to an improvised remote
        # opening question.
        relevant_tools = {
            name
            for name in getattr(self, "_phone_llm_active_tool_names", frozenset())
            if name
            in {
                "record_phone_number",
                "record_phone_type",
                "record_name",
                "record_adverse_parties",
                "confirm_household_composition",
                "confirm_assets_over_limit",
                "record_service_area",
                "record_case_type",
                "record_domestic_violence",
                "record_household_composition",
                "record_income",
                "record_assets_receives_benefits",
                "record_assets_cash_accounts",
                "record_assets_investments",
                "record_assets_other_property",
                "record_citizenship",
                "record_ssn_last_4",
                "record_date_of_birth",
                "record_names",
                "record_address",
                "send_general_referral_and_end",
                "send_case_type_referral_and_end",
                "send_over_limit_referral_and_end",
            }
        }
        prompt_keys = {
            "record_phone_type": "record_phone_type_question",
            "record_name": "record_name_question",
            "record_service_area": "record_service_area_question",
            "record_case_type": "record_case_type_question",
            "record_domestic_violence": "record_domestic_violence_question",
            "record_household_composition": "record_household_composition_question",
            "record_income": "record_income_question",
            "record_assets_receives_benefits": "record_assets_receives_benefits_question",
            "record_assets_cash_accounts": "record_assets_cash_accounts_question",
            "record_assets_investments": "record_assets_investments_question",
            "record_assets_other_property": "record_assets_other_property_question",
            "record_citizenship": "record_citizenship_question",
            "record_ssn_last_4": "record_ssn_last_4_question",
            "record_date_of_birth": "record_date_of_birth_question",
            "record_names": "record_names_question",
            "record_address": "record_address_question",
            "confirm_assets_over_limit": "confirm_assets_over_limit_question",
            "send_general_referral_and_end": "service_area_unresolved_question",
            "send_case_type_referral_and_end": "case_type_ineligible_question",
            "send_over_limit_referral_and_end": "confirm_income_over_limit_question",
        }
        language_state = self._state_snapshot(context) or {}
        language_value = language_state.get("language")
        language = (
            language_value.get("language", "English")
            if isinstance(language_value, dict)
            else "English"
        )
        prompt_loader = NodePrompts()
        if "record_adverse_parties" in relevant_tools:
            state = self._state_snapshot(context) or {}
            case_state = state.get("case_type")
            description = (
                case_state.get("case_description", "")
                if isinstance(case_state, dict)
                else ""
            )
            case_text = str(description).casefold()
            if language.strip().lower() == "spanish":
                if any(
                    word in case_text for word in ("vivienda", "desalojo", "alquiler")
                ):
                    return "¿Quién es su arrendador o administrador de la propiedad?"
                if any(
                    word in case_text for word in ("divorcio", "separación", "custodia")
                ):
                    return (
                        "¿Quién es la otra persona involucrada en este asunto familiar?"
                    )
                if any(word in case_text for word in ("trabajo", "empleo", "despido")):
                    return "¿Quién es el empleador o la empresa involucrada?"
                return "¿Quién está del otro lado de este asunto legal, como una persona, empresa, agencia u organización?"
            if any(
                word in case_text
                for word in ("housing", "eviction", "landlord", "rent")
            ):
                return "Who is your landlord or property manager?"
            if any(word in case_text for word in ("divorce", "separation", "custody")):
                return "Who is the other person involved in this family-law issue?"
            if any(
                word in case_text for word in ("employment", "job", "fired", "employer")
            ):
                return "Who is the employer or company involved?"
            return "Who is on the other side of this legal issue, such as a person, company, agency, or organization?"

        if "record_phone_number" in relevant_tools:
            phone_number = self._state_phone_number(context)
            if not phone_number:
                for message in context.get_messages():
                    if not isinstance(message, dict) or message.get("role") != "user":
                        continue
                    content = message.get("content")
                    if not isinstance(content, str):
                        continue
                    match = re.search(r"Phone number:\s*([^\n]+)", content)
                    if match and match.group(1).strip():
                        phone_number = match.group(1).strip()
                        break
            if phone_number:
                digits = re.sub(r"\D", "", phone_number)
                if len(digits) == 11 and digits.startswith("1"):
                    digits = digits[1:]
                if len(digits) == 10:
                    number_words = (
                        {
                            "0": "cero",
                            "1": "uno",
                            "2": "dos",
                            "3": "tres",
                            "4": "cuatro",
                            "5": "cinco",
                            "6": "seis",
                            "7": "siete",
                            "8": "ocho",
                            "9": "nueve",
                        }
                        if language.strip().lower() == "spanish"
                        else {
                            "0": "zero",
                            "1": "one",
                            "2": "two",
                            "3": "three",
                            "4": "four",
                            "5": "five",
                            "6": "six",
                            "7": "seven",
                            "8": "eight",
                            "9": "nine",
                        }
                    )
                    spoken_number = ", ".join(
                        " ".join(number_words[digit] for digit in group)
                        for group in (digits[:3], digits[3:6], digits[6:])
                    )
                    return prompt_loader.get_spoken_prompt(
                        "record_phone_number_confirmation",
                        language,
                        spoken_phone_number=spoken_number,
                    )
            return prompt_loader.get_spoken_prompt(
                "record_phone_number_request", language
            )

        if "confirm_household_composition" in relevant_tools:
            task_text = "\n".join(
                content
                for message in context.get_messages()
                if isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(content := message.get("content"), str)
                and self._is_task_message(content)
            )
            adults = re.search(
                r"Proposed total adults including the caller:\s*(\d+)", task_text
            )
            children = re.search(r"Proposed children under 18:\s*(\d+)", task_text)
            if adults and children:
                adult_count = int(adults.group(1))
                child_count = int(children.group(1))
                adult_phrase = (
                    "one adult" if adult_count == 1 else f"{adult_count} adults"
                )
                child_phrase = (
                    "no children"
                    if child_count == 0
                    else (
                        "one child" if child_count == 1 else f"{child_count} children"
                    )
                )
                return prompt_loader.get_spoken_prompt(
                    "confirm_household_composition_question",
                    language,
                    adult_count_phrase=adult_phrase,
                    child_count_phrase=child_phrase,
                )

        referral_prompt_key = None
        if "send_general_referral_and_end" in relevant_tools:
            task_text = "\n".join(
                content
                for message in context.get_messages()
                if isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(content := message.get("content"), str)
                and self._is_task_message(content)
            ).casefold()
            referral_prompt_key = (
                "service_area_unserved_question"
                if "outside law-line" in task_text
                else "service_area_unresolved_question"
            )
        if referral_prompt_key:
            try:
                return prompt_loader.get_spoken_prompt(referral_prompt_key, language)
            except (KeyError, TypeError):
                pass

        for tool_name, prompt_key in prompt_keys.items():
            if tool_name not in relevant_tools:
                continue
            try:
                return prompt_loader.get_spoken_prompt(prompt_key, language)
            except (KeyError, TypeError):
                continue
        return None

    @classmethod
    def _latest_tool_result(
        cls, context: LLMContext, function_name: str
    ) -> dict[str, Any] | None:
        """Return a completed tool result from the current caller turn."""
        messages = context.get_messages()
        last_caller_index = None
        for index, message in enumerate(messages):
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(content := message.get("content"), str)
                and not cls._is_task_message(content)
            ):
                last_caller_index = index
        if last_caller_index is None:
            return None

        for index in range(len(messages) - 1, last_caller_index, -1):
            message = messages[index]
            if not isinstance(message, dict) or message.get("role") != "tool":
                continue
            tool_call_id = message.get("tool_call_id")
            if not isinstance(tool_call_id, str):
                continue
            for previous in messages[last_caller_index + 1 : index]:
                if (
                    not isinstance(previous, dict)
                    or previous.get("role") != "assistant"
                ):
                    continue
                previous_tool_calls = previous.get("tool_calls")
                if not isinstance(previous_tool_calls, list):
                    continue
                for tool_call in previous_tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    function = tool_call.get("function")
                    if (
                        not isinstance(function, dict)
                        or function.get("name") != function_name
                        or tool_call.get("id") != tool_call_id
                    ):
                        continue
                    content = message.get("content")
                    if not isinstance(content, str):
                        return None
                    try:
                        result = json.loads(content)
                    except json.JSONDecodeError:
                        return None
                    return result if isinstance(result, dict) else None
        return None

    @classmethod
    def _service_area_tool_response(cls, context: LLMContext) -> str | None:
        result = cls._latest_tool_result(context, "record_service_area")
        if result is None:
            return None

        outcome = result.get("outcome")
        candidates = result.get("candidates")
        if outcome == "suggested" and isinstance(candidates, list) and candidates:
            candidate = str(candidates[0])
            return f"I found {candidate} as a possible match. Is that what you meant?"
        if outcome == "ambiguous" and isinstance(candidates, list) and candidates:
            names = [str(candidate) for candidate in candidates[:2]]
            if len(names) == 1:
                return f"I found {names[0]}. Is that what you meant?"
            return (
                f"I found more than one possible location: {names[0]} or {names[1]}. "
                "Which one did you mean?"
            )
        if outcome in {"unknown", "unresolved_service_area"}:
            return (
                "I couldn't identify that location. Please tell me the Virginia "
                "city or county where the legal issue happened."
            )
        return None

    async def _process_context(self, context: LLMContext):
        flow_context_ready_event = getattr(self, "_flow_context_ready_event", None)
        if (
            flow_context_ready_event is not None
            and not flow_context_ready_event.is_set()
        ):
            await flow_context_ready_event.wait()

        # RESET updates replace the node instructions, but the assistant/user
        # transcript can still be present in the context used by the immediate
        # run. For a newly entered node, retain only the current instructions
        # and state before the first prior assistant message. This gives the
        # model a real opening turn and prevents stale answers from triggering a
        # tool call for the new node.
        opening_pending = getattr(self, "_phone_llm_opening_pending", False)
        if opening_pending:
            self._phone_llm_opening_pending = False
            opening_prompt = self._opening_prompt(context)
            if opening_prompt is not None:
                await self._push_llm_text(opening_prompt)
                return
            opening_messages = []
            for message in context.get_messages():
                if isinstance(message, dict) and message.get("role") == "assistant":
                    break
                opening_messages.append(message)
            context = LLMContext(messages=opening_messages, tools=[])
            await self._process_context_with_markup_fallback(context)
            return

        service_area_response = self._service_area_tool_response(context)
        if service_area_response is not None:
            await self._push_llm_text(service_area_response)
            return

        interaction_request = self._global_interaction_request(context)
        if interaction_request is not None:
            action, text = interaction_request
            if action == "repeat":
                await self._push_llm_text(text)
            else:
                await self.run_function_calls(
                    [
                        FunctionCallFromLLM(
                            context=context,
                            tool_call_id=f"phone-global-{uuid.uuid4().hex[:8]}",
                            function_name="end_conversation",
                            arguments={},
                        )
                    ]
                )
            return

        if "record_income_source" in getattr(
            self, "_phone_llm_active_tool_names", frozenset()
        ):
            income_clarification = self._income_clarification_response(context)
            if income_clarification is not None:
                await self._push_llm_text(income_clarification)
                return

        deterministic_requests = self._deterministic_function_requests(context)
        logger.debug(
            "PhoneLLM deterministic gate: active_tools={} context_tools={} "
            "user_message_present={} requests={}",
            sorted(getattr(self, "_phone_llm_active_tool_names", frozenset())),
            sorted(self._tools_by_name(context)),
            self._last_message(context, "user") is not None,
            deterministic_requests,
        )
        if not deterministic_requests:
            if self._last_caller_message(context) is not None:
                self._record_extraction_outcome("model")
            if "record_phone_type" in getattr(
                self, "_phone_llm_active_tool_names", frozenset()
            ) and self._last_caller_message(context):
                await self._push_llm_text(
                    "Please choose one: mobile, home, work, or other."
                )
                return
            if "record_household_composition" in getattr(
                self, "_phone_llm_active_tool_names", frozenset()
            ):
                missing_count_prompt = self._household_missing_count_prompt(
                    self._last_caller_message(context) or ""
                )
                if missing_count_prompt is not None:
                    await self._push_llm_text(missing_count_prompt)
                    return
            await self._process_context_with_markup_fallback(context)
            return

        for function_name, _arguments in deterministic_requests:
            self._record_extraction_outcome("deterministic", function_name)
        await self.start_ttfb_metrics()
        await self.stop_ttfb_metrics()
        if (
            len(deterministic_requests) == 1
            and deterministic_requests[0][0] == "record_language"
            and deterministic_requests[0][1]["language"] is None
        ):
            await self._push_llm_text(self._LANGUAGE_PROMPT)
            return

        await self.stop_ttfat_metrics()
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    context=context,
                    tool_call_id=f"phone-deterministic-{uuid.uuid4().hex[:8]}",
                    function_name=function_name,
                    arguments=arguments,
                )
                for function_name, arguments in deterministic_requests
            ]
        )


_CLASSIFIER_CAPACITY = asyncio.Semaphore(4)


@asynccontextmanager
async def open_development_classifier(
    llm, *, stubbed: bool = False
) -> AsyncGenerator[GemmaCaseClassifier | None]:
    """Own a dedicated classifier client on the effective conversational target."""
    mode = get_ev("INTAKE_CASE_CLASSIFIER", "legacy").strip().lower()
    if mode == "legacy" or stubbed:
        yield None
        return
    if mode != "gemma4-dev":
        raise ValueError("INTAKE_CASE_CLASSIFIER must be legacy or gemma4-dev")
    target = getattr(llm, "_intake_chat_target", None)
    if (
        not isinstance(target, _IntakeChatTarget)
        or "gemma-4" not in target.model.lower()
    ):
        raise ValueError(
            "gemma4-dev requires an OpenAI-compatible Gemma 4 conversational target"
        )
    endpoint = urlsplit(target.base_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("gemma4-dev requires a valid conversational endpoint")
    if (
        endpoint.hostname.startswith("bedrock-mantle.")
        and endpoint.path.rstrip("/") != "/openai/v1"
    ):
        raise ValueError(
            "Gemma 4 on Bedrock Mantle requires the regional /openai/v1 route"
        )
    async with AsyncOpenAI(
        api_key=target.api_key, base_url=target.base_url, max_retries=0
    ) as client:
        yield GemmaCaseClassifier(
            OpenAIClassifierChat(
                client,
                target.model,
                capacity=_CLASSIFIER_CAPACITY,
                disable_thinking=target.disable_thinking,
            )
        )


def _build_conversational_llm(model: str | None = None) -> Any:
    provider = get_ev("CONVERSATIONAL_LLM_PROVIDER", "phonellm").strip().lower()
    if provider in {"phonellm", "omlx", "openai-compatible"}:
        service_type = (
            AllLLMService
            if get_ev("CONVERSATIONAL_LLM_MODE", "deterministic").strip().lower()
            in {"all_llm", "all-llm", "llm"}
            else PhoneLLMService
        )
        api_key = get_ev("OPENAI_COMPATIBLE_API_KEY") or get_ev(
            "OMLX_API_KEY", "sk-no-key-required"
        )
        base_url = get_ev("OPENAI_COMPATIBLE_BASE_URL") or get_ev(
            "OMLX_BASE_URL", "http://127.0.0.1:8000/v1"
        )
        settings = _build_openai_compatible_settings(model=model)
        llm = service_type(api_key=api_key, base_url=base_url, settings=settings)
        llm._intake_chat_target = _IntakeChatTarget(
            model=cast(str, settings.model),
            base_url=base_url,
            api_key=api_key,
            disable_thinking=bool(settings.extra.get("extra_body")),
        )
        return llm
    if provider == "azure":
        return AzureLLMService(
            api_key=require_ev("AZURE_API_KEY"),
            endpoint=require_ev("AZURE_LLM_ENDPOINT"),
            settings=AzureLLMService.Settings(
                model=model if model is not None else require_ev("AZURE_LLM_MODEL")
            ),
        )
    raise ValueError(
        "CONVERSATIONAL_LLM_PROVIDER must be one of: azure, omlx, openai-compatible, phonellm"
    )


def _openai_compatible_model(model: str | None = None) -> str:
    if model is not None:
        return model
    return (
        get_ev("OPENAI_COMPATIBLE_MODEL")
        or get_ev("OMLX_MODEL")
        or "phonellm-alpha-1-mlx-6Bit"
    )


def _build_openai_compatible_settings(
    model: str | None = None,
) -> OpenAILLMService.Settings:
    """Build settings for any OpenAI-compatible PhoneLLM server.

    ``OPENAI_COMPATIBLE_*`` variables are provider-neutral aliases; the
    ``OMLX_*`` names remain the defaults for the current local stack. The
    thinking-disable hint is sent as ``chat_template_kwargs`` because that is
    what mlx-lm/oMLX accepts; set ``OPENAI_COMPATIBLE_DISABLE_THINKING=false``
    for a server that rejects the extra body instead of returning it.
    """
    settings_kwargs: dict[str, Any] = {
        "model": _openai_compatible_model(model),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 1024,
    }
    if get_ev("OPENAI_COMPATIBLE_DISABLE_THINKING", "true").strip().lower() in {
        "true",
        "1",
    }:
        # OpenAI's SDK accepts provider-specific request fields through
        # extra_body; putting chat_template_kwargs at the top level makes
        # AsyncCompletions.create reject the request before it is sent.
        settings_kwargs["extra"] = {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        }
    return OpenAILLMService.Settings(**settings_kwargs)


async def run_bot(
    transport: BaseTransport,
    call_id: str,
    caller_phone_number: str,
    handle_sigint: bool,
    configure_transport: TransportSetup | None = None,
    user_idle_timeout_secs: float | None = None,
    strict_user_muting: bool = False,
    guided_intake: bool | None = None,
    cancel_on_disconnect: bool = False,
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
        stt = DeepgramFluxSTTService(
            api_key=deepgram_api_key,
            ttfs_p99_latency=float(get_ev("DEEPGRAM_STT_TTFS_P99_LATENCY", "0.35")),
            settings=DeepgramFluxSTTService.Settings(
                model=get_ev("DEEPGRAM_STT_MODEL", "flux-general-multi"),
                language_hints=[Language.EN, Language.ES],
                eager_eot_threshold=flux_eager_eot_threshold,
                eot_threshold=flux_eot_threshold,
                eot_timeout_ms=flux_eot_timeout_ms,
                min_confidence=flux_min_confidence,
            ),
        )

        english_tts_voice = get_deepgram_tts_voices(Language.EN)
        spanish_tts_voice = get_deepgram_tts_voices(Language.ES)

        llm = _build_conversational_llm()
        classifier = await exit_stack.enter_async_context(
            open_development_classifier(llm)
        )

        english_tts = DeepgramFluxTTSService(
            api_key=deepgram_api_key,
            settings=DeepgramFluxTTSService.Settings(voice=english_tts_voice),
        )
        spanish_tts = DeepgramTTSService(
            api_key=deepgram_api_key,
            settings=DeepgramTTSService.Settings(voice=spanish_tts_voice),
        )
        tts = ServiceSwitcher(services=[english_tts, spanish_tts])

        resolved_user_idle_timeout_secs = user_idle_timeout_secs
        if resolved_user_idle_timeout_secs is None:
            resolved_user_idle_timeout_secs = float(
                get_ev("USER_IDLE_TIMEOUT_SECS", "15.0")
            )

        external_turn_stop_timeout_secs = float(
            get_ev("EXTERNAL_TURN_STOP_TIMEOUT_SECS", "0.2")
        )
        context_aggregator = build_context_aggregator(
            user_idle_timeout_secs=resolved_user_idle_timeout_secs,
            external_turn_stop_timeout_secs=external_turn_stop_timeout_secs,
            strict_user_muting=strict_user_muting,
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

        pipeline = Pipeline(
            [
                transport.input(),
                stt,  # Speech-To-Text
                context_aggregator.user(),
                llm,  # LLM
                tts,  # Text-To-Speech
                transport.output(),
                context_aggregator.assistant(),
            ]
        )

        observers: list[Any] = []
        if ev_is_true("ENABLE_TAIL_OBSERVER"):
            from pipecat_tail.observer import TailObserver

            observers.append(TailObserver())
        if ev_is_true("ENABLE_WHISKER"):
            from pipecat_whisker import WhiskerObserver

            whisker = cast(Any, WhiskerObserver)(pipeline)
            observers.append(whisker)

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

        if classifier is not None:
            flow_manager._node_dependencies = NodeDependencies(
                IntakeValidator(classifier), sms_service
            )
            flow_manager.state["_case_classifier_development"] = True
        flow_manager.state["call_id"] = call_id
        flow_manager.state["phone"] = caller_phone_number
        flow_manager.state["_user_turn_started_count"] = 0
        llm_provider = get_ev("CONVERSATIONAL_LLM_PROVIDER", "phonellm").strip().lower()
        llm_model = llm._settings.model
        logger.info(
            "Conversational LLM configured: call_id={} provider={} model={} "
            "(scripted/deterministic turns do not invoke the model)",
            call_id,
            llm_provider,
            llm_model,
        )
        telemetry = TelemetryRecorder(
            call_id=call_id, provider=llm_provider, model=llm_model
        )
        flow_manager._telemetry = telemetry
        if isinstance(llm, (PhoneLLMService, AllLLMService)):
            llm._telemetry = telemetry
        if guided_intake is not None:
            flow_manager.state[GUIDED_INTAKE_STATE_KEY] = guided_intake
        flow_manager._transcript_handler = transcript_handler
        flow_manager._tts_services = {
            Language.EN: english_tts,
            Language.ES: spanish_tts,
        }
        if isinstance(llm, PhoneLLMService):
            flow_manager._llm_prompt_profile = "phone_llm"
            flow_manager._phone_llm_role_message = NodePrompts().get(
                "phone_llm_role_message"
            )["role_message"]
        pipeline_ready_event = asyncio.Event()
        flow_manager._pipeline_ready_event = pipeline_ready_event

        @worker.event_handler("on_pipeline_started")
        async def mark_pipeline_ready(_worker, _frame):
            pipeline_ready_event.set()

        tts_stopped_queue: asyncio.Queue[None] = asyncio.Queue()
        flow_manager._tts_stopped_queue = tts_stopped_queue
        flow_manager._tts_stopped_sequence = 0
        worker.add_reached_downstream_filter((TTSStoppedFrame,))

        @worker.event_handler("on_frame_reached_downstream")
        async def collect_tts_stopped(_worker, frame):
            if isinstance(frame, TTSStoppedFrame):
                flow_manager._tts_stopped_sequence += 1
                tts_stopped_queue.put_nowait(None)

        idle_retry_handler = IdleRetryHandler()
        empty_turn_retry_handler = IdleRetryHandler(prompt_prefix="empty_turn_retry")
        turn_started_at: float | None = None

        async def queue_idle_frames_with_transcript(
            frames: list[TTSSpeakFrame | EndFrame],
        ) -> None:
            for frame in frames:
                if isinstance(frame, TTSSpeakFrame) and transcript_handler is not None:
                    await transcript_handler.save_assistant_tts(frame.text)
            await worker.queue_frames(frames)

        @context_aggregator.user().event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal turn_started_at
            turn_started_at = datetime.now(UTC).timestamp()
            flow_manager.state["_user_turn_started_count"] = (
                flow_manager.state.get("_user_turn_started_count", 0) + 1
            )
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

        @transport.event_handler("on_session_timeout")
        async def handle_timeout(transport, participant):
            logger.info("Call timed out; ending.")
            language = flow_manager.state.get("language", {}).get("language", "English")
            if language == "Spanish":
                timeout_msg = "Gracias por llamar al servicio de ayuda legal Law-Line de Virginia. Parece que se ha desconectado. No dude en volver a llamarnos. ¡Adiós!"
            else:
                timeout_msg = "Thank you for calling Virginia's Law-Line Legal Help Service. It seems that you have disconnected. Please feel free to call us back. Goodbye!"
            await worker.queue_frames(
                [
                    TTSSpeakFrame(timeout_msg),
                    EndFrame(),
                ]
            )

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

        _llm_error_count = 0
        _last_llm_error_time = 0.0

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, error):
            nonlocal _llm_error_count, _last_llm_error_time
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
            if ev_is_true("ENABLE_TAIL_RUNNER"):
                from pipecat_tail.runner import TailRunner

                runner = TailRunner(handle_sigint=handle_sigint, force_gc=True)
                await cast(Any, runner).run()
            else:
                runner = WorkerRunner(handle_sigint=handle_sigint, force_gc=True)
                await runner.add_workers(worker)
                await runner.run()
        finally:
            initialization_task = getattr(flow_manager, "_initialization_task", None)
            if initialization_task is not None:
                if not initialization_task.done():
                    initialization_task.cancel()
                await asyncio.gather(initialization_task, return_exceptions=True)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
