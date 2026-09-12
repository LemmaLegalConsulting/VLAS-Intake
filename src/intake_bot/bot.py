import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Any, ClassVar, cast

import aiofiles
from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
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
from pipecat.runner.types import DailyDialinRequest, RunnerArguments
from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.llm_service import FunctionCallFromLLM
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
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from pydantic import ValidationError

from intake_bot.models.legalserver import LegalServerOverall
from intake_bot.nodes.nodes import (
    caller_ended_conversation,
    end_conversation,
    node_start,
)
from intake_bot.nodes.utils import save_state_to_json
from intake_bot.services.legalserver import save_intake_legalserver
from intake_bot.turn_strategies import DeduplicatingExternalUserTurnStopStrategy
from intake_bot.utils.call_logging import call_logging_context, transcript_log_path
from intake_bot.utils.daily_dialin import (
    looks_like_daily_dialin_body,
    normalize_daily_dialin_body,
)
from intake_bot.utils.ev import ev_is_true, get_deepgram_tts_voices, get_ev, require_ev
from intake_bot.utils.globals import DEBUG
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
    _pipeline_ready_event: asyncio.Event | None = None
    _flow_context_ready_event: asyncio.Event | None = None
    _llm_prompt_profile: str | None = None
    _phone_llm_role_message: str = ""
    _phone_llm_active_tool_names: frozenset[str] = frozenset()
    _tts_stopped_queue: asyncio.Queue[None] | None = None
    _tts_stopped_sequence: int = 0

    async def _set_node(self, node_id: str, node_config: NodeConfig) -> None:
        if self._flow_context_ready_event is not None:
            self._flow_context_ready_event.clear()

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

    async def _update_llm_context(
        self,
        role_message,
        role_messages,
        task_messages,
        functions,
        strategy=None,
    ):
        try:
            await super()._update_llm_context(
                role_message,
                role_messages,
                task_messages,
                functions,
                strategy,
            )
        finally:
            if self._flow_context_ready_event is not None:
                self._flow_context_ready_event.set()

    _node_dependencies: Any = None
    _tts_services: dict[Language, Any] | None = None
    _STATE_CONTEXT_EXCLUDED_TOP_LEVEL_KEYS = frozenset(
        {
            "_transcript_handler",
            "_adverse_parties_follow_up_requested",
            "call_id",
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
        trimmed_state = {}
        for key, value in self.state.items():
            if key in self._STATE_CONTEXT_EXCLUDED_TOP_LEVEL_KEYS:
                continue
            if isinstance(key, str) and key.startswith("_"):
                continue

            trimmed_value = self._trim_state_context_value(value)
            if trimmed_value in (None, "", [], {}):
                continue
            trimmed_state[key] = trimmed_value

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

        if (
            self._current_node is not None
            and update_config.strategy == ContextStrategy.RESET
        ):
            state_context_message = self._build_state_context_message()
            if state_context_message is not None:
                effective_task_messages.insert(0, state_context_message)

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
            effective_task_messages = [
                (
                    {**message, "role": "user"}
                    if isinstance(message, dict) and message.get("role") == "system"
                    else message
                )
                for message in effective_task_messages
            ]

        await super()._update_llm_context(
            role_message,
            role_messages,
            effective_task_messages,
            functions,
            strategy,
        )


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
    default_eot = "0.3" if call_id.startswith("ws-test") else "0.6"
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
                stop=[
                    DeduplicatingExternalUserTurnStopStrategy(
                        timeout=external_turn_stop_timeout_secs
                    )
                ],
            ),
        ),
    )


class PhoneLLMService(OpenAILLMService):
    """OpenAI-compatible PhoneLLM service with a deterministic language gate.

    PhoneLLM is fast, but its small-model tool selection is not reliable enough
    for the first finite-choice question. Handle that one choice locally and
    leave the rest of the intake flow on PhoneLLM.
    """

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
    }
    _YES_WORDS: ClassVar[frozenset[str]] = frozenset(
        {"yes", "yeah", "yep", "correct", "right", "sure", "si", "sí"}
    )
    _NO_WORDS: ClassVar[frozenset[str]] = frozenset({"no", "nope", "nah", "negative"})
    _flow_context_ready_event: asyncio.Event | None = None
    _phone_llm_active_tool_names: frozenset[str] = frozenset()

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
        return None

    @classmethod
    def _state_phone_number(cls, context: LLMContext) -> str | None:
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
            phone = state.get("phone") if isinstance(state, dict) else None
            if isinstance(phone, str) and phone.strip():
                return phone.strip()
            if isinstance(phone, dict):
                number = phone.get("phone_number")
                if isinstance(number, str) and number.strip():
                    return number.strip()
        return None

    def _deterministic_function_request(
        self, context: LLMContext
    ) -> tuple[str, dict[str, Any]] | None:
        tools = self._tools_by_name(context)
        for name in getattr(self, "_phone_llm_active_tool_names", frozenset()):
            tools.setdefault(name, None)

        user_content = self._last_message(context, "user")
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

    async def _process_context(self, context: LLMContext):
        flow_context_ready_event = getattr(self, "_flow_context_ready_event", None)
        if (
            flow_context_ready_event is not None
            and not flow_context_ready_event.is_set()
        ):
            await flow_context_ready_event.wait()

        deterministic_request = self._deterministic_function_request(context)
        logger.debug(
            "PhoneLLM deterministic gate: active_tools={} context_tools={} "
            "user_message_present={} request={}",
            sorted(getattr(self, "_phone_llm_active_tool_names", frozenset())),
            sorted(self._tools_by_name(context)),
            self._last_message(context, "user") is not None,
            deterministic_request,
        )
        if deterministic_request is None:
            await super()._process_context(context)
            return

        function_name, arguments = deterministic_request
        await self.start_ttfb_metrics()
        await self.stop_ttfb_metrics()
        if function_name == "record_language" and arguments["language"] is None:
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
            ]
        )


def _build_conversational_llm() -> Any:
    provider = get_ev("CONVERSATIONAL_LLM_PROVIDER", "phonellm").strip().lower()
    if provider in {"phonellm", "omlx", "openai-compatible"}:
        return PhoneLLMService(
            api_key=get_ev("OMLX_API_KEY", "sk-no-key-required"),
            base_url=get_ev("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"),
            settings=_build_omlx_settings(),
        )
    if provider == "azure":
        return AzureLLMService(
            api_key=require_ev("AZURE_API_KEY"),
            endpoint=require_ev("AZURE_LLM_ENDPOINT"),
            settings=AzureLLMService.Settings(model=require_ev("AZURE_LLM_MODEL")),
        )
    raise ValueError(
        "CONVERSATIONAL_LLM_PROVIDER must be one of: azure, omlx, openai-compatible, phonellm"
    )


def _build_omlx_settings() -> OpenAILLMService.Settings:
    return OpenAILLMService.Settings(
        model=get_ev("OMLX_MODEL", "phonellm-alpha-1-mlx-6Bit"),
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        # OpenAI's SDK accepts provider-specific request fields through
        # extra_body; putting chat_template_kwargs at the top level makes
        # AsyncCompletions.create reject the request before it is sent.
        extra={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    )


async def run_bot(
    transport: BaseTransport,
    call_id: str,
    caller_phone_number: str,
    handle_sigint: bool,
    configure_transport: TransportSetup | None = None,
    user_idle_timeout_secs: float | None = None,
    strict_user_muting: bool = False,
):
    """
    Main function to set up and run the VLAS intake bot.
    """
    with ExitStack() as exit_stack:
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

        flow_manager.state["call_id"] = call_id
        flow_manager.state["phone"] = caller_phone_number
        flow_manager.state["_user_turn_started_count"] = 0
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

        async def queue_idle_frames_with_transcript(
            frames: list[TTSSpeakFrame | EndFrame],
        ) -> None:
            for frame in frames:
                if isinstance(frame, TTSSpeakFrame) and transcript_handler is not None:
                    await transcript_handler.save_assistant_tts(frame.text)
            await worker.queue_frames(frames)

        @context_aggregator.user().event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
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

        if ev_is_true("ENABLE_TAIL_RUNNER"):
            from pipecat_tail.runner import TailRunner

            runner = TailRunner(handle_sigint=handle_sigint, force_gc=True)
            await cast(Any, runner).run()
        else:
            runner = WorkerRunner(handle_sigint=handle_sigint, force_gc=True)
            await runner.add_workers(worker)
            await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
