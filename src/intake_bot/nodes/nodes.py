import asyncio
import re
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict, cast

from loguru import logger
from pipecat.flows import (
    ContextStrategy,
    ContextStrategyConfig,
    FlowManager,
    NodeConfig,
)
from pipecat.flows.types import FlowArgs, FlowsFunctionSchema
from pipecat.frames.frames import (
    ManuallySwitchServiceFrame,
    STTUpdateSettingsFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transcriptions.language import Language
from pydantic import ValidationError

from intake_bot.guided_income import (
    add_entry,
    advance_recipient,
    apply_correction,
    clear_interview,
    current_recipient_id,
    format_summary,
    has_any_reported_income,
    load_interview,
    mark_no_income,
    recipient_entries,
    remaining_member_ids,
    start_interview,
    summary_sentences,
    to_income_listing,
    unmark_no_income,
)
from intake_bot.models.classifier import ClassificationResponse
from intake_bot.models.intake_flow_result import (
    AddressResult,
    AdversePartiesResult,
    AssetCategoryResult,
    AssetsResult,
    CallerNamesResult,
    CaseTypeResult,
    CitizenshipResult,
    DateOfBirthResult,
    DomesticViolenceResult,
    HouseholdCompositionResult,
    HouseholdMembersResult,
    IncomeResult,
    IntakeFlowResult,
    LanguageResult,
    PhoneNumberResult,
    ServiceAreaResult,
    SSNLast4Result,
    Status,
)
from intake_bot.models.validator import (
    Address,
    AdverseParties,
    AdverseParty,
    Assets,
    CallerName,
    CallerNames,
    HouseholdIncome,
    HouseholdMember,
    HouseholdMembers,
    IncomeDetail,
    NameTypeValue,
    PhoneTypeCaller,
)
from intake_bot.nodes.utils import (
    clean_pydantic_error_message,
    convert_and_log_result,
    log_pydantic_validation_error,
    serialize_flow_result,
    status_helper,
)
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.people import PeopleRegistry, PersonRecord, household_income_key
from intake_bot.services.dialpad import (
    REFERRAL,
    SMS,
    ReferralContent,
)
from intake_bot.services.phonenumber import phone_number_is_valid
from intake_bot.telemetry import get_telemetry
from intake_bot.utils.ev import ev_is_true, get_deepgram_tts_voices, get_ev
from intake_bot.utils.node_prompts import NodePrompts

prompts = NodePrompts()
validator = IntakeValidator()
sms_service = SMS()


class KnownHouseholdMember(TypedDict):
    name: str
    relationship: str


@dataclass(frozen=True)
class NodeDependencies:
    validator: IntakeValidator
    sms_service: SMS


def _node_dependencies(flow_manager: FlowManager) -> NodeDependencies:
    dependencies = getattr(flow_manager, "__dict__", {}).get("_node_dependencies")
    if dependencies is not None:
        return cast(NodeDependencies, dependencies)
    return NodeDependencies(validator=validator, sms_service=sms_service)


_ADVERSE_PARTIES_FOLLOW_UP_KEY = "_adverse_parties_follow_up_requested"
GUIDED_INTAKE_STATE_KEY = "_guided_intake"
_HOUSEHOLD_COMPOSITION_PENDING_KEY = "_pending_household_composition"
_HOUSEHOLD_MEMBERS_KNOWN_KEY = "household_members_known"
_SERVICE_AREA_PENDING_KEY = "_pending_service_area"
_SERVICE_AREA_RETRY_KEY = "_service_area_unresolved_count"

_ACKNOWLEDGMENT_CONFIRMATION = "confirmation"
_ACKNOWLEDGMENT_INFORMATION = "information"

_SPANISH_AFFIRMATIVE = {
    "si",
    "sí",
    "sip",
    "correcto",
    "cierto",
    "afirmativo",
    "confirmado",
    "de acuerdo",
    "vale",
    "ok",
    "okay",
}

_SPANISH_NEGATIVE = {
    "no",
    "nop",
    "nada",
    "incorrecto",
    "falso",
    "negativo",
}


def _is_affirmative(text: str) -> bool:
    t = text.strip().lower().rstrip(".,!?")
    return t in {
        "yes",
        "yeah",
        "yep",
        "correct",
        "right",
        "that's right",
        "that is right",
        "that's correct",
        "that is correct",
        "yes, that's right",
        "yes that's right",
        "yes, that is right",
        "yes that is right",
        "yes, that's correct",
        "yes that's correct",
        "yes sir",
        "yes ma'am",
        "yeah, correct",
        "yeah correct",
        "sure",
        "confirm",
        "confirmed",
        "affirmative",
        "true",
        "y",
        "sí, correcto",
        "si, correcto",
        "sí señor",
        "si señor",
        "sí, así es",
        "si, asi es",
        *_SPANISH_AFFIRMATIVE,
    }


def _is_negative(text: str) -> bool:
    t = text.strip().lower().rstrip(".,!?")
    return t in {
        "no",
        "nope",
        "nah",
        "negative",
        "incorrect",
        "false",
        "wrong",
        "n",
        "no, that's not right",
        "no that's not right",
        "no, that's wrong",
        "no that's wrong",
        "no, eso no es correcto",
        *_SPANISH_NEGATIVE,
    }


def _service_area_pending(flow_manager: FlowManager) -> dict | None:
    raw = flow_manager.state.get(_SERVICE_AREA_PENDING_KEY)
    if isinstance(raw, dict) and "candidates" in raw:
        return raw
    return None


def _store_service_area_pending(
    flow_manager: FlowManager,
    candidates: list[str],
) -> None:
    flow_manager.state[_SERVICE_AREA_PENDING_KEY] = {
        "candidates": candidates[:2],
    }


def _clear_service_area_pending(flow_manager: FlowManager) -> None:
    flow_manager.state.pop(_SERVICE_AREA_PENDING_KEY, None)


def _household_composition_pending(flow_manager: FlowManager) -> dict | None:
    pending = flow_manager.state.get(_HOUSEHOLD_COMPOSITION_PENDING_KEY)
    if not isinstance(pending, dict):
        return None
    if not {"number_of_adults", "number_of_children"} <= pending.keys():
        return None
    return pending


def _normalize_known_household_members(
    known_members: list[KnownHouseholdMember] | list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if known_members is None:
        return [], None
    if not isinstance(known_members, list):
        return None, "known_members must be a list of household member objects."

    normalized: list[dict[str, Any]] = []
    for member in known_members:
        if not isinstance(member, dict):
            return None, "Each known household member must be an object."
        if member.get("name_status") is not None:
            try:
                unnamed = HouseholdMember.model_validate(member)
            except ValidationError:
                return (
                    None,
                    "An unnamed member needs an explicit unknown/declined name status, stable member_id and relationship, not a placeholder name.",
                )
            normalized.append(unnamed.model_dump(exclude_none=True, mode="json"))
            continue
        name = member.get("name")
        if not isinstance(name, str) or not name.strip():
            return None, "Each known household member must include a name."
        if _is_placeholder_household_member_name(name.strip()):
            return (
                None,
                "Known household members must use actual names, not placeholders.",
            )
        normalized_member: dict[str, Any] = {"name": name.strip()}
        relationship = member.get("relationship")
        if isinstance(relationship, str) and relationship.strip():
            normalized_member["relationship"] = relationship.strip()
        if member.get("is_caller") is True:
            normalized_member["is_caller"] = True
        normalized.append(normalized_member)
    return normalized, None


def _is_placeholder_household_member_name(name: str) -> bool:
    normalized = " ".join(name.lower().split())
    tokens = normalized.split()
    placeholder_numbers = {
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    }
    numbered_placeholder = (
        len(tokens) == 2
        and tokens[0] in {"child", "adult"}
        and (tokens[1].isdigit() or tokens[1] in placeholder_numbers)
    )
    return (
        normalized.startswith(
            ("unknown child", "unknown adult", "unknown household", "unnamed child")
        )
        or numbered_placeholder
    )


def _known_household_members_with_caller(
    flow_manager: FlowManager, known_members: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    caller_name = _caller_full_name(flow_manager) or "Caller"
    members = [
        {
            "name": caller_name,
            "relationship": "self",
            "is_caller": True,
        }
    ]
    caller_key = _normalize_person_name(caller_name)
    for member in known_members:
        if _normalize_person_name(member["name"]) == caller_key:
            continue
        members.append(dict(member, is_caller=False))
    return members


def _people_registry(flow_manager: FlowManager) -> PeopleRegistry:
    return PeopleRegistry.from_state(flow_manager.state)


def _store_people_registry(flow_manager: FlowManager, registry: PeopleRegistry) -> None:
    flow_manager.state[PeopleRegistry.STATE_KEY] = registry.to_state()
    unresolved = [
        {
            "member_id": record.id,
            "name_status": record.name_status,
            "relationship": record.relationship,
        }
        for record in registry.household_member_records()
        if record.name_status is not None
    ]
    if unresolved:
        flow_manager.state["household_identity_review"] = unresolved
    else:
        flow_manager.state.pop("household_identity_review", None)


def _register_household_roster(
    flow_manager: FlowManager, known_members: list[dict[str, Any]]
) -> PeopleRegistry:
    """Register the caller and any volunteered household names in the registry."""
    registry = _people_registry(flow_manager)
    for member in known_members:
        registry.register_household_member(
            name=member["name"],
            relationship=member.get("relationship"),
            is_caller=member.get("is_caller") is True,
            adverse_party_name=member.get("adverse_party_name"),
            member_id=member.get("member_id"),
            name_status=member.get("name_status"),
        )
    registry.register_household_member(
        name=_caller_full_name(flow_manager) or "Caller",
        relationship="self",
        is_caller=True,
    )
    return registry


def _clear_known_household_members(flow_manager: FlowManager) -> None:
    flow_manager.state.pop(_HOUSEHOLD_MEMBERS_KNOWN_KEY, None)


def _store_household_composition_pending(
    flow_manager: FlowManager,
    number_of_adults: int,
    number_of_children: int,
    known_members: list[dict[str, Any]] | None = None,
) -> None:
    pending: dict[str, Any] = {
        "number_of_adults": number_of_adults,
        "number_of_children": number_of_children,
    }
    if known_members:
        pending["known_members"] = known_members
    flow_manager.state[_HOUSEHOLD_COMPOSITION_PENDING_KEY] = pending


def _clear_household_composition_pending(flow_manager: FlowManager) -> None:
    flow_manager.state.pop(_HOUSEHOLD_COMPOSITION_PENDING_KEY, None)


def _reset_retry_count(flow_manager: FlowManager) -> None:
    flow_manager.state.pop(_SERVICE_AREA_RETRY_KEY, None)


def guided_intake_enabled(flow_manager: FlowManager) -> bool:
    """Return whether the guided interaction migration is active for this call.

    A per-call override in state wins over the deployment-level environment
    flag so tests and controlled calls can compare both paths.
    """
    override = flow_manager.state.get(GUIDED_INTAKE_STATE_KEY)
    if isinstance(override, bool):
        return override
    return ev_is_true("GUIDED_INTAKE_ENABLED")


def _strip_negative_prefix(text: str) -> str:
    stripped = text.strip()
    normalized = stripped.lower().rstrip(".,!?")
    for prefix in (
        "no,",
        "no ",
        "nope,",
        "nope ",
        "not ",
        "wrong,",
        "wrong ",
        "incorrect,",
        "incorrect ",
        "actually,",
        "actually ",
        "sorry,",
        "sorry ",
        "incorrecto,",
        "incorrecto ",
        "falso,",
        "falso ",
        "negativo,",
        "negativo ",
        "correction,",
        "correction ",
    ):
        if normalized.startswith(prefix):
            return stripped[len(prefix) :].strip()
    return stripped


######################################################################
# Nodes
######################################################################


def node_start() -> NodeConfig:
    initial_node = get_ev("TEST_INITIAL_NODE")
    if not initial_node:
        return node_record_language(include_initial_greeting=True)

    initial_builder = _intake_node_builders().get(initial_node)
    if initial_builder is None:
        raise ValueError(f"""Initial node '{initial_node}' does not exist.""")

    return initial_builder()


def node_partial_reset_with_state() -> NodeConfig:
    return cast(
        NodeConfig,
        {
            **prompts.get("primary_role_message"),
            "context_strategy": ContextStrategyConfig(
                strategy=ContextStrategy.RESET,
            ),
        },
    )


def _normalize_prompt_lead(text: str) -> str:
    if text.startswith("I "):
        return text

    for index, char in enumerate(text):
        if char.isalpha():
            return text[:index] + char.lower() + text[index + 1 :]
    return text


def _compose_spoken_prompt(
    flow_manager: FlowManager,
    question: str,
    acknowledgment_category: str | None = None,
) -> str:
    if not acknowledgment_category:
        return question

    acknowledgment = prompts.get_acknowledgment_phrase(
        acknowledgment_category,
        _caller_language(flow_manager),
    )
    if not acknowledgment:
        return question

    return f"{acknowledgment}, {_normalize_prompt_lead(question)}"


def _spoken_prompt_text(
    flow_manager: FlowManager,
    prompt_key: str,
    acknowledgment_category: str | None = None,
    **kwargs,
) -> str:
    question = prompts.get_spoken_prompt(
        prompt_key,
        _caller_language(flow_manager),
        **kwargs,
    )
    return _compose_spoken_prompt(flow_manager, question, acknowledgment_category)


def _spoken_prompt_text_builder(
    prompt_key: str,
    acknowledgment_category: str | None = None,
    prompt_kwargs: dict | None = None,
):
    resolved_prompt_kwargs = prompt_kwargs or {}

    def builder(flow_manager: FlowManager) -> str:
        return _spoken_prompt_text(
            flow_manager,
            prompt_key,
            acknowledgment_category,
            **resolved_prompt_kwargs,
        )

    return builder


def _transcript_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


async def _log_spoken_text(flow_manager: FlowManager, text: str) -> None:
    if not text or not text.strip():
        return

    transcript_handler = flow_manager.__dict__.get("_transcript_handler")
    if transcript_handler is None:
        transcript_handler = flow_manager.state.get("_transcript_handler")
    if transcript_handler is None:
        return

    if hasattr(transcript_handler, "save_assistant_tts"):
        await transcript_handler.save_assistant_tts(text)
        return

    if hasattr(transcript_handler, "save_transcript_message"):
        await transcript_handler.save_transcript_message(
            "assistant",
            text,
            _transcript_timestamp(),
        )


def _build_step_node(
    prompt_key: str,
    functions: list,
    *,
    prompt_kwargs: dict | None = None,
) -> NodeConfig:
    return cast(
        NodeConfig,
        node_partial_reset_with_state()
        | {
            **prompts.get(prompt_key, **(prompt_kwargs or {})),
            "functions": functions,
        },
    )


def _build_static_tts_node(
    text: str, post_actions: list[dict] | None = None
) -> NodeConfig:
    node: dict[str, Any] = {
        "task_messages": [],
        "pre_actions": [{"type": "tts_say", "text": text}],
        "functions": [],
        "respond_immediately": False,
    }
    if post_actions is not None:
        node["post_actions"] = post_actions
    return cast(NodeConfig, node)


def _phone_digits(value: str | None) -> str:
    if not value:
        return ""

    digits = "".join(char for char in value if char.isdigit())
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits if len(digits) == 10 else ""


def _spoken_phone_number(value: str | None, language: str) -> str | None:
    digits = _phone_digits(value)
    if not digits:
        return None

    number_words = {
        "english": {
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
        },
        "spanish": {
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
        },
    }

    language_key = "spanish" if language == "spanish" else "english"
    groups = (digits[:3], digits[3:6], digits[6:])
    spoken_groups = []
    for group in groups:
        spoken_groups.append(
            " ".join(number_words[language_key][digit] for digit in group)
        )
    return ", ".join(spoken_groups)


def _phone_number_prompt_text(flow_manager: FlowManager) -> str:
    language = _caller_language(flow_manager)
    spoken_phone_number = _spoken_phone_number(
        _caller_phone_number(flow_manager), language
    )

    if spoken_phone_number:
        question = prompts.get_spoken_prompt(
            "record_phone_number_confirmation",
            language,
            spoken_phone_number=spoken_phone_number,
        )
        return _compose_spoken_prompt(
            flow_manager,
            question,
            _ACKNOWLEDGMENT_CONFIRMATION,
        )

    return prompts.get_spoken_prompt("record_phone_number_request", language)


def _phone_type_prompt_text(flow_manager: FlowManager) -> str:
    question = prompts.get_spoken_prompt(
        "record_phone_type_question",
        _caller_language(flow_manager),
    )

    return _compose_spoken_prompt(
        flow_manager,
        question,
        _ACKNOWLEDGMENT_CONFIRMATION,
    )


def _name_prompt_text(flow_manager: FlowManager) -> str:
    question = prompts.get_spoken_prompt(
        "record_name_question",
        _caller_language(flow_manager),
    )

    return _compose_spoken_prompt(
        flow_manager,
        question,
        _ACKNOWLEDGMENT_INFORMATION,
    )


def _service_area_prompt_text(flow_manager: FlowManager) -> str:
    return _spoken_prompt_text(
        flow_manager,
        "record_service_area_question",
        _ACKNOWLEDGMENT_CONFIRMATION,
    )


def _case_type_prompt_text(flow_manager: FlowManager) -> str:
    return _spoken_prompt_text(
        flow_manager,
        "record_case_type_question",
        _ACKNOWLEDGMENT_INFORMATION,
    )


def _domestic_violence_prompt_text(flow_manager: FlowManager) -> str:
    return _spoken_prompt_text(
        flow_manager,
        "record_domestic_violence_question",
        _ACKNOWLEDGMENT_INFORMATION,
    )


def _household_composition_confirmation_prompt_text(
    flow_manager: FlowManager,
) -> str:
    pending = _household_composition_pending(flow_manager) or {}
    adults = pending.get("number_of_adults", 1)
    children = pending.get("number_of_children", 0)
    if _caller_language(flow_manager) == "spanish":
        adult_count_phrase = "un adulto" if adults == 1 else f"{adults} adultos"
        child_count_phrase = (
            "ningun nino"
            if children == 0
            else ("un nino" if children == 1 else f"{children} ninos")
        )
    else:
        adult_count_phrase = "one adult" if adults == 1 else f"{adults} adults"
        child_count_phrase = (
            "no children"
            if children == 0
            else ("one child" if children == 1 else f"{children} children")
        )
    return _spoken_prompt_text(
        flow_manager,
        "confirm_household_composition_question",
        adult_count_phrase=adult_count_phrase,
        child_count_phrase=child_count_phrase,
    )


def _reported_income_categories(flow_manager: FlowManager) -> set[str]:
    income_state = flow_manager.state.get("income", {})
    listing = income_state.get("listing") if isinstance(income_state, dict) else None
    categories: set[str] = set()

    if not isinstance(listing, dict):
        return categories

    for member_income in listing.values():
        if isinstance(member_income, dict):
            categories.update(category.strip().lower() for category in member_income)

    return categories


def _assets_receives_benefits_prompt_text(flow_manager: FlowManager) -> str:
    categories = _reported_income_categories(flow_manager)
    has_tanf = bool(
        {
            "tanf",
            "tanf (temporary assistance for needy families)",
        }
        & categories
    )
    has_ssi = bool(
        {
            "ssi",
            "ssi (supplemental security income)",
            "ssi/ssdi combo",
        }
        & categories
    )

    if has_tanf and has_ssi:
        prompt_key = "record_assets_receives_benefits_question_tanf_ssi"
    elif has_tanf:
        prompt_key = "record_assets_receives_benefits_question_tanf"
    elif has_ssi:
        prompt_key = "record_assets_receives_benefits_question_ssi"
    else:
        prompt_key = "record_assets_receives_benefits_question"

    return _spoken_prompt_text(
        flow_manager,
        prompt_key,
        _ACKNOWLEDGMENT_INFORMATION,
    )


async def _speak_dynamic_prompt(action: dict, flow_manager: FlowManager) -> None:
    text = action["text_builder"](flow_manager)
    await _log_spoken_text(flow_manager, text)
    await flow_manager.worker.queue_frame(TTSSpeakFrame(text=text))


async def _queue_tts_frame_and_wait(flow_manager: FlowManager, text: str) -> None:
    tts_stopped_sequence = getattr(flow_manager, "_tts_stopped_sequence", 0)
    await flow_manager.worker.queue_frame(TTSSpeakFrame(text=text))
    tts_stopped_queue = getattr(flow_manager, "_tts_stopped_queue", None)
    if isinstance(tts_stopped_queue, asyncio.Queue):
        while getattr(flow_manager, "_tts_stopped_sequence", 0) <= tts_stopped_sequence:
            await tts_stopped_queue.get()
    else:
        # Keep lightweight flow-manager tests and callers outside run_bot
        # compatible. The live pipeline uses TTSStoppedFrame events because a
        # full pipeline flush can wait indefinitely behind TTS serialization.
        await flow_manager.worker.flush_pipeline()


def _user_turn_started_count(flow_manager: FlowManager) -> int:
    count = flow_manager.state.get("_user_turn_started_count", 0)
    return count if isinstance(count, int) else 0


def _language_prompt_was_interrupted(
    flow_manager: FlowManager, initial_user_turn_count: int
) -> bool:
    return _user_turn_started_count(flow_manager) != initial_user_turn_count


async def _select_tts_language(flow_manager: FlowManager, language: Language) -> str:
    tts_services = getattr(flow_manager, "_tts_services", None)
    if not isinstance(tts_services, dict) or language not in tts_services:
        raise RuntimeError(f"No TTS service configured for {language}")

    service = tts_services[language]
    voice = get_deepgram_tts_voices(language)
    settings = (
        DeepgramTTSService.Settings(voice=voice)
        if language == Language.ES
        else DeepgramFluxTTSService.Settings(voice=voice)
    )
    await flow_manager.worker.queue_frame(
        TTSUpdateSettingsFrame(delta=settings, service=service)
    )
    await flow_manager.worker.queue_frame(ManuallySwitchServiceFrame(service=service))
    return voice


async def _speak_language_selection_prompt(
    action: dict, flow_manager: FlowManager
) -> None:
    initial_user_turn_count = _user_turn_started_count(flow_manager)
    welcome_prompt_key = action.get("welcome_prompt_key")
    if welcome_prompt_key:
        welcome_prompt = prompts.get_spoken_prompt(welcome_prompt_key)
        await _log_spoken_text(flow_manager, welcome_prompt)
        await _queue_tts_frame_and_wait(flow_manager, welcome_prompt)

    english_prompt = prompts.get_spoken_prompt(action["english_prompt_key"])
    spanish_prompt = prompts.get_spoken_prompt(action["spanish_prompt_key"])

    await _select_tts_language(flow_manager, Language.EN)
    await _log_spoken_text(flow_manager, english_prompt)
    await _queue_tts_frame_and_wait(flow_manager, english_prompt)
    if _language_prompt_was_interrupted(flow_manager, initial_user_turn_count):
        await _select_tts_language(flow_manager, Language.EN)
        return
    await _select_tts_language(flow_manager, Language.ES)
    await _log_spoken_text(flow_manager, spanish_prompt)
    await _queue_tts_frame_and_wait(flow_manager, spanish_prompt)
    if _language_prompt_was_interrupted(flow_manager, initial_user_turn_count):
        await _select_tts_language(flow_manager, Language.EN)
        return
    await _select_tts_language(flow_manager, Language.EN)


def node_record_language(include_initial_greeting: bool = False) -> NodeConfig:
    pre_action = {
        "type": "function",
        "handler": _speak_language_selection_prompt,
        "english_prompt_key": "record_language_prompt_english",
        "spanish_prompt_key": "record_language_prompt_spanish",
    }
    if include_initial_greeting:
        pre_action["welcome_prompt_key"] = "initial_greeting"

    return cast(
        NodeConfig,
        {
            **node_partial_reset_with_state(),
            **prompts.get("record_language"),
            "functions": [record_language],
            "pre_actions": [pre_action],
            "post_context_actions": [pre_action],
            "respond_immediately": False,
        },
    )


def node_record_phone_number(phone_number: str | None = None) -> NodeConfig:
    return _build_step_node(
        "record_phone_number",
        [record_phone_number],
        prompt_kwargs={"phone_number": phone_number or ""},
    )


def node_record_phone_type(phone_number: str | None = None) -> NodeConfig:
    return _build_step_node(
        "record_phone_type",
        [record_phone_type],
        prompt_kwargs={"phone_number": phone_number or ""},
    )


def node_record_name() -> NodeConfig:
    return _build_step_node("record_name", [record_name])


def node_record_service_area() -> NodeConfig:
    return _build_step_node("record_service_area", [record_service_area])


def node_record_case_type() -> NodeConfig:
    return _build_step_node("record_case_type", [record_case_type])


def node_record_adverse_parties() -> NodeConfig:
    return _build_step_node(
        "record_adverse_parties",
        [record_adverse_parties],
    )


def node_record_domestic_violence() -> NodeConfig:
    return _build_step_node("record_domestic_violence", [record_domestic_violence])


def node_record_dv_exclusion() -> NodeConfig:
    return _build_step_node("record_dv_exclusion", [record_dv_exclusion])


def node_record_household_composition() -> NodeConfig:
    return _build_step_node(
        "record_household_composition", [record_household_composition]
    )


def node_confirm_household_composition(
    number_of_adults: int, number_of_children: int
) -> NodeConfig:
    return _build_step_node(
        "confirm_household_composition",
        [confirm_household_composition, record_household_composition],
        prompt_kwargs={
            "number_of_adults": number_of_adults,
            "number_of_children": number_of_children,
        },
    )


def node_record_household_members() -> NodeConfig:
    return _build_step_node(
        "record_household_members",
        [record_household_members],
    )


def node_record_income() -> NodeConfig:
    return _build_step_node(
        "record_income",
        [record_income],
    )


def node_income_who_receives(
    question: str = "Which members of your household receive income or benefits?",
) -> NodeConfig:
    return _build_step_node(
        "record_income_who_receives",
        [record_income_who_receives],
        prompt_kwargs={"question": question},
    )


def node_income_source(
    question: str = (
        "What income or benefits does this household member receive, and how much and how often?"
    ),
) -> NodeConfig:
    return _build_step_node(
        "record_income_source",
        [record_income_source],
        prompt_kwargs={"question": question},
    )


def node_income_more(
    question: str = (
        "Does this household member receive any other income or benefits?"
    ),
) -> NodeConfig:
    return _build_step_node(
        "record_income_more",
        [record_income_more],
        prompt_kwargs={"question": question},
    )


def node_income_no_other(
    question: str = (
        "Just to confirm, none of these household members receive income or "
        "benefits: these household members. Is that correct?"
    ),
) -> NodeConfig:
    return _build_step_node(
        "record_income_no_other",
        [record_income_who_receives, confirm_income_no_other],
        prompt_kwargs={"question": question},
    )


def node_income_essential_expenses(
    question: str = (
        "With no income in the household, how are essential expenses like "
        "housing, utilities, and food paid?"
    ),
) -> NodeConfig:
    return _build_step_node(
        "record_income_essential_expenses",
        [record_income_essential_expenses],
        prompt_kwargs={"question": question},
    )


def node_confirm_income_summary(
    income_summary: str = "", question: str = ""
) -> NodeConfig:
    return _build_step_node(
        "confirm_income_summary",
        [confirm_income_summary],
        prompt_kwargs={
            "income_summary": income_summary,
            "question": question
            or f"Here is what I have: {income_summary}. Is that correct?",
        },
    )


def node_income_correction(
    question: str = "What would you like to change about the income information?",
) -> NodeConfig:
    return _build_step_node(
        "record_income_correction",
        [record_income_correction],
        prompt_kwargs={"question": question},
    )


def node_assets_presence(
    question: str = (
        "Do you have any countable assets, such as money in bank accounts, "
        "investments, or other property? Do not count the home you live in, "
        "your main vehicle, or retirement accounts."
    ),
) -> NodeConfig:
    return _build_step_node(
        "record_assets_presence",
        [record_assets_presence],
        prompt_kwargs={"question": question},
    )


def node_confirm_income_over_limit() -> NodeConfig:
    return _build_step_node(
        "confirm_income_over_limit",
        [continue_intake, send_over_limit_referral_and_end],
    )


def node_record_assets_receives_benefits() -> NodeConfig:
    return _build_step_node(
        "record_assets_receives_benefits", [record_assets_receives_benefits]
    )


def node_record_assets_cash_accounts() -> NodeConfig:
    return _build_step_node(
        "record_assets_cash_accounts", [record_assets_cash_accounts]
    )


def node_record_assets_investments() -> NodeConfig:
    return _build_step_node("record_assets_investments", [record_assets_investments])


def node_record_assets_other_property() -> NodeConfig:
    return _build_step_node(
        "record_assets_other_property", [record_assets_other_property]
    )


def node_record_assets_list(current_assets_summary: str) -> NodeConfig:
    return _build_step_node(
        "record_assets_list",
        [record_assets_list],
        prompt_kwargs={"current_assets_summary": current_assets_summary},
    )


def node_confirm_assets_over_limit() -> NodeConfig:
    return _build_step_node(
        "confirm_assets_over_limit",
        [continue_intake, send_over_limit_referral_and_end],
    )


def node_record_citizenship() -> NodeConfig:
    return _build_step_node("record_citizenship", [record_citizenship])


def node_record_ssn_last_4() -> NodeConfig:
    return _build_step_node("record_ssn_last_4", [record_ssn_last_4])


def node_record_date_of_birth() -> NodeConfig:
    return _build_step_node("record_date_of_birth", [record_date_of_birth])


def node_record_names() -> NodeConfig:
    async def record(args: FlowArgs, flow_manager: FlowManager):
        return await record_names(flow_manager, args["names"])

    return _build_step_node(
        "record_names",
        [
            FlowsFunctionSchema(
                name="record_names",
                description="Record only additional names, or an empty list if none.",
                required=["names"],
                properties={
                    "names": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "first": {"type": "string"},
                                "middle": {"type": "string"},
                                "last": {"type": "string"},
                                "suffix": {"type": "string"},
                                "type": {
                                    "type": "string",
                                    "enum": [value.value for value in NameTypeValue],
                                },
                            },
                            "required": ["first", "last", "type"],
                            "additionalProperties": False,
                        },
                    }
                },
                handler=record,
            )
        ],
    )


def node_record_address() -> NodeConfig:
    required = ["street", "city", "state", "zip", "county"]

    async def record(args: FlowArgs, flow_manager: FlowManager):
        return await record_address(
            flow_manager,
            **{field: args.get(field, "") for field in required},
            street_2=args.get("street_2"),
        )

    async def skip(args: FlowArgs, flow_manager: FlowManager):
        return await skip_mailing_address(flow_manager, args.get("reason"))

    return _build_step_node(
        "record_address",
        [
            FlowsFunctionSchema(
                name="record_address",
                description="Save the full mailing address after the caller confirms it.",
                properties={
                    **{field: {"type": "string"} for field in required},
                    "street_2": {
                        "type": "string",
                        "description": "Apartment, suite, or unit, if supplied.",
                    },
                },
                required=required,
                handler=record,
            ),
            FlowsFunctionSchema(
                name="skip_mailing_address",
                description="Only if the caller explicitly declines or says they have no mailing address.",
                properties={
                    "reason": {"type": "string", "enum": ["declined", "no_address"]}
                },
                required=["reason"],
                handler=skip,
            ),
        ],
    )


def node_case_type_ineligible() -> NodeConfig:
    return _build_step_node("case_type_ineligible", [send_case_type_referral_and_end])


def node_service_area_unserved() -> NodeConfig:
    return _build_step_node("service_area_unserved", [send_general_referral_and_end])


def node_service_area_unresolved() -> NodeConfig:
    return _build_step_node("service_area_unresolved", [send_general_referral_and_end])


def node_complete_intake(
    language: str = "English", *, requires_review: bool = False
) -> NodeConfig:
    return _build_static_tts_node(
        prompts.get_spoken_prompt(
            "complete_intake_review" if requires_review else "complete_intake_thanks",
            language,
        ),
        post_actions=[{"type": "end_conversation"}],
    )


def _intake_completion_node(flow_manager: FlowManager) -> NodeConfig:
    case_type = flow_manager.state.get("case_type")
    if flow_manager.state.get("_case_classifier_development") or (
        isinstance(case_type, dict) and case_type.get("requires_review")
    ):
        return _build_static_tts_node(
            prompts.get_spoken_prompt(
                "complete_intake_case_review", _caller_language(flow_manager)
            ),
            post_actions=[{"type": "end_conversation"}],
        )
    requires_review = bool(
        flow_manager.state.get("household_identity_review")
        or flow_manager.state.get("income", {}).get("requires_review")
    )
    return NodeConfig(
        node_complete_intake(
            _caller_language(flow_manager), requires_review=requires_review
        )
    )


def _caller_language(flow_manager: FlowManager) -> str:
    language = flow_manager.state.get("language", {}).get("language", "English")
    return language.strip().lower()


def _caller_phone_number(flow_manager: FlowManager) -> str | None:
    phone_state = flow_manager.state.get("phone")
    if isinstance(phone_state, dict):
        phone_number = phone_state.get("phone_number")
        return phone_number.strip() if isinstance(phone_number, str) else None
    if isinstance(phone_state, str):
        normalized = phone_state.strip()
        return normalized or None
    return None


def _normalize_phone_type_value(phone_type: str) -> PhoneTypeCaller | None:
    normalized = (
        unicodedata.normalize("NFKD", phone_type)
        .encode("ascii", "ignore")
        .decode("ascii")
        .strip()
        .lower()
    )

    aliases = {
        "mobile": PhoneTypeCaller.MOBILE,
        "cell": PhoneTypeCaller.MOBILE,
        "cell phone": PhoneTypeCaller.MOBILE,
        "cellphone": PhoneTypeCaller.MOBILE,
        "cellular": PhoneTypeCaller.MOBILE,
        "celular": PhoneTypeCaller.MOBILE,
        "movil": PhoneTypeCaller.MOBILE,
        "home": PhoneTypeCaller.HOME,
        "home phone": PhoneTypeCaller.HOME,
        "house": PhoneTypeCaller.HOME,
        "casa": PhoneTypeCaller.HOME,
        "work": PhoneTypeCaller.WORK,
        "work phone": PhoneTypeCaller.WORK,
        "business": PhoneTypeCaller.WORK,
        "business phone": PhoneTypeCaller.WORK,
        "office": PhoneTypeCaller.WORK,
        "trabajo": PhoneTypeCaller.WORK,
        "other": PhoneTypeCaller.OTHER,
        "otro": PhoneTypeCaller.OTHER,
        "fax": PhoneTypeCaller.FAX,
    }
    return aliases.get(normalized)


def _adverse_party_has_optional_details(party: AdverseParty) -> bool:
    if party.organization_name:
        return bool(party.phones)
    return bool(party.suffix or party.dob or party.phones)


def _normalize_referral_delivery_method(delivery_method: str) -> str | None:
    normalized = delivery_method.strip().lower()
    if normalized in {"phone", "by phone", "over the phone", "voice", "call"}:
        return "phone"
    if normalized in {"text", "sms", "text message", "message", "by text"}:
        return "text"
    return None


def _format_adverse_party_name(party: AdverseParty) -> str:
    if party.organization_name:
        return party.organization_name
    parts = [party.first or ""]
    if party.middle:
        parts.append(party.middle)
    parts.append(party.last or "")
    if party.suffix:
        parts.append(party.suffix)
    return " ".join(parts)


def _normalize_person_name(name: str) -> str:
    normalized = (
        unicodedata.normalize("NFKD", name)
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    return " ".join(normalized.split())


def _normalize_member_list_income(income: dict) -> dict | None:
    """Convert the member-list envelope occasionally produced by the LLM."""
    if set(income) != {"members"} or not isinstance(income.get("members"), list):
        return None

    normalized: dict[str, dict[str, dict[str, object]]] = {}
    for member in income["members"]:
        if not isinstance(member, dict):
            return None
        name = member.get("name")
        entries = member.get("income")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in normalized
            or not isinstance(entries, list)
        ):
            return None

        member_income: dict[str, dict[str, object]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            category = entry.get("category")
            if (
                not isinstance(category, str)
                or not category.strip()
                or category in member_income
                or "amount" not in entry
                or "period" not in entry
            ):
                return None
            member_income[category] = {
                "amount": entry["amount"],
                "period": entry["period"],
            }
        normalized[name] = member_income

    return normalized


def _caller_full_name(flow_manager: FlowManager) -> str | None:
    names_state = flow_manager.state.get("names", {})
    names = names_state.get("names", []) if isinstance(names_state, dict) else []
    if not names or not isinstance(names[0], dict):
        return None

    primary_name = names[0]
    parts = [
        primary_name.get("first"),
        primary_name.get("middle"),
        primary_name.get("last"),
        primary_name.get("suffix"),
    ]
    full_name = " ".join(
        part.strip() for part in parts if isinstance(part, str) and part.strip()
    )
    return full_name or None


def _known_adverse_party_names(flow_manager: FlowManager) -> set[str]:
    adverse_state = flow_manager.state.get("adverse_parties", {})
    parties = (
        adverse_state.get("adverse_parties", [])
        if isinstance(adverse_state, dict)
        else []
    )
    names = set()
    for party in parties:
        if not isinstance(party, dict):
            continue
        organization_name = party.get("organization_name")
        if isinstance(organization_name, str) and organization_name.strip():
            names.add(_normalize_person_name(organization_name))
            continue
        full_name = " ".join(
            str(party.get(field, "")).strip()
            for field in ("first", "middle", "last", "suffix")
            if party.get(field)
        )
        if full_name:
            names.add(_normalize_person_name(full_name))
    return names


def _adverse_party_follow_up_error(
    adverse_parties: AdverseParties,
) -> AdversePartiesResult:
    parties_missing_details = [
        party
        for party in adverse_parties.root
        if not _adverse_party_has_optional_details(party)
    ]
    organizations = [
        _format_adverse_party_name(party)
        for party in parties_missing_details
        if party.organization_name
    ]
    individuals = [
        _format_adverse_party_name(party)
        for party in parties_missing_details
        if not party.organization_name
    ]
    requests = []
    if organizations:
        requests.append(f"a business phone number for {', '.join(organizations)}")
    if individuals:
        requests.append(
            f"a phone number, date of birth, or suffix for {', '.join(individuals)}"
        )
    return AdversePartiesResult(
        status=Status.ERROR,
        error=(
            f"Before moving on, ask whether the caller knows {'; and '.join(requests)}. "
            "Do not ask an organization for a date of birth or suffix. If the caller does not "
            "know, call `record_adverse_parties` again with `optional_details_confirmed=true` "
            "and omit unknown fields."
        ),
        adverse_parties=adverse_parties,
    )


def _asset_validation_error_result(error: ValidationError) -> IntakeFlowResult:
    cleaned_error = clean_pydantic_error_message(error)
    log_pydantic_validation_error("assets", error)
    return IntakeFlowResult(
        status=Status.ERROR,
        error=f"""There was an error validating the `assets`: {cleaned_error}.""",
    )


def _validated_countable_assets(
    assets: list[dict] | None,
    category: IntakeValidator.AssetCategory,
) -> Assets:
    assets_validated = IntakeValidator.assets_validate(assets, category)
    countable_assets = IntakeValidator.assets_filter_countable_entries(
        [entry.root for entry in assets_validated.root]
    )
    return IntakeValidator.assets_validate(countable_assets, category)


def _node_referral_and_end(
    flow_manager: FlowManager, content: ReferralContent, delivery_method: str
) -> NodeConfig:
    language = _caller_language(flow_manager)
    spoken_text = (
        content.phone_delivery_text(language)
        if delivery_method == "phone"
        else content.text_delivery_text(language)
    )
    return _build_static_tts_node(
        spoken_text,
        post_actions=[{"type": "end_conversation"}],
    )


async def _send_referral_sms(
    flow_manager: FlowManager, content: ReferralContent
) -> dict:
    phone_number = _caller_phone_number(flow_manager)
    if not phone_number:
        logger.info(
            "Skipping referral SMS because no caller phone number is available."
        )
        return {"accepted": False, "reason": "no_phone_number"}

    valid_e164, normalized = phone_number_is_valid(phone_number)
    if not valid_e164:
        logger.info(
            "Skipping referral SMS because caller phone number is not valid E.164."
        )
        return {"accepted": False, "reason": "invalid_phone"}
    phone_number = normalized

    dependencies = _node_dependencies(flow_manager)
    if not dependencies.sms_service.is_configured:
        logger.warning("Skipping referral SMS because Dialpad SMS is not configured.")
        return {"accepted": False, "reason": "not_configured"}

    message_text = content.sms_text(_caller_language(flow_manager))
    try:
        response = await dependencies.sms_service.send(phone_number, message_text)
    except (asyncio.CancelledError, KeyboardInterrupt):
        raise
    except Exception:  # noqa: BLE001 - SMS delivery failure becomes result data
        logger.warning("Failed to send referral SMS")
        return {"accepted": False, "reason": "send_failed"}

    sms_log = flow_manager.state.setdefault("sms_messages", [])
    sms_log.append(
        {
            "status": response.get("status"),
            "accepted": True,
        }
    )
    logger.info("Referral SMS accepted by Dialpad API")
    return {"accepted": True}


async def system_phone_number(
    flow_manager: FlowManager,
) -> tuple[dict[str, Any] | None, NodeConfig | None]:
    caller_id_phone_number = flow_manager.state.get("phone")
    is_valid, validated_caller_id_phone_number = await _node_dependencies(
        flow_manager
    ).validator.check_phone_number(phone_number=str(caller_id_phone_number or ""))

    if is_valid:
        flow_manager.state["phone"] = {
            "phone_number": validated_caller_id_phone_number,
        }
    else:
        existing = flow_manager.state.get("phone")
        if isinstance(existing, dict) and existing.get("phone_number"):
            flow_manager.state["phone"] = existing

    status = status_helper(is_valid)
    result = {
        "status": status.value,
        "phone_number": validated_caller_id_phone_number,
    }
    next_node = NodeConfig(node_record_language())
    return result, next_node


@convert_and_log_result("language")
async def record_language(
    flow_manager: FlowManager, language: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    normalized_language = language.strip().lower()
    language_aliases = {
        "english": "English",
        "ingles": "English",
        "inglés": "English",
        "spanish": "Spanish",
        "espanol": "Spanish",
        "español": "Spanish",
    }
    canonical_language = language_aliases.get(normalized_language)
    if canonical_language is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="The caller must clearly choose English or Spanish.",
            ),
            None,
        )

    stt_language_hint = Language.ES if canonical_language == "Spanish" else Language.EN
    language_hints = [stt_language_hint]

    await flow_manager.worker.queue_frame(
        STTUpdateSettingsFrame(
            delta=DeepgramFluxSTTService.Settings(language_hints=language_hints)
        )
    )
    tts_voice = await _select_tts_language(flow_manager, stt_language_hint)
    flow_manager.state["tts_voice"] = tts_voice

    result = LanguageResult(status=Status.SUCCESS, language=canonical_language)
    next_node = NodeConfig(node_record_phone_number(_caller_phone_number(flow_manager)))
    return result, next_node


@convert_and_log_result("phone")
async def record_phone_number(
    flow_manager: FlowManager, phone_number: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    is_valid, validated_phone_number = await _node_dependencies(
        flow_manager
    ).validator.check_phone_number(phone_number=phone_number)

    status = status_helper(is_valid)

    result = PhoneNumberResult(
        status=status,
        is_valid=is_valid,
        phone_number=validated_phone_number,
    )

    if status == Status.SUCCESS:
        next_node = NodeConfig(node_record_phone_type(validated_phone_number))
    else:
        if not is_valid:
            result.error = "Not a valid US phone number"
        next_node = None
    return result, next_node


@convert_and_log_result("phone")
async def record_phone_type(
    flow_manager: FlowManager, phone_type: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    phone_number = _caller_phone_number(flow_manager) or ""
    if not phone_number:
        result = IntakeFlowResult(
            status=Status.ERROR,
            error="Phone number must be recorded before phone type.",
        )
        return result, None

    validated_phone_type = _normalize_phone_type_value(phone_type)
    if validated_phone_type is None:
        result = PhoneNumberResult(
            status=Status.ERROR,
            is_valid=True,
            phone_number=phone_number,
            error=(
                "Invalid phone type. Please choose from: mobile, home, work, or other"
            ),
        )
        return result, None

    result = PhoneNumberResult(
        status=Status.SUCCESS,
        is_valid=True,
        phone_number=phone_number,
        phone_type=validated_phone_type,
    )
    next_node = NodeConfig(node_record_name())
    return result, next_node


@convert_and_log_result("names")
async def record_name(
    flow_manager: FlowManager,
    first: str,
    middle: str,
    last: str,
    suffix: str = "",
    nickname: str = "",
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        name_validated = CallerName.model_validate(
            {
                "first": first,
                "middle": middle,
                "last": last,
                "suffix": suffix,
                "type": "Legal Name",
            }
        )
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("name", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"""There was an error validating the `name`: {cleaned_error}.""",
        )
        return result, None

    result_names = [name_validated]
    registry = _people_registry(flow_manager)
    caller = registry.register_caller(
        first=name_validated.first,
        middle=name_validated.middle,
        last=name_validated.last,
        suffix=name_validated.suffix,
    )
    cleaned_nickname = nickname.strip()
    if cleaned_nickname:
        normalized_nickname = _normalize_person_name(cleaned_nickname)
        redundant = {
            _normalize_person_name(name_validated.first),
            _normalize_person_name(name_validated.last),
            caller.normalized_name,
        }
        if normalized_nickname not in redundant:
            registry.register_alias(caller, cleaned_nickname)
            nickname_parts = cleaned_nickname.split()
            nickname_last = name_validated.last
            if len(nickname_parts) > 1 and _normalize_person_name(
                nickname_parts[-1]
            ) == _normalize_person_name(name_validated.last):
                nickname_first = " ".join(nickname_parts[:-1])
            else:
                nickname_first = cleaned_nickname
            try:
                result_names.append(
                    CallerName.model_validate(
                        {
                            "first": nickname_first,
                            "last": nickname_last,
                            "type": "Nickname",
                        }
                    )
                )
            except ValidationError:
                logger.debug("Ignoring invalid caller nickname for persistence")
    _store_people_registry(flow_manager, registry)
    result = CallerNamesResult(status=Status.SUCCESS, names=result_names)
    next_node = NodeConfig(node_record_service_area())
    return result, next_node


@convert_and_log_result("service_area")
async def record_service_area(
    flow_manager: FlowManager, location: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    pending = _service_area_pending(flow_manager)
    if pending:
        pending_candidates = pending.get("candidates", [])
        trimmed = location.strip().lower().rstrip(".,!?")

        if _is_affirmative(trimmed):
            if len(pending_candidates) == 1:
                candidate = pending_candidates[0]
                resolved = await _node_dependencies(
                    flow_manager
                ).validator.check_service_area(location=candidate)
                outcome = resolved.get("outcome", "unknown")
                if outcome in ("exact_match", "unserved"):
                    _clear_service_area_pending(flow_manager)
                    _reset_retry_count(flow_manager)
                    result, nn = _service_area_success(
                        resolved, outcome, candidate=candidate
                    )
                    return result, nn
            if len(pending_candidates) > 1:
                candidate_list = ", ".join(pending_candidates)
                return (
                    ServiceAreaResult(
                        status=Status.ERROR,
                        outcome="ambiguous",
                        candidates=pending_candidates,
                        error=(
                            f"I found multiple matching locations: {candidate_list}. "
                            "Please tell me which city or county by name."
                        ),
                    ),
                    None,
                )
            # Affirmation failed — charge retry
            count = _charge_retry_or_refer(flow_manager)
            if count is None:
                return _terminal_unresolved(flow_manager)
            return _retry_error(count), None

        if _is_negative(trimmed):
            _clear_service_area_pending(flow_manager)
            count = _charge_retry_or_refer(flow_manager)
            if count is None:
                return _terminal_unresolved(flow_manager)
            return _retry_error(count), None

        # A substantive answer replaces the pending suggestion. Resolve it before
        # changing state so a validation failure does not lose the old candidate.
        corrected = _strip_negative_prefix(location)
        resolved = await _node_dependencies(flow_manager).validator.check_service_area(
            location=corrected
        )

        _clear_service_area_pending(flow_manager)
        return _handle_service_area_resolution(flow_manager, resolved)

    _clear_service_area_pending(flow_manager)
    resolved = await _node_dependencies(flow_manager).validator.check_service_area(
        location=location
    )

    return _handle_service_area_resolution(flow_manager, resolved)


def _handle_service_area_resolution(
    flow_manager: FlowManager, resolved: dict
) -> tuple[ServiceAreaResult, NodeConfig | None]:
    """Apply one resolver outcome consistently for initial and corrected answers."""

    outcome = resolved.get("outcome", "unknown")
    candidates = resolved.get("candidates", [])

    if outcome == "exact_match":
        _reset_retry_count(flow_manager)
        result = ServiceAreaResult(
            status=Status.SUCCESS,
            is_eligible=resolved.get("is_eligible"),
            location=resolved.get("canonical_name"),
            fips_code=resolved.get("fips"),
            outcome=outcome,
            candidates=candidates,
            match_type=resolved.get("match_type"),
        )
        next_node = NodeConfig(node_record_case_type())
    elif outcome == "unserved":
        _reset_retry_count(flow_manager)
        result = ServiceAreaResult(
            status=Status.SUCCESS,
            is_eligible=False,
            location=resolved.get("canonical_name"),
            fips_code=resolved.get("fips"),
            outcome=outcome,
        )
        next_node = NodeConfig(node_service_area_unserved())
    elif outcome == "suggested":
        _reset_retry_count(flow_manager)
        _store_service_area_pending(flow_manager, candidates[:1])
        result = ServiceAreaResult(
            status=Status.ERROR,
            outcome=outcome,
            candidates=candidates,
            error=f"Did you mean {candidates[0]}? Please confirm."
            if candidates
            else "",
        )
        next_node = None
    elif outcome == "ambiguous":
        _reset_retry_count(flow_manager)
        candidate_list = ", ".join(candidates[:2]) if candidates else ""
        _store_service_area_pending(flow_manager, candidates[:2])
        result = ServiceAreaResult(
            status=Status.ERROR,
            outcome=outcome,
            candidates=candidates,
            error=f"I found multiple matching locations: {candidate_list}. Which one is correct?"
            if candidate_list
            else "I couldn't determine the location. Please specify the city or county name.",
        )
        next_node = None
    elif outcome in ("unresolved_service_area", "unknown"):
        count = _charge_retry_or_refer(flow_manager)
        if count is None:
            return _terminal_unresolved(flow_manager)
        result = ServiceAreaResult(
            status=Status.ERROR,
            outcome=outcome,
            candidates=candidates,
            error="I couldn't identify a Virginia city or county from that response. Ask the caller to repeat or spell the city or county.",
        )
        next_node = None
    else:
        result = ServiceAreaResult(
            status=Status.ERROR,
            outcome=outcome,
            error="I couldn't identify a Virginia city or county from that response. Ask the caller again for only the city or county where the legal incident occurred.",
        )
        next_node = None
    return result, next_node


def _charge_retry_or_refer(flow_manager: FlowManager) -> int | None:
    """Charge one retry.  Returns new count, or None if referral is needed."""
    count = flow_manager.state.get(_SERVICE_AREA_RETRY_KEY, 0) + 1
    if count >= 2:
        _clear_service_area_pending(flow_manager)
        _reset_retry_count(flow_manager)
        return None
    flow_manager.state[_SERVICE_AREA_RETRY_KEY] = count
    return count


def _terminal_unresolved(
    flow_manager: FlowManager,
) -> tuple[ServiceAreaResult, NodeConfig]:
    return (
        ServiceAreaResult(
            status=Status.SUCCESS,
            outcome="unresolved_service_area",
            error="We could not determine whether that location is in our service area.",
        ),
        NodeConfig(node_service_area_unresolved()),
    )


def _retry_error(count: int) -> ServiceAreaResult:
    return ServiceAreaResult(
        status=Status.ERROR,
        outcome="unresolved_service_area",
        error="Please tell me the Virginia city or county where the legal issue happened; we cannot determine coverage from the information provided.",
    )


def _service_area_success(
    resolved: dict,
    outcome: str,
    *,
    candidate: str | None = None,
) -> tuple[ServiceAreaResult, NodeConfig]:
    if outcome not in ("exact_match", "unserved"):
        raise ValueError(f"Cannot accept nonterminal service-area outcome: {outcome}")
    location = resolved.get("canonical_name") or candidate
    result = ServiceAreaResult(
        status=Status.SUCCESS,
        is_eligible=resolved.get("is_eligible"),
        location=location,
        fips_code=resolved.get("fips"),
        outcome=outcome,
        candidates=resolved.get("candidates", []),
        match_type=resolved.get("match_type"),
    )
    next_node = NodeConfig(
        node_service_area_unserved()
        if outcome == "unserved" or not resolved.get("is_eligible", True)
        else node_record_case_type()
    )
    return result, next_node


@convert_and_log_result("case_type")
async def record_case_type(
    flow_manager: FlowManager, case_description: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    language_state = flow_manager.state.get("language", {})
    language = (
        language_state.get("language", "English")
        if isinstance(language_state, dict)
        else "English"
    )
    case_response = await _node_dependencies(flow_manager).validator.check_case_type(
        case_description=case_description, language=language
    )

    if not isinstance(case_response, ClassificationResponse):
        raise TypeError(
            "The Gemma case-type tool must use the bounded case-type interview"
        )
    if case_response.follow_up_questions:
        follow_up_questions = [
            f"""Question: {item.question}"""
            + (f"""Options: {item.options}""" if item.options else "")
            for item in case_response.follow_up_questions
        ]
        error_text = f"""Use these questions to gather additional information and
        then resubmit the case description with the additional questions and answers. {follow_up_questions}"""
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=error_text,
        )
        return result, None
    if case_response.is_eligible is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    "The case-type classifier could not determine case-type eligibility. "
                    "Please provide more details about the legal problem."
                ),
            ),
            None,
        )

    is_eligible = case_response.is_eligible
    legal_problem_code = case_response.legal_problem_code or ""

    result = CaseTypeResult(
        status=Status.SUCCESS,
        is_eligible=is_eligible,
        legal_problem_code=legal_problem_code,
        case_description=case_description,
    )
    if is_eligible is False:
        result.error = "Ineligible case type."
        next_node = NodeConfig(node_case_type_ineligible())
    else:
        next_node = NodeConfig(node_record_adverse_parties())
    return result, next_node


@convert_and_log_result("adverse_parties")
async def record_adverse_parties(
    flow_manager: FlowManager,
    adverse_parties: list[dict],
    optional_details_confirmed: bool = False,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    organization_suffixes = {
        "llc",
        "l.l.c.",
        "inc",
        "inc.",
        "corp",
        "corp.",
        "company",
        "associates",
        "services",
        "properties",
    }
    organizations: list[dict] = []
    individuals: list[dict] = []
    organization_names: set[str] = set()
    for party in adverse_parties:
        if not isinstance(party, dict):
            individuals.append(party)
            continue
        organization_name = party.get("organization_name")
        if isinstance(organization_name, str) and organization_name.strip():
            normalized_organization = _normalize_person_name(organization_name)
            if normalized_organization not in organization_names:
                organizations.append(party)
                organization_names.add(normalized_organization)
            continue
        last = party.get("last")
        if (
            isinstance(last, str)
            and last.casefold().strip(" .") in organization_suffixes
        ):
            parts = [
                value
                for part in ("first", "middle", "last")
                if isinstance(value := party.get(part), str) and value.strip()
            ]
            inferred_name = " ".join(parts)
            normalized_inferred = _normalize_person_name(inferred_name)
            if normalized_inferred not in organization_names:
                organizations.append({"organization_name": inferred_name})
                organization_names.add(normalized_inferred)
            continue
        normalized_name = _normalize_person_name(
            " ".join(
                str(party.get(part))
                for part in ("first", "middle", "last")
                if isinstance(party.get(part), str) and party[part].strip()
            )
        )
        if normalized_name not in organization_names:
            individuals.append(party)
    adverse_parties = organizations + individuals

    try:
        adverse_parties_validated = AdverseParties.model_validate(adverse_parties)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("adverse_parties", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"""There was an error validating the `adverse_parties`: {cleaned_error}.""",
        )
        return result, None

    should_request_follow_up = bool(adverse_parties_validated.root) and any(
        not _adverse_party_has_optional_details(party)
        for party in adverse_parties_validated.root
    )
    follow_up_was_requested = flow_manager.state.get(
        _ADVERSE_PARTIES_FOLLOW_UP_KEY, False
    )
    if should_request_follow_up and (
        not follow_up_was_requested or not optional_details_confirmed
    ):
        flow_manager.state[_ADVERSE_PARTIES_FOLLOW_UP_KEY] = True
        return _adverse_party_follow_up_error(adverse_parties_validated), None

    flow_manager.state.pop(_ADVERSE_PARTIES_FOLLOW_UP_KEY, None)

    registry = _people_registry(flow_manager)
    for party in adverse_parties_validated.root:
        registry.register_adverse_party(
            party.model_dump(exclude_none=True, mode="json")
        )
    _store_people_registry(flow_manager, registry)

    result = AdversePartiesResult(
        status=Status.SUCCESS,
        adverse_parties=adverse_parties_validated,
    )
    next_node = NodeConfig(node_record_domestic_violence())
    return result, next_node


@convert_and_log_result("domestic_violence")
async def record_domestic_violence(
    flow_manager: FlowManager, is_experiencing: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    result = DomesticViolenceResult(
        status=Status.SUCCESS,
        is_experiencing=is_experiencing,
    )

    next_node = NodeConfig(
        node_record_dv_exclusion()
        if is_experiencing
        else node_record_household_composition()
    )
    return result, next_node


@serialize_flow_result
async def record_dv_exclusion(
    flow_manager: FlowManager,
    excluded_person_name: str = "",
    excluded_person_relationship: str = "",
) -> tuple[IntakeFlowResult | dict[str, Any] | None, NodeConfig | None]:
    """Record a person excluded from household and income questions.

    The exclusion is optional and only captures an identity the caller
    volunteers. It never counts toward household size and can only be undone
    by an explicit caller confirmation in a later household step.
    """
    name = excluded_person_name.strip()
    relationship = excluded_person_relationship.strip()
    if not name and not relationship:
        return None, NodeConfig(node_record_household_composition())

    registry = _people_registry(flow_manager)
    caller = registry.caller_record()
    if (
        name
        and caller is not None
        and (
            _normalize_person_name(name) == caller.normalized_name
            or _normalize_person_name(name) in caller.normalized_name.split()
        )
    ):
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="The caller cannot be excluded from their own household.",
            ).model_dump(exclude_none=True, mode="json"),
            None,
        )

    registry.register_dv_excluded(name or relationship, relationship or None)
    _store_people_registry(flow_manager, registry)
    return None, NodeConfig(node_record_household_composition())


def _dv_excluded_matches(
    flow_manager: FlowManager, names: list[str]
) -> list[PersonRecord]:
    registry = _people_registry(flow_manager)
    matches = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        record = registry.find_dv_excluded(name)
        if record is not None and record not in matches:
            matches.append(record)
    return matches


def _dv_exclusion_error(matches: list[PersonRecord]) -> IntakeFlowResult:
    names = ", ".join(record.display_name for record in matches)
    return IntakeFlowResult(
        status=Status.ERROR,
        error=(
            f"Earlier the caller said {names} harmed them and must not be counted "
            "in the household or asked about income. Ask the caller to confirm "
            "whether to include that person now. Only if the caller explicitly "
            "confirms, call the function again with `include_dv_excluded=true`."
        ),
    )


async def record_household_composition(
    flow_manager: FlowManager,
    number_of_other_adults: int,
    number_of_children: int,
    known_members: list[KnownHouseholdMember] | None = None,
    include_dv_excluded: bool = False,
) -> tuple[IntakeFlowResult | dict[str, Any] | None, NodeConfig | None]:
    """Propose household counts and preserve names supplied in the same answer."""
    if (
        not isinstance(number_of_other_adults, int)
        or isinstance(number_of_other_adults, bool)
        or number_of_other_adults < 0
    ):
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="Please provide the number of adults other than the caller as zero or more.",
            ).model_dump(exclude_none=True, mode="json"),
            None,
        )

    normalized_known_members, known_members_error = _normalize_known_household_members(
        known_members
    )
    if known_members_error:
        return (
            IntakeFlowResult(status=Status.ERROR, error=known_members_error).model_dump(
                exclude_none=True, mode="json"
            ),
            None,
        )
    caller_key = _normalize_person_name(_caller_full_name(flow_manager) or "")
    known_noncaller_members = [
        member
        for member in normalized_known_members or []
        if not member.get("is_caller")
        and _normalize_person_name(member["name"]) != caller_key
    ]
    dv_matches = _dv_excluded_matches(
        flow_manager, [member["name"] for member in known_noncaller_members]
    )
    if dv_matches and not include_dv_excluded:
        return (
            _dv_exclusion_error(dv_matches).model_dump(exclude_none=True, mode="json"),
            None,
        )
    if len(known_noncaller_members) > number_of_other_adults + number_of_children:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="The known household members exceed the confirmed household count.",
            ).model_dump(exclude_none=True, mode="json"),
            None,
        )

    number_of_adults = number_of_other_adults + 1
    is_valid, _ = await _node_dependencies(
        flow_manager
    ).validator.check_household_composition(
        adults=number_of_adults, children=number_of_children
    )

    if not is_valid:
        result = IntakeFlowResult(
            status=Status.ERROR,
            error="Please provide valid numbers for the number of adults in your household, including yourself (at least 1), and children (0 or more).",
        )
        return result.model_dump(exclude_none=True, mode="json"), None

    if dv_matches:
        registry = _people_registry(flow_manager)
        for record in dv_matches:
            current = registry.find_dv_excluded(record.display_name)
            if current is not None:
                registry.include_dv_excluded(current)
        _store_people_registry(flow_manager, registry)

    _store_household_composition_pending(
        flow_manager,
        number_of_adults=number_of_adults,
        number_of_children=number_of_children,
        known_members=normalized_known_members,
    )
    return None, NodeConfig(
        node_confirm_household_composition(number_of_adults, number_of_children)
    )


def _after_household_roster_node(flow_manager: FlowManager) -> NodeConfig:
    if guided_intake_enabled(flow_manager):
        return NodeConfig(node_income_who_receives(_income_who_receives_question()))
    return NodeConfig(node_record_income())


@convert_and_log_result("household_composition")
async def confirm_household_composition(
    flow_manager: FlowManager, confirmed: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    pending = _household_composition_pending(flow_manager)
    if pending is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="There are no pending household counts to confirm.",
            ),
            None,
        )

    if not confirmed:
        _clear_household_composition_pending(flow_manager)
        _clear_known_household_members(flow_manager)
        return None, NodeConfig(node_record_household_composition())

    _clear_household_composition_pending(flow_manager)
    result = HouseholdCompositionResult(
        status=Status.SUCCESS,
        number_of_adults=pending["number_of_adults"],
        number_of_children=pending["number_of_children"],
    )
    known_members = pending.get("known_members", [])
    registry = _register_household_roster(flow_manager, known_members)
    candidate_members = registry.to_household_members()
    expected_count = pending["number_of_adults"] + pending["number_of_children"]
    complete = len(candidate_members) == expected_count and all(
        isinstance(member.get("relationship"), str) and member["relationship"].strip()
        for member in candidate_members
    )
    if complete:
        validated_members = HouseholdMembers.model_validate(candidate_members)
        flow_manager.state["household_members"] = {
            "members": validated_members.model_dump(mode="json", exclude_none=True)
        }
        _clear_known_household_members(flow_manager)
        _store_people_registry(flow_manager, registry)
        return result, _after_household_roster_node(flow_manager)

    flow_manager.state[_HOUSEHOLD_MEMBERS_KNOWN_KEY] = {
        "members": candidate_members,
    }
    _store_people_registry(flow_manager, registry)
    return result, NodeConfig(node_record_household_members())


@convert_and_log_result("household_members")
async def record_household_members(
    flow_manager: FlowManager,
    members: list[dict],
    include_dv_excluded: bool = False,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    if any(
        isinstance(member, dict)
        and isinstance(member.get("name"), str)
        and _is_placeholder_household_member_name(member["name"])
        for member in members
    ):
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="Ask for the actual name of each household member; do not use placeholder names such as Unknown Child 1.",
            ),
            None,
        )
    try:
        validated_members = HouseholdMembers.model_validate(members)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("household_members", e)
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=f"There was an error validating the household members: {cleaned_error}.",
            ),
            None,
        )

    composition = flow_manager.state.get("household_composition", {})
    expected_count = composition.get("number_of_adults", 0) + composition.get(
        "number_of_children", 0
    )
    if len(validated_members.root) != expected_count:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"The confirmed household contains {expected_count} people, but "
                    f"{len(validated_members.root)} household members were provided. "
                    "Ask only for the missing or extra household member and confirm the full list."
                ),
            ),
            None,
        )

    caller_members = [member for member in validated_members.root if member.is_caller]
    if len(caller_members) != 1:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="Exactly one household member must be identified as the caller.",
            ),
            None,
        )

    caller_name = _caller_full_name(flow_manager)
    if caller_name and _normalize_person_name(
        caller_members[0].name
    ) != _normalize_person_name(caller_name):
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=f"Use the caller's already confirmed name, {caller_name}, for the self household member.",
            ),
            None,
        )

    known_adverse_names = _known_adverse_party_names(flow_manager)
    for member in validated_members.root:
        if (
            member.adverse_party_name
            and _normalize_person_name(member.adverse_party_name)
            not in known_adverse_names
        ):
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        f"{member.adverse_party_name} does not match a previously recorded adverse party. "
                        "Confirm the identity or omit adverse_party_name."
                    ),
                ),
                None,
            )

    registry = _people_registry(flow_manager)
    for member in validated_members.root:
        if member.member_id is not None:
            record = registry.record_by_id(member.member_id)
            if (
                record is None
                or record.name_status != member.name_status
                or record.is_caller != member.is_caller
                or (
                    member.name
                    and _normalize_person_name(record.display_name)
                    != _normalize_person_name(member.name)
                )
            ):
                return IntakeFlowResult(
                    status=Status.ERROR,
                    error="Use the stable identity and name status already recorded for each household member; do not invent or replace member IDs.",
                ), None
    dv_matches = _dv_excluded_matches(
        flow_manager, [member.name for member in validated_members.root]
    )
    if dv_matches and not include_dv_excluded:
        return _dv_exclusion_error(dv_matches), None

    _clear_known_household_members(flow_manager)
    registry = _people_registry(flow_manager)
    for record in dv_matches:
        current = registry.find_dv_excluded(record.display_name)
        if current is not None:
            registry.include_dv_excluded(current)
    for member in validated_members.root:
        registry.register_household_member(
            name=member.name,
            relationship=member.relationship,
            is_caller=member.is_caller,
            adverse_party_name=member.adverse_party_name,
            member_id=member.member_id,
            name_status=member.name_status,
        )
    _store_people_registry(flow_manager, registry)
    return (
        HouseholdMembersResult(status=Status.SUCCESS, members=validated_members),
        _after_household_roster_node(flow_manager),
    )


@convert_and_log_result("income")
async def record_income(
    flow_manager: FlowManager,
    income: dict[str, dict[str, object]],
    essential_expenses: str = "",
    unprovided_details: list[dict[str, str]] | None = None,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        normalized_member_list = _normalize_member_list_income(income)
        if normalized_member_list is not None:
            income = normalized_member_list
        elif "members" in income:
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        "Household membership is already confirmed; do not ask about it again. "
                        "The income argument must map each household member's name directly to "
                        "income-category keys, and each category to an amount and period."
                    ),
                ),
                None,
            )

        household_members_state = flow_manager.state.get("household_members", {})
        members = (
            household_members_state.get("members", [])
            if isinstance(household_members_state, dict)
            else []
        )
        if members:
            expected_names = {
                _normalize_person_name(household_income_key(member))
                for member in members
                if isinstance(member, dict) and isinstance(member.get("name"), str)
            }
            submitted_name_counts: dict[str, int] = {}
            for name in income:
                if isinstance(name, str):
                    normalized_name = _normalize_person_name(name)
                    submitted_name_counts[normalized_name] = (
                        submitted_name_counts.get(normalized_name, 0) + 1
                    )
            submitted_names = set(submitted_name_counts)
            duplicate_names = sorted(
                name for name, count in submitted_name_counts.items() if count > 1
            )
            if duplicate_names:
                return (
                    IntakeFlowResult(
                        status=Status.ERROR,
                        error=(
                            "Provide one income entry per household member; duplicate "
                            f"names were provided: {', '.join(duplicate_names)}."
                        ),
                    ),
                    None,
                )
            if submitted_names != expected_names:
                missing_names = sorted(expected_names - submitted_names)
                extra_names = sorted(submitted_names - expected_names)
                details = []
                if missing_names:
                    details.append(f"missing: {', '.join(missing_names)}")
                if extra_names:
                    details.append(f"not in the household: {', '.join(extra_names)}")
                return (
                    IntakeFlowResult(
                        status=Status.ERROR,
                        error=(
                            "Household membership is already confirmed; do not ask about it again. "
                            "Provide an income or No Household Income entry for every confirmed "
                            f"household member ({'; '.join(details)})."
                        ),
                    ),
                    None,
                )

        income_validated = HouseholdIncome.model_validate(income)
        household_composition = flow_manager.state.get("household_composition") or {}
        adults = household_composition.get("number_of_adults", 0)
        children = household_composition.get("number_of_children", 0)
        household_size = adults + children
        is_eligible, income_monthly, household_size = await _node_dependencies(
            flow_manager
        ).validator.check_income(income=income_validated, household_size=household_size)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("income", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"""There was an error validating the `income`: {cleaned_error}.""",
        )
        return result, None

    requires_review = any(
        "Income Not Provided" in member.root
        for member in income_validated.root.values()
    )
    result = IncomeResult(
        status=Status.SUCCESS,
        is_eligible=None if requires_review else is_eligible,
        requires_review=True if requires_review else None,
        unprovided_details=unprovided_details if requires_review else None,
        monthly_amount=income_monthly,
        listing=income_validated,
        household_size=household_size,
        essential_expenses=essential_expenses or None,
    )
    if is_eligible or requires_review:
        next_node = NodeConfig(
            node_assets_presence(_assets_presence_question())
            if guided_intake_enabled(flow_manager)
            else node_record_assets_receives_benefits()
        )
    else:
        result.error = "Over the household income limit"
        next_node = NodeConfig(node_confirm_income_over_limit())
    return result, next_node


######################################################################
# Guided income interview
######################################################################

_AMBIGUOUS_SOCIAL_SECURITY = frozenset(
    {"social security", "ss", "social security income", "social security benefit"}
)

_INCOME_CATEGORY_ALIASES: dict[str, str] = {
    "employment": "Employment",
    "job": "Employment",
    "jobs": "Employment",
    "work": "Employment",
    "wages": "Employment",
    "salary": "Employment",
    "self employment": "Employment",
    "child support": "Child Support",
    "spousal support": "Spousal Support",
    "alimony": "Spousal Support",
    "social security retirement": "Social Security Retirement",
    "social security disability": "Social Security Disability",
    "ssi": "SSI",
    "ssdi": "Social Security Disability",
    "ssi ssdi combo": "SSI/SSDI combo",
    "disability": "Long-Term/Short-Term Disability",
    "workers compensation": "Workers Compensation",
    "workmans compensation": "Workers Compensation",
    "unemployment": "Unemployment Compensation",
    "unemployment compensation": "Unemployment Compensation",
    "pension": "Pension/Retirement (Not Soc. Sec.)",
    "retirement": "Pension/Retirement (Not Soc. Sec.)",
    "tanf": "TANF",
    "food stamps": "Food Stamps",
    "snap": "Food Stamps",
    "veterans benefits": "Veterans Benefits",
    "va benefits": "Veterans Benefits",
    "trust": "Trust/Dividends/Annuity",
    "dividends": "Trust/Dividends/Annuity",
    "annuity": "Trust/Dividends/Annuity",
    "no household income": "No Household Income",
    "no income": "No Household Income",
    "none": "No Household Income",
    "income not provided": "Income Not Provided",
}


def _normalize_income_category(category: str) -> str:
    cleaned = " ".join(category.strip().split())
    return _INCOME_CATEGORY_ALIASES.get(cleaned.casefold(), cleaned)


def _household_identity(
    flow_manager: FlowManager,
) -> list[tuple[str, str, bool]]:
    """Return ``(person_id, display_name, is_caller)`` for the household.

    The canonical registry is preferred. Tests and legacy state that only have
    ``household_members`` fall back to using the recorded name as the identity.
    """
    registry = _people_registry(flow_manager)
    records = registry.household_member_records()
    if records:
        return [(record.id, record.income_key, record.is_caller) for record in records]
    return [
        (member["name"], member["name"], member.get("is_caller") is True)
        for member in (
            _normalize_known_household_members(_household_members_state(flow_manager))[
                0
            ]
            or []
        )
        if member.get("name")
    ]


def _household_members_state(flow_manager: FlowManager) -> list[dict[str, Any]]:
    state = flow_manager.state.get("household_members", {})
    members = state.get("members", []) if isinstance(state, dict) else []
    return [member for member in members if isinstance(member, dict)]


def _member_name_by_id(flow_manager: FlowManager) -> dict[str, str]:
    return {person_id: name for person_id, name, _ in _household_identity(flow_manager)}


def _caller_person_id(flow_manager: FlowManager) -> str | None:
    return next(
        (
            person_id
            for person_id, _, is_caller in _household_identity(flow_manager)
            if is_caller
        ),
        None,
    )


def _member_reference(flow_manager: FlowManager, person_id: str) -> str:
    for candidate_id, name, is_caller in _household_identity(flow_manager):
        if candidate_id != person_id:
            continue
        return "you" if is_caller else name
    return "this household member"


def _resolve_household_person_id(flow_manager: FlowManager, name: str) -> str | None:
    registry = _people_registry(flow_manager)
    record = registry.find_household_member(name)
    if record is not None:
        return record.id
    normalized_name = _normalize_person_name(name)
    matches = [
        person_id
        for person_id, candidate, _ in _household_identity(flow_manager)
        if _normalize_person_name(candidate) == normalized_name
    ]
    return matches[0] if len(matches) == 1 else None


def _member_is_caller(flow_manager: FlowManager, person_id: str) -> bool:
    return any(
        candidate_id == person_id and is_caller
        for candidate_id, _, is_caller in _household_identity(flow_manager)
    )


def _income_source_question(flow_manager: FlowManager, person_id: str) -> str:
    if _member_is_caller(flow_manager, person_id):
        return "What income or benefits do you receive, and how much and how often?"
    name = _member_name_by_id(flow_manager).get(person_id, "this household member")
    return f"What income or benefits does {name} receive, and how much and how often?"


def _income_more_question(flow_manager: FlowManager, person_id: str) -> str:
    if _member_is_caller(flow_manager, person_id):
        return "Do you receive any other income or benefits?"
    name = _member_name_by_id(flow_manager).get(person_id, "this household member")
    return f"Does {name} receive any other income or benefits?"


def _income_no_other_question(remaining_names: str) -> str:
    return (
        "Just to confirm, none of these household members receive income or "
        f"benefits: {remaining_names}. Is that correct?"
    )


def _income_essential_expenses_question() -> str:
    return (
        "With no income in the household, how are essential expenses like "
        "housing, utilities, and food paid?"
    )


def _income_correction_question() -> str:
    return "What would you like to change about the income information?"


def _income_summary_question(income_summary: str) -> str:
    return f"Here is what I have: {income_summary}. Is that correct?"


def _assets_presence_question() -> str:
    return (
        "Do you have any countable assets, such as money in bank accounts, "
        "investments, or other property? Do not count the home you live in, "
        "your main vehicle, or retirement accounts."
    )


def _income_who_receives_question() -> str:
    return "Which members of your household receive income or benefits?"


def _dv_excluded_income_error(
    flow_manager: FlowManager, name: str
) -> IntakeFlowResult | None:
    record = _people_registry(flow_manager).find_dv_excluded(name)
    if record is None:
        return None
    return IntakeFlowResult(
        status=Status.ERROR,
        error=(
            f"Earlier the caller said {record.display_name} harmed them, so that "
            "person is excluded from household and income questions. Do not ask "
            "about their income. They can only be included if the caller "
            "explicitly re-adds them in the household step."
        ),
    )


def _income_summary_text(flow_manager: FlowManager) -> str:
    interview = load_interview(flow_manager.state)
    if interview is None:
        return ""
    sentences = summary_sentences(
        interview,
        _member_name_by_id(flow_manager),
        _caller_person_id(flow_manager),
    )
    return format_summary(sentences)


def _after_income_recipient_node(
    flow_manager: FlowManager, interview: dict[str, Any]
) -> NodeConfig:
    current = current_recipient_id(interview)
    if current is not None:
        return NodeConfig(
            node_income_source(_income_source_question(flow_manager, current))
        )

    household_ids = [person_id for person_id, _, _ in _household_identity(flow_manager)]
    remaining = remaining_member_ids(interview, household_ids)
    if remaining:
        remaining_names = [_member_name_by_id(flow_manager)[pid] for pid in remaining]
        return NodeConfig(
            node_income_no_other(_income_no_other_question(", ".join(remaining_names)))
        )
    if not has_any_reported_income(interview):
        return NodeConfig(
            node_income_essential_expenses(_income_essential_expenses_question())
        )
    return NodeConfig(
        node_confirm_income_summary(
            _income_summary_text(flow_manager),
            _income_summary_question(_income_summary_text(flow_manager)),
        )
    )


@serialize_flow_result
async def record_income_who_receives(
    flow_manager: FlowManager,
    receivers: list[str] | None = None,
    no_one_receives: bool = False,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Record which household members receive income or benefits."""
    household = _household_identity(flow_manager)
    if not household:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="Household membership must be confirmed before collecting income.",
            ),
            None,
        )

    interview = load_interview(flow_manager.state)
    if no_one_receives or not receivers:
        if not no_one_receives:
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        "Ask which household members receive income or benefits. "
                        "If no one does, ask the caller to confirm that no one in the household receives income."
                    ),
                ),
                None,
            )
        interview = start_interview(flow_manager.state, [])
        for person_id, _, _ in household:
            mark_no_income(interview, person_id)
        return None, NodeConfig(
            node_income_essential_expenses(_income_essential_expenses_question())
        )

    resolved_ids: list[str] = []
    for name in receivers:
        person_id = _resolve_household_person_id(flow_manager, name)
        if person_id is None:
            dv_error = _dv_excluded_income_error(flow_manager, name)
            if dv_error is not None:
                return dv_error, None
            household_names = ", ".join(name for _, name, _ in household)
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        f"'{name}' is not a confirmed household member. "
                        f"Household members are: {household_names}. "
                        "Ask whether one of those people receives the income, or confirm their relationship first."
                    ),
                ),
                None,
            )
        if person_id not in resolved_ids:
            resolved_ids.append(person_id)

    if interview is None:
        interview = start_interview(flow_manager.state, resolved_ids)
    else:
        first_new_index = None
        for person_id in resolved_ids:
            unmark_no_income(interview, person_id)
            if person_id in interview["recipient_ids"]:
                continue
            if first_new_index is None:
                first_new_index = len(interview["recipient_ids"])
            interview["recipient_ids"].append(person_id)
        if current_recipient_id(interview) is None and first_new_index is not None:
            interview["current_recipient_index"] = first_new_index

    current = current_recipient_id(interview)
    if current is None:
        return None, _after_income_recipient_node(flow_manager, interview)
    return None, NodeConfig(
        node_income_source(_income_source_question(flow_manager, current))
    )


@serialize_flow_result
async def record_income_source(
    flow_manager: FlowManager,
    category: str = "",
    amount: int | None = None,
    period: str = "",
    recipient_name: str = "",
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Record one income source/amount/period packet for a household member."""
    # A caller may give several sources in one turn, which queues one call per
    # source. An earlier call can leave a transition to the follow-up node
    # pending; cancel it here so a validation error keeps the flow on this
    # step. A successful call returns its own next node below.
    if getattr(flow_manager, "_pending_transition", None) is not None:
        flow_manager._pending_transition = None
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )

    current = current_recipient_id(interview)
    if current is None:
        return None, _after_income_recipient_node(flow_manager, interview)

    person_id = current
    if recipient_name.strip():
        resolved = _resolve_household_person_id(flow_manager, recipient_name)
        if resolved is None:
            dv_error = _dv_excluded_income_error(flow_manager, recipient_name)
            if dv_error is not None:
                return dv_error, None
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        f"'{recipient_name}' is not a confirmed household member. "
                        "Ask who receives the income using a name from the household."
                    ),
                ),
                None,
            )
        person_id = resolved
        if person_id not in interview["recipient_ids"]:
            interview["recipient_ids"].append(person_id)
        unmark_no_income(interview, person_id)

    reference = _member_reference(flow_manager, person_id)
    normalized_category = _normalize_income_category(category)

    if normalized_category.casefold() in _AMBIGUOUS_SOCIAL_SECURITY:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    "Ask whether that Social Security is retirement, disability, or SSI. "
                    "Do not record it until the caller clarifies."
                ),
            ),
            None,
        )

    if not normalized_category and amount is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"Ask what income or benefit is received by {reference} and how much, "
                    "and how often it is received."
                ),
            ),
            None,
        )
    if not normalized_category:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=f"Ask what kind of income or benefit that is for {reference}.",
            ),
            None,
        )
    if amount is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"Ask for the amount of {normalized_category} income for {reference}."
                ),
            ),
            None,
        )
    if not period.strip():
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"Ask how often {normalized_category} income is received by {reference}."
                ),
            ),
            None,
        )

    try:
        detail = IncomeDetail.model_validate({"amount": amount, "period": period})
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("income_detail", e)
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"The amount or period was invalid ({cleaned_error}). "
                    f"Ask {reference} for the amount and how often it is received."
                ),
            ),
            None,
        )

    if normalized_category == "No Household Income" or (
        detail.amount == 0 and normalized_category != "Income Not Provided"
    ):
        mark_no_income(interview, person_id)
        advance_recipient(interview)
        return None, _after_income_recipient_node(flow_manager, interview)

    add_entry(
        interview,
        person_id,
        normalized_category,
        detail.amount,
        detail.period.value,
    )
    return None, NodeConfig(
        node_income_more(_income_more_question(flow_manager, person_id))
    )


@serialize_flow_result
async def record_income_more(
    flow_manager: FlowManager, has_more: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Ask whether the current recipient has another income source."""
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )
    current = current_recipient_id(interview)
    if has_more:
        if current is None:
            return None, _after_income_recipient_node(flow_manager, interview)
        return None, NodeConfig(
            node_income_source(_income_source_question(flow_manager, current))
        )
    advance_recipient(interview)
    return None, _after_income_recipient_node(flow_manager, interview)


@serialize_flow_result
async def confirm_income_no_other(
    flow_manager: FlowManager, confirmed: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Confirm that the remaining household members have no income."""
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )

    household_ids = [person_id for person_id, _, _ in _household_identity(flow_manager)]
    remaining = remaining_member_ids(interview, household_ids)
    if not remaining:
        return None, _after_income_recipient_node(flow_manager, interview)

    if not confirmed:
        remaining_names = ", ".join(
            _member_name_by_id(flow_manager)[person_id] for person_id in remaining
        )
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"Ask which of these household members receive income or benefits: "
                    f"{remaining_names}. Do not assume they have no income."
                ),
            ),
            None,
        )

    for person_id in remaining:
        mark_no_income(interview, person_id)
    return None, _after_income_recipient_node(flow_manager, interview)


@serialize_flow_result
async def record_income_essential_expenses(
    flow_manager: FlowManager, explanation: str = ""
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Record how a household with no income pays for essential expenses."""
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )
    if not explanation.strip():
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    "Ask how the household pays for essential expenses like housing, "
                    "utilities, and food when no one receives income."
                ),
            ),
            None,
        )
    interview["essential_expenses"] = explanation.strip()
    return None, NodeConfig(
        node_confirm_income_summary(
            _income_summary_text(flow_manager),
            _income_summary_question(_income_summary_text(flow_manager)),
        )
    )


@serialize_flow_result
async def confirm_income_summary(
    flow_manager: FlowManager, confirmed: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Commit the confirmed income draft through the compatibility adapter."""
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )

    if not confirmed:
        return None, NodeConfig(node_income_correction(_income_correction_question()))

    listing = to_income_listing(interview, _member_name_by_id(flow_manager))
    result, next_node = await record_income(
        flow_manager,
        listing,
        essential_expenses=interview.get("essential_expenses", ""),
    )
    if isinstance(result, dict) and result.get("status") == Status.SUCCESS.value:
        clear_interview(flow_manager.state)
    return result, next_node


@serialize_flow_result
async def record_income_correction(
    flow_manager: FlowManager,
    person_name: str = "",
    category: str = "",
    amount: int | None = None,
    period: str = "",
    remove: bool = False,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Apply one targeted correction to the income draft."""
    interview = load_interview(flow_manager.state)
    if interview is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="No income interview is in progress.",
            ),
            None,
        )

    person_id = _resolve_household_person_id(flow_manager, person_name)
    if person_id is None:
        dv_error = _dv_excluded_income_error(flow_manager, person_name)
        if dv_error is not None:
            return dv_error, None
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    f"'{person_name}' is not a confirmed household member. "
                    "Ask which household member's income should be corrected."
                ),
            ),
            None,
        )

    normalized_category = _normalize_income_category(category)
    if not normalized_category:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="Ask which income source should be corrected or removed.",
            ),
            None,
        )

    recorder = get_telemetry(flow_manager)
    if recorder is not None:
        recorder.record_correction("income")

    existing = next(
        (
            entry
            for entry in recipient_entries(interview, person_id)
            if entry["category"].casefold() == normalized_category.casefold()
        ),
        None,
    )
    if existing is None and not remove:
        if amount is None or not period.strip():
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        f"Ask for the amount and how often {person_name} receives "
                        f"{normalized_category}."
                    ),
                ),
                None,
            )
        try:
            detail = IncomeDetail.model_validate({"amount": amount, "period": period})
        except ValidationError:
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error=(
                        "The amount or period was invalid. "
                        "Ask for the amount and how often it is received."
                    ),
                ),
                None,
            )
        apply_correction(
            interview,
            person_id,
            normalized_category,
            detail.amount,
            detail.period.value,
        )
        return None, NodeConfig(
            node_confirm_income_summary(
                _income_summary_text(flow_manager),
                _income_summary_question(_income_summary_text(flow_manager)),
            )
        )

    apply_correction(
        interview,
        person_id,
        normalized_category,
        amount,
        period or None,
        remove=remove,
    )
    return None, NodeConfig(
        node_confirm_income_summary(
            _income_summary_text(flow_manager),
            _income_summary_question(_income_summary_text(flow_manager)),
        )
    )


@convert_and_log_result("assets")
async def record_assets_presence(
    flow_manager: FlowManager, has_countable_assets: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    """Early guided gate: skip the category questions when there are no assets."""
    IntakeValidator.assets_clear_partial_state(flow_manager.state)
    if has_countable_assets:
        return None, NodeConfig(node_record_assets_receives_benefits())

    result = AssetsResult(
        status=Status.SUCCESS,
        is_eligible=True,
        listing=[],
        total_value=0,
        receives_benefits=False,
    )
    return result, NodeConfig(node_record_citizenship())


@convert_and_log_result("assets")
async def record_assets_receives_benefits(
    flow_manager: FlowManager, receives_benefits: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    categories = _reported_income_categories(flow_manager)
    receives_benefits = receives_benefits or bool(
        {
            "ssi",
            "ssi (supplemental security income)",
            "ssi/ssdi combo",
            "tanf",
            "tanf (temporary assistance for needy families)",
        }
        & categories
    )
    if receives_benefits:
        IntakeValidator.assets_clear_partial_state(flow_manager.state)
        result = AssetsResult(
            status=Status.SUCCESS,
            is_eligible=True,
            listing=[],
            total_value=0,
            receives_benefits=True,
        )
        next_node = NodeConfig(node_record_citizenship())
    else:
        IntakeValidator.assets_clear_partial_state(flow_manager.state)
        result = None
        next_node = NodeConfig(node_record_assets_cash_accounts())
    return result, next_node


@convert_and_log_result("assets_cash_accounts")
async def record_assets_cash_accounts(
    flow_manager: FlowManager, assets: list[dict] | None = None
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        assets_validated = _validated_countable_assets(
            assets, IntakeValidator.AssetCategory.CASH
        )
    except ValidationError as e:
        return _asset_validation_error_result(e), None

    result = AssetCategoryResult(status=Status.SUCCESS, listing=assets_validated)
    next_node = NodeConfig(node_record_assets_investments())
    return result, next_node


@convert_and_log_result("assets_investments")
async def record_assets_investments(
    flow_manager: FlowManager, assets: list[dict] | None = None
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        assets_validated = _validated_countable_assets(
            assets, IntakeValidator.AssetCategory.INVESTMENTS
        )
    except ValidationError as e:
        return _asset_validation_error_result(e), None

    result = AssetCategoryResult(status=Status.SUCCESS, listing=assets_validated)
    next_node = NodeConfig(node_record_assets_other_property())
    return result, next_node


@convert_and_log_result("assets_other_property")
async def record_assets_other_property(
    flow_manager: FlowManager, assets: list[dict] | None = None
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        assets_validated = _validated_countable_assets(
            assets, IntakeValidator.AssetCategory.OTHER_PROPERTY
        )
    except ValidationError as e:
        return _asset_validation_error_result(e), None

    current_assets = [entry.root for entry in assets_validated.root]
    merged_assets = IntakeValidator.assets_combine_partial(
        flow_manager.state,
        overrides={"assets_other_property": current_assets},
    )
    result = AssetCategoryResult(status=Status.SUCCESS, listing=assets_validated)
    next_node = NodeConfig(
        node_record_assets_list(
            IntakeValidator.assets_prompt_text(
                merged_assets, language=_caller_language(flow_manager)
            )
        )
    )
    return result, next_node


@convert_and_log_result("assets")
async def record_assets_list(
    flow_manager: FlowManager, assets: list[dict] | None = None
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        assets_input = assets
        if assets_input is None:
            assets_input = IntakeValidator.assets_combine_partial(flow_manager.state)

        assets_input = IntakeValidator.assets_filter_countable_entries(assets_input)

        assets_validated = Assets.model_validate(assets_input)
        is_eligible, assets_value = await _node_dependencies(
            flow_manager
        ).validator.check_assets(assets=assets_validated)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("assets", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"Error validating assets: {cleaned_error}.",
        )
        return result, None
    except ValueError:
        logger.debug("Validation failed for assets: value_error")
        result = IntakeFlowResult(
            status=Status.ERROR,
            error="Error validating assets.",
        )
        return result, None

    result = AssetsResult(
        status=Status.SUCCESS,
        is_eligible=is_eligible,
        listing=assets_validated,
        total_value=assets_value,
        receives_benefits=False,
    )
    IntakeValidator.assets_clear_partial_state(flow_manager.state)
    if is_eligible:
        next_node = NodeConfig(node_record_citizenship())
    else:
        result.error = "Over the household assets' value limit."
        next_node = NodeConfig(node_confirm_assets_over_limit())
    return result, next_node


@convert_and_log_result("citizenship")
async def record_citizenship(
    flow_manager: FlowManager,
    is_a_us_citizen: bool,
    answer_was_explicit: bool = False,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    if not answer_was_explicit:
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=(
                "Citizenship can only be recorded after the caller explicitly says yes, "
                "no, or refuses to answer."
            ),
        )
        return result, None

    result = CitizenshipResult(status=Status.SUCCESS, is_citizen=is_a_us_citizen)
    next_node = NodeConfig(node_record_ssn_last_4())
    return result, next_node


@convert_and_log_result("ssn_last_4")
async def record_ssn_last_4(
    flow_manager: FlowManager,
    ssn_last_4: str = "",
    ssn_unavailable_reason: str = "",
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    if not ssn_last_4:
        normalized_reason = ssn_unavailable_reason.strip().lower()
        allowed_skip_reasons = {
            "refused",
            "does_not_know",
            "does not know",
            "unknown",
            "prefer_not_to_say",
            "prefer not to say",
        }
        if normalized_reason not in allowed_skip_reasons:
            result = IntakeFlowResult(
                status=Status.ERROR,
                error=(
                    "SSN last 4 can only be skipped if the caller explicitly refuses "
                    "to provide it or says they do not know it."
                ),
            )
            return result, None
        status = Status.SUCCESS
        formatted_ssn = ""
    else:
        is_valid, formatted_ssn = await _node_dependencies(
            flow_manager
        ).validator.check_ssn_last_4(ssn_last_4=ssn_last_4)
        status = status_helper(is_valid)

    result = SSNLast4Result(
        status=status,
        ssn_last_4=formatted_ssn,
    )

    if status == Status.SUCCESS:
        next_node = NodeConfig(node_record_date_of_birth())
    else:
        result.error = (
            "Invalid SSN. Please provide the last 4 digits in format: XXXX or XXX-X."
        )
        next_node = None
    return result, next_node


@convert_and_log_result("date_of_birth")
async def record_date_of_birth(
    flow_manager: FlowManager, date_of_birth: str = ""
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    if not date_of_birth:
        status = Status.SUCCESS
        formatted_dob = ""
    else:
        is_valid, formatted_dob = await _node_dependencies(
            flow_manager
        ).validator.check_date_of_birth(dob_string=date_of_birth)
        status = status_helper(is_valid)

    result = DateOfBirthResult(
        status=status,
        date_of_birth=formatted_dob,
    )

    if status == Status.SUCCESS:
        next_node = NodeConfig(node_record_names())
    else:
        result.error = "Invalid date of birth. Please provide a date in the format MM/DD/YYYY or similar."
        next_node = None
    return result, next_node


@convert_and_log_result("names")
async def record_names(
    flow_manager: FlowManager, names: list[dict]
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        existing_names = []
        if "names" in flow_manager.state and "names" in flow_manager.state["names"]:
            existing_names = flow_manager.state["names"]["names"]
        all_names = existing_names + names
        names_validated = CallerNames.model_validate(all_names)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("names", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"""There was an error validating the `names`: {cleaned_error}.""",
        )
        return result, None

    result = CallerNamesResult(status=Status.SUCCESS, names=names_validated)
    registry = _people_registry(flow_manager)
    caller = registry.caller_record()
    if caller is not None:
        for name in names_validated.root[1:]:
            alias = " ".join(
                part
                for part in (name.first, name.middle, name.last, name.suffix)
                if part
            )
            registry.register_alias(caller, alias)
        _store_people_registry(flow_manager, registry)
    next_node = NodeConfig(node_record_address())
    return result, next_node


@convert_and_log_result("address")
async def record_address(
    flow_manager: FlowManager,
    street: str = "",
    street_2: str | None = None,
    city: str = "",
    state: str = "",
    zip: str = "",
    county: str = "",
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        normalized_state = state
        if isinstance(state, str):
            normalized_state = {"virginia": "VA"}.get(
                state.strip().casefold(), state.strip()
            )
        normalized_county = county
        if isinstance(county, str):
            normalized_county = re.sub(
                r"^(?:and\s+)?(?:the\s+)?county\s+as\s+",
                "",
                county.strip(),
                flags=re.IGNORECASE,
            )
            if normalized_county.casefold().startswith("in "):
                normalized_county = normalized_county[3:].strip()
            if normalized_county.casefold().endswith(" county"):
                normalized_county = normalized_county[:-7].strip()
        address_validated = Address.model_validate(
            {
                "street": street,
                "street_2": street_2,
                "city": city,
                "state": normalized_state,
                "zip": zip,
                "county": normalized_county,
            }
        )
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("address", e)
        result = IntakeFlowResult(
            status=Status.ERROR,
            error=f"""There was an error validating the `address`: {cleaned_error}.""",
        )
        return result, None

    result = AddressResult(status=Status.SUCCESS, address=address_validated)
    next_node = _intake_completion_node(flow_manager)
    return result, next_node


@convert_and_log_result("address")
async def skip_mailing_address(
    flow_manager: FlowManager, reason: str | None
) -> tuple[IntakeFlowResult, NodeConfig | None]:
    if reason not in ("declined", "no_address"):
        return IntakeFlowResult(
            status=Status.ERROR,
            error="Skip the mailing address only if the caller declined or has no address.",
        ), None
    return AddressResult(status=Status.SUCCESS, address=None), _intake_completion_node(
        flow_manager
    )


######################################################################
# Utility Nodes
######################################################################


def _intake_node_builders() -> dict[str, Callable[[], NodeConfig]]:
    return {
        "record_name": node_record_name,
        "record_service_area": node_record_service_area,
        "record_case_type": node_record_case_type,
        "record_adverse_parties": node_record_adverse_parties,
        "record_domestic_violence": node_record_domestic_violence,
        "record_dv_exclusion": node_record_dv_exclusion,
        "record_household_composition": node_record_household_composition,
        "record_household_members": node_record_household_members,
        "record_income": node_record_income,
        "record_income_who_receives": node_income_who_receives,
        "record_income_source": node_income_source,
        "record_income_more": node_income_more,
        "record_income_no_other": node_income_no_other,
        "record_income_essential_expenses": node_income_essential_expenses,
        "confirm_income_summary": node_confirm_income_summary,
        "record_income_correction": node_income_correction,
        "record_assets_presence": node_assets_presence,
        "record_assets_receives_benefits": node_record_assets_receives_benefits,
        "record_assets_cash_accounts": node_record_assets_cash_accounts,
        "record_assets_investments": node_record_assets_investments,
        "record_assets_other_property": node_record_assets_other_property,
        "record_citizenship": node_record_citizenship,
        "record_ssn_last_4": node_record_ssn_last_4,
        "record_date_of_birth": node_record_date_of_birth,
        "record_names": node_record_names,
        "record_address": node_record_address,
    }


async def continue_intake(
    flow_manager: FlowManager, next_step: str
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    if guided_intake_enabled(flow_manager):
        next_step = _GUIDED_CONTINUE_REDIRECTS.get(next_step, next_step)
    try:
        next_function = getattr(sys.modules[__name__], next_step)
    except AttributeError:
        raise ValueError(f"""Function '{next_step}' does not exist.""")

    deterministic_builder = _intake_node_builders().get(next_step)
    if deterministic_builder is not None:
        return None, NodeConfig(deterministic_builder())

    next_node = NodeConfig(
        cast(
            Any,
            node_partial_reset_with_state()
            | {
                **prompts.get(next_step),
                "functions": [next_function],
            },
        )
    )
    return None, next_node


_GUIDED_CONTINUE_REDIRECTS = {
    "record_income": "record_income_who_receives",
    "record_assets_receives_benefits": "record_assets_presence",
}


async def send_general_referral_and_end(
    flow_manager: FlowManager,
    delivery_method: str,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    return await _send_referral_and_end(flow_manager, delivery_method)


async def _send_referral_and_end(
    flow_manager: FlowManager,
    delivery_method: str,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    normalized_method = _normalize_referral_delivery_method(delivery_method)
    if normalized_method is None:
        return (
            IntakeFlowResult(
                status=Status.ERROR,
                error="delivery_method must be either 'phone' or 'text'.",
            ),
            None,
        )
    sms_accepted = False
    recorder = get_telemetry(flow_manager)
    if recorder is not None:
        recorder.record_fallback("referral")
    if normalized_method == "text":
        sms_result = await _send_referral_sms(flow_manager, REFERRAL)
        sms_accepted = sms_result.get("accepted", False)
    if normalized_method == "text" and not sms_accepted:
        return None, _node_referral_and_end(flow_manager, REFERRAL, "phone")
    return None, _node_referral_and_end(flow_manager, REFERRAL, normalized_method)


async def send_case_type_referral_and_end(
    flow_manager: FlowManager,
    delivery_method: str,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    return await _send_referral_and_end(flow_manager, delivery_method)


async def send_over_limit_referral_and_end(
    flow_manager: FlowManager,
    delivery_method: str,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    return await _send_referral_and_end(flow_manager, delivery_method)


async def end_conversation(
    flow_manager: FlowManager,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    return None, node_end_conversation(_caller_language(flow_manager))


def node_end_conversation(language: str = "English") -> NodeConfig:
    return _build_static_tts_node(
        prompts.get_spoken_prompt("end_goodbye", language),
        post_actions=[{"type": "end_conversation"}],
    )


async def caller_ended_conversation(
    flow_manager: FlowManager,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    return None, node_caller_ended_conversation(_caller_language(flow_manager))


def node_caller_ended_conversation(language: str = "English") -> NodeConfig:
    return _build_static_tts_node(
        prompts.get_spoken_prompt("end_goodbye", language),
        post_actions=[{"type": "end_conversation"}],
    )
