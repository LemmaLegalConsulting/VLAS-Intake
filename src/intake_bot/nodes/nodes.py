import asyncio
import re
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
    STTUpdateSettingsFrame,
    TTSSpeakFrame,
)
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.transcriptions.language import Language
from pydantic import ValidationError

from intake_bot.caller_stop import CALLER_ENDED_NODE, CALLER_ENDED_REASON
from intake_bot.models.intake_flow_result import (
    AddressResult,
    AdversePartiesResult,
    AssetCategoryResult,
    AssetsResult,
    CallerNamesResult,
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
from intake_bot.models.intake_names import fold_name, normalize_additional_names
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
    NameTypeValue,
    PhoneTypeCaller,
    normalize_address_components,
)
from intake_bot.nodes.readback import (
    additional_names_prompt,
    address_prompt,
    callback_prompt,
    dob_prompt,
    legal_name_prompt,
    ssn_prompt,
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
from intake_bot.services.flux_stt import FLUX_MULTILINGUAL_MODEL
from intake_bot.services.flux_tts import (
    OPENING_TTS_TIMEOUT_SECS,
    IntakeFluxTTSService,
    OpeningSpeakFrame,
    SelectFluxVoiceFrame,
)
from intake_bot.services.phonenumber import phone_number_is_valid
from intake_bot.telemetry import get_telemetry
from intake_bot.utils.ev import (
    ev_is_true,
    get_deepgram_spanish_tts_voice,
    get_deepgram_tts_voice,
    get_ev,
)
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
_HOUSEHOLD_COMPOSITION_PENDING_KEY = "_pending_household_composition"
_HOUSEHOLD_MEMBERS_KNOWN_KEY = "household_members_known"
_SERVICE_AREA_PENDING_KEY = "_pending_service_area"
_SERVICE_AREA_RETRY_KEY = "_service_area_unresolved_count"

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
        "yes, that is correct",
        "yes that is correct",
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


def pending_service_area_candidates(flow_manager: FlowManager) -> tuple[str, ...]:
    pending = _service_area_pending(flow_manager)
    return tuple(pending["candidates"]) if pending else ()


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
            "context_strategy": ContextStrategyConfig(
                strategy=ContextStrategy.RESET,
            ),
        },
    )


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
    step_name: str,
    functions: list,
) -> NodeConfig:
    return cast(
        NodeConfig,
        {
            **node_partial_reset_with_state(),
            "name": step_name,
            "task_messages": [],
            "functions": functions,
        },
    )


def _build_static_tts_node(
    text: str, post_actions: list[dict] | None = None, *, name: str | None = None
) -> NodeConfig:
    node: dict[str, Any] = {
        "task_messages": [],
        "pre_actions": [{"type": "tts_say", "text": text}],
        "functions": [],
        "respond_immediately": False,
    }
    if name is not None:
        node["name"] = name
    if post_actions is not None:
        node["post_actions"] = post_actions
    return cast(NodeConfig, node)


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


async def _speak_dynamic_prompt(action: dict, flow_manager: FlowManager) -> None:
    text = action["text_builder"](flow_manager)
    await _log_spoken_text(flow_manager, text)
    await flow_manager.worker.queue_frame(TTSSpeakFrame(text=text))


async def _speak_opening_line(
    flow_manager: FlowManager,
    prompt_key: str,
    voice: str,
    is_current: Callable[[], bool],
) -> bool:
    if not is_current():
        return False

    text = prompts.get_spoken_prompt(prompt_key)
    pending = getattr(flow_manager, "_opening_tts_prompts", None)
    if not isinstance(pending, dict):
        # The text pipeline and lightweight callers don't run a Flux service.
        await _log_spoken_text(flow_manager, text)
        await flow_manager.worker.queue_frame(OpeningSpeakFrame(text=text, voice=voice))
        await flow_manager.worker.flush_pipeline()
        return is_current()

    finished = asyncio.get_running_loop().create_future()
    frame = OpeningSpeakFrame(
        text=text,
        voice=voice,
        is_current=is_current,
        finished=finished,
        on_play=lambda: _log_spoken_text(flow_manager, text),
    )
    pending[frame.prompt_context_id] = finished
    try:
        await flow_manager.worker.queue_frame(frame)
        return await asyncio.wait_for(finished, OPENING_TTS_TIMEOUT_SECS)
    except TimeoutError:
        logger.warning("Timed out waiting for opening TTS prompt: {}", prompt_key)
        return False
    finally:
        pending.pop(frame.prompt_context_id, None)
        finished.cancel()


def _user_turn_started_count(flow_manager: FlowManager) -> int:
    count = flow_manager.state.get("_user_turn_started_count", 0)
    return count if isinstance(count, int) else 0


async def _speak_language_selection_prompt(
    action: dict, flow_manager: FlowManager
) -> None:
    initial_user_turn_count = _user_turn_started_count(flow_manager)

    def is_current() -> bool:
        return _user_turn_started_count(
            flow_manager
        ) == initial_user_turn_count and not flow_manager.state.get("language")

    english_voice = get_deepgram_tts_voice()
    welcome_prompt_key = action.get("welcome_prompt_key")
    if welcome_prompt_key and not await _speak_opening_line(
        flow_manager, welcome_prompt_key, english_voice, is_current
    ):
        return
    if not await _speak_opening_line(
        flow_manager, action["english_prompt_key"], english_voice, is_current
    ):
        return
    await _speak_opening_line(
        flow_manager,
        action["spanish_prompt_key"],
        get_deepgram_spanish_tts_voice(),
        is_current,
    )


async def resume_language_selection_audio(flow_manager: FlowManager) -> None:
    await _speak_language_selection_prompt(
        {
            "english_prompt_key": "record_language_prompt_english",
            "spanish_prompt_key": "record_language_prompt_spanish",
        },
        flow_manager,
    )


def language_selection_resume_frames(
    flow_manager: FlowManager,
) -> tuple[OpeningSpeakFrame, ...]:
    """Re-ask the chooser without the welcome, from inside an active LLM turn."""
    user_turn_count = _user_turn_started_count(flow_manager)

    def is_current() -> bool:
        return _user_turn_started_count(
            flow_manager
        ) == user_turn_count and not flow_manager.state.get("language")

    def line(prompt_key: str, voice: str) -> OpeningSpeakFrame:
        text = prompts.get_spoken_prompt(prompt_key)
        return OpeningSpeakFrame(
            text=text,
            voice=voice,
            is_current=is_current,
            on_play=lambda: _log_spoken_text(flow_manager, text),
        )

    return (
        line("record_language_prompt_english", get_deepgram_tts_voice()),
        line("record_language_prompt_spanish", get_deepgram_spanish_tts_voice()),
    )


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
            "name": "record_language",
            "task_messages": [],
            "functions": [record_language],
            "pre_actions": [pre_action],
            "post_context_actions": [pre_action],
            "respond_immediately": False,
        },
    )


def node_record_phone_number(phone_number: str | None = None) -> NodeConfig:
    return _build_step_node(
        "record_phone_number", [propose_callback_number, record_phone_number]
    )


def node_record_phone_type(phone_number: str | None = None) -> NodeConfig:
    return _build_step_node("record_phone_type", [record_phone_type])


def node_record_name() -> NodeConfig:
    async def propose(args: FlowArgs, flow_manager: FlowManager):
        return await propose_legal_name(
            flow_manager,
            first=args.get("first") or "",
            middle=args.get("middle") or "",
            last=args.get("last") or "",
            suffix=args.get("suffix") or "",
            caller_spellings=args.get("caller_spellings"),
        )

    return _build_step_node(
        "record_name",
        [
            FlowsFunctionSchema(
                name="propose_legal_name",
                description=(
                    "Speak a spelled-out legal name readback for caller confirmation "
                    "without saving. Call this for every complete legal name or correction."
                ),
                properties={
                    "caller_spellings": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Copy verbatim each letter-by-letter spelling the caller "
                            "gave for their legal name in this turn with spaces between "
                            'letters (e.g. "b r i a n"). Empty list [] if none.'
                        ),
                    },
                    "first": {
                        "type": "string",
                        "description": (
                            "First name as a single word (not spaced letters), using "
                            "the matching value from caller_spellings if applicable."
                        ),
                    },
                    "middle": {
                        "type": "string",
                        "description": (
                            "Middle name as a word (using the matching value from "
                            'caller_spellings if applicable), or "" if absent.'
                        ),
                    },
                    "last": {
                        "type": "string",
                        "description": (
                            "Last name as a word (using the matching value from "
                            "caller_spellings if applicable)."
                        ),
                    },
                    "suffix": {
                        "type": "string",
                        "description": 'Name suffix (e.g. "Jr.", "III"), or "" if absent.',
                    },
                },
                required=["caller_spellings", "first", "middle", "last"],
                handler=propose,
            ),
            record_name,
        ],
    )


def node_record_service_area() -> NodeConfig:
    return _build_step_node("record_service_area", [record_service_area])


def node_record_case_type() -> NodeConfig:
    return _build_step_node("record_case_type", [])


def node_record_adverse_parties() -> NodeConfig:
    return _build_step_node("record_adverse_parties", [record_adverse_parties])


def node_record_domestic_violence() -> NodeConfig:
    return _build_step_node("record_domestic_violence", [record_domestic_violence])


def node_record_dv_exclusion() -> NodeConfig:
    return _build_step_node("record_dv_exclusion", [record_dv_exclusion])


def node_record_household_composition() -> NodeConfig:
    return _build_step_node(
        "record_household_composition", [record_household_composition]
    )


def node_confirm_household_composition(
    number_of_adults: int = 1, number_of_children: int = 0
) -> NodeConfig:
    return _build_step_node(
        "confirm_household_composition",
        [confirm_household_composition, record_household_composition],
    )


def node_record_household_members() -> NodeConfig:
    return _build_step_node("record_household_members", [record_household_members])


def node_record_income() -> NodeConfig:
    return _build_step_node("record_income", [record_income])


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


def node_record_assets_list(current_assets_summary: str = "") -> NodeConfig:
    return _build_step_node("record_assets_list", [record_assets_list])


def node_confirm_assets_over_limit() -> NodeConfig:
    return _build_step_node(
        "confirm_assets_over_limit",
        [continue_intake, send_over_limit_referral_and_end],
    )


def node_record_citizenship() -> NodeConfig:
    return _build_step_node("record_citizenship", [record_citizenship])


def node_record_ssn_last_4() -> NodeConfig:
    return _build_step_node(
        "record_ssn_last_4", [propose_ssn_last_4, record_ssn_last_4]
    )


def node_record_date_of_birth() -> NodeConfig:
    return _build_step_node(
        "record_date_of_birth", [propose_date_of_birth, record_date_of_birth]
    )


def node_record_names() -> NodeConfig:
    async def propose(args: FlowArgs, flow_manager: FlowManager):
        return await propose_additional_names(flow_manager, args["names"])

    async def record(args: FlowArgs, flow_manager: FlowManager):
        return await record_names(flow_manager, args["names"])

    names_schema = {
        "names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first": {"type": "string"},
                    "middle": {
                        "type": "string",
                        "description": 'Supplied middle name, or "" if absent.',
                    },
                    "last": {
                        "type": "string",
                        "description": "Required for Maiden/Former/Other; for Nickname, defaults to legal last name if omitted.",
                    },
                    "suffix": {
                        "type": "string",
                        "description": 'Supplied suffix, or "" if absent.',
                    },
                    "type": {
                        "type": "string",
                        "description": (
                            "Caller-stated or confirmed type. A past-tense reference "
                            "does not establish Former Name. Do not guess or default."
                        ),
                        "enum": [value.value for value in NameTypeValue],
                    },
                },
                "required": ["first", "middle", "last", "suffix", "type"],
                "additionalProperties": False,
            },
        }
    }

    return _build_step_node(
        "record_names",
        [
            FlowsFunctionSchema(
                name="propose_additional_names",
                description=(
                    "Speak a readback of all non-empty additional names and their "
                    "caller-stated types for confirmation without saving. Call this "
                    "once every additional name has its type, or after any correction."
                ),
                required=["names"],
                properties=names_schema,
                handler=propose,
            ),
            FlowsFunctionSchema(
                name="record_names",
                description=(
                    "Save confirmed additional names after propose_additional_names "
                    "and caller confirmation, or call directly with names=[] when "
                    "the caller has no additional names."
                ),
                required=["names"],
                properties=names_schema,
                handler=record,
            ),
        ],
    )


def node_record_address() -> NodeConfig:
    required = ["street", "city", "state", "zip", "county"]
    address_properties = {
        **{field: {"type": "string"} for field in required},
        "street_2": {
            "type": "string",
            "description": "Apartment, suite, or unit, if supplied.",
        },
    }

    async def propose(args: FlowArgs, flow_manager: FlowManager):
        return await propose_address(
            flow_manager,
            **{field: args.get(field, "") for field in required},
            street_2=args.get("street_2"),
        )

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
                name="propose_address",
                description=(
                    "Speak a full mailing address readback for caller confirmation "
                    "without saving. Call this once all required fields are known "
                    "or after any correction."
                ),
                properties=address_properties,
                required=required,
                handler=propose,
            ),
            FlowsFunctionSchema(
                name="record_address",
                description="Save the full mailing address after propose_address and caller confirmation.",
                properties=address_properties,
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
        name="complete_intake",
    )


def _intake_completion_node(flow_manager: FlowManager) -> NodeConfig:
    case_type = flow_manager.state.get("case_type")
    if isinstance(case_type, dict) and case_type.get("requires_review"):
        return _build_static_tts_node(
            prompts.get_spoken_prompt(
                "complete_intake_case_review", _caller_language(flow_manager)
            ),
            post_actions=[{"type": "end_conversation"}],
            name="complete_intake",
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
        name="referral_end",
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

    voice = (
        get_deepgram_spanish_tts_voice()
        if canonical_language == "Spanish"
        else get_deepgram_tts_voice()
    )
    pending = getattr(flow_manager, "_opening_tts_prompts", None)
    if isinstance(pending, dict):
        ready = asyncio.get_running_loop().create_future()
        try:
            await flow_manager.worker.queue_frame(
                SelectFluxVoiceFrame(
                    delta=IntakeFluxTTSService.Settings(voice=voice), ready=ready
                )
            )
            voice_ready = await asyncio.wait_for(ready, OPENING_TTS_TIMEOUT_SECS)
        except TimeoutError:
            logger.warning("Timed out selecting Flux TTS voice: {}", voice)
            voice_ready = False
        finally:
            ready.cancel()
        if not voice_ready:
            return (
                IntakeFlowResult(
                    status=Status.ERROR,
                    error="Could not prepare speech for the selected language. Please try again.",
                ),
                None,
            )

    if canonical_language == "English" and ev_is_true(
        "DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY", default=True
    ):
        stt_delta = DeepgramFluxSTTService.Settings(
            model=get_ev("DEEPGRAM_STT_ENGLISH_MODEL", "flux-general-en"),
            language_hints=[],
        )
        await flow_manager.worker.queue_frame(STTUpdateSettingsFrame(delta=stt_delta))
    elif (
        get_ev("DEEPGRAM_STT_MODEL", FLUX_MULTILINGUAL_MODEL) == FLUX_MULTILINGUAL_MODEL
    ):
        stt_language_hint = (
            Language.ES if canonical_language == "Spanish" else Language.EN
        )
        stt_delta = DeepgramFluxSTTService.Settings(language_hints=[stt_language_hint])
        await flow_manager.worker.queue_frame(STTUpdateSettingsFrame(delta=stt_delta))
    flow_manager.state["tts_voice"] = voice

    result = LanguageResult(status=Status.SUCCESS, language=canonical_language)
    next_node = NodeConfig(node_record_phone_number(_caller_phone_number(flow_manager)))
    return result, next_node


async def propose_callback_number(flow_manager: FlowManager, phone_number: str):
    """Prepare a new callback readback without recording the number."""
    flow_manager.state.pop("_pending_callback", None)
    flow_manager.state.pop("_pending_callback_prompt", None)
    valid, normalized = await _node_dependencies(
        flow_manager
    ).validator.check_phone_number(phone_number=phone_number)
    if not valid:
        return {
            "status": "error",
            "error": "Ask for the complete US callback number.",
        }, None
    question = callback_prompt(
        normalized, flow_manager.state.get("language", {}).get("language", "English")
    )
    flow_manager.state["_pending_callback"] = normalized
    flow_manager.state["_pending_callback_prompt"] = question
    node = node_record_phone_number()
    return {"status": "pending", "phone_number": normalized}, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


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
        if flow_manager.state.get("_pending_callback") != validated_phone_number:
            return IntakeFlowResult(
                status=Status.ERROR,
                error="Nothing saved. Use propose_callback_number for the current number and wait for confirmation.",
            ), None
        flow_manager.state.pop("_pending_callback", None)
        flow_manager.state.pop("_pending_callback_prompt", None)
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


def _collapse_spelled_name(value: str, *, min_letters: int = 3) -> str:
    """Join spaced/hyphenated single-letter spellings like 'j e f f r e y' -> 'Jeffrey'."""
    stripped = value.strip()
    if not stripped:
        return ""
    tokens = [tok for tok in re.split(r"[\s,.\-–—]+", stripped) if tok]
    if len(tokens) >= min_letters and all(
        len(tok) == 1 and tok.isalpha() for tok in tokens
    ):
        joined = "".join(tokens)
        return joined[0].upper() + joined[1:].lower()
    return stripped


async def propose_legal_name(
    flow_manager: FlowManager,
    first: str | None,
    middle: str | None,
    last: str | None,
    suffix: str | None = "",
    caller_spellings: list[str] | None = None,
):
    """Prepare a new spelled-out legal name readback without recording the name."""
    first = _collapse_spelled_name(first or "")
    middle = _collapse_spelled_name(middle or "")
    last = _collapse_spelled_name(last or "")
    suffix = (suffix or "").strip()
    try:
        validated = CallerName.model_validate(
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
        return {
            "status": "error",
            "error": f"Ask for any missing or unclear part of the caller's legal name: {cleaned_error}.",
        }, None

    for part in (validated.first, validated.middle, validated.last, validated.suffix):
        if part and (
            any(char.isdecimal() for char in part)
            or not any(char.isalpha() for char in part)
        ):
            return {
                "status": "error",
                "error": "Name parts must contain letters, not digits. Ask the caller to clarify their legal name.",
            }, None

    if isinstance(caller_spellings, list):
        proposed_parts = [
            part
            for part in (
                validated.first,
                validated.middle,
                validated.last,
                validated.suffix,
            )
            if part
        ]
        folded_tokens: set[str] = set()
        for part in proposed_parts:
            folded_part = fold_name(part.strip()).casefold()
            for piece in (folded_part, *re.split(r"[\s\-–—]+", folded_part)):
                if piece:
                    folded_tokens.add(piece)
                    letters_only = "".join(ch for ch in piece if ch.isalpha())
                    if letters_only:
                        folded_tokens.add(letters_only)
        for raw_spelling in caller_spellings:
            if not isinstance(raw_spelling, str) or not raw_spelling.strip():
                continue
            spelled = _collapse_spelled_name(raw_spelling, min_letters=2)
            folded_spelling = fold_name(spelled.strip()).casefold()
            spelled_letters = "".join(ch for ch in folded_spelling if ch.isalpha())
            if not spelled_letters:
                continue
            if (
                folded_spelling not in folded_tokens
                and spelled_letters not in folded_tokens
            ):
                full_name = " ".join(proposed_parts)
                return {
                    "status": "error",
                    "error": (
                        f'Caller spelled "{spelled}", which is not used in "{full_name}". '
                        f'Replace the matching name part with "{spelled}" and call '
                        "propose_legal_name again (or ask which part it belongs to if "
                        "it does not resemble any part)."
                    ),
                }, None

    language = flow_manager.state.get("language", {}).get("language", "English")
    question = legal_name_prompt(
        first=validated.first,
        middle=validated.middle or "",
        last=validated.last,
        suffix=validated.suffix or "",
        language=language,
    )
    flow_manager.state["_pending_legal_name"] = {
        "first": validated.first,
        "middle": validated.middle or "",
        "last": validated.last,
        "suffix": validated.suffix or "",
        "prompt": question,
    }
    node = node_record_name()
    return {
        "status": "pending",
        "first": validated.first,
        "middle": validated.middle or "",
        "last": validated.last,
        "suffix": validated.suffix or "",
    }, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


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
    flow_manager.state.pop("_pending_legal_name", None)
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
        if (
            len(pending_candidates) == 1
            and corrected == location.strip()
            and resolved.get("outcome") == "unserved"
            and resolved.get("match_type") == "state"
            and (resolved.get("canonical_name") or "").casefold()
            == pending_candidates[0].casefold()
        ):
            _clear_service_area_pending(flow_manager)
            _reset_retry_count(flow_manager)
            return _service_area_success(
                resolved, "unserved", candidate=pending_candidates[0]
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

    if outcome == "unserved" and resolved.get("match_type") == "state":
        # A separate caller turn must confirm that this is the incident state,
        # not where the caller lives. A bare state must not end intake by itself.
        _reset_retry_count(flow_manager)
        state = resolved["canonical_name"]
        _store_service_area_pending(flow_manager, [state])
        return (
            ServiceAreaResult(
                status=Status.ERROR,
                outcome="suggested",
                candidates=[state],
                error=f"Please confirm: did the incident itself happen in {state}?",
            ),
            None,
        )
    if outcome in ("exact_match", "unserved"):
        _reset_retry_count(flow_manager)
        return _service_area_success(resolved, outcome)
    if outcome == "suggested":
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
            error="I couldn't match the incident location to our coverage list. Ask the caller to repeat or spell the city or county. If they gave a town name, ask which county the incident happened in. Do not assume the location is outside coverage.",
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
        is_eligible=False if outcome == "unserved" else resolved.get("is_eligible"),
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
        next_node = NodeConfig(node_record_assets_receives_benefits())
    else:
        result.error = "Over the household income limit"
        next_node = NodeConfig(node_confirm_income_over_limit())
    return result, next_node


@convert_and_log_result("assets")
async def record_assets_receives_benefits(
    flow_manager: FlowManager, receives_benefits: bool
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    flow_manager.state["assets_benefits_answer"] = receives_benefits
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


async def propose_ssn_last_4(flow_manager: FlowManager, ssn_last_4: str):
    """Speak a digit-by-digit SSN last-four readback without saving."""
    flow_manager.state.pop("_pending_ssn_last_4", None)
    is_valid, formatted_ssn = await _node_dependencies(
        flow_manager
    ).validator.check_ssn_last_4(ssn_last_4=ssn_last_4)
    if not is_valid:
        return {
            "status": "error",
            "error": "Ask for all four last digits of the caller's Social Security number.",
        }, None
    language = flow_manager.state.get("language", {}).get("language", "English")
    question = ssn_prompt(formatted_ssn, language)
    flow_manager.state["_pending_ssn_last_4"] = {
        "digits": formatted_ssn,
        "prompt": question,
    }
    node = node_record_ssn_last_4()
    return {"status": "pending", "ssn_last_4": formatted_ssn}, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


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
        flow_manager.state.pop("_pending_ssn_last_4", None)
        next_node = NodeConfig(node_record_date_of_birth())
    else:
        result.error = (
            "Invalid SSN. Please provide the last 4 digits in format: XXXX or XXX-X."
        )
        next_node = None
    return result, next_node


async def propose_date_of_birth(flow_manager: FlowManager, date_of_birth: str):
    """Speak a full date-of-birth readback without saving."""
    flow_manager.state.pop("_pending_dob", None)
    is_valid, formatted_dob = await _node_dependencies(
        flow_manager
    ).validator.check_date_of_birth(dob_string=date_of_birth)
    if not is_valid:
        return {
            "status": "error",
            "error": "Clarify any missing or ambiguous month, day, or four-digit year before proposing.",
        }, None
    language = flow_manager.state.get("language", {}).get("language", "English")
    question = dob_prompt(formatted_dob, language)
    flow_manager.state["_pending_dob"] = {
        "date_of_birth": formatted_dob,
        "prompt": question,
    }
    node = node_record_date_of_birth()
    return {"status": "pending", "date_of_birth": formatted_dob}, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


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
        flow_manager.state.pop("_pending_dob", None)
        next_node = NodeConfig(node_record_names())
    else:
        result.error = "Invalid date of birth. Please provide a date in the format MM/DD/YYYY or similar."
        next_node = None
    return result, next_node


async def propose_additional_names(flow_manager: FlowManager, names: list[dict]):
    """Speak a readback of non-empty additional names and types without saving."""
    flow_manager.state.pop("_pending_additional_names", None)
    if not isinstance(names, list) or not names:
        return {
            "status": "error",
            "error": "Provide at least one additional name to propose, or call record_names(names=[]) if none.",
        }, None
    try:
        existing_names = []
        if "names" in flow_manager.state and "names" in flow_manager.state["names"]:
            existing_names = flow_manager.state["names"]["names"]
        normalized = normalize_additional_names(names, existing_names)
        if not normalized:
            return {
                "status": "error",
                "error": "Do not propose the caller's existing legal name as an additional name.",
            }, None
        CallerNames.model_validate(existing_names + normalized)
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("names", e)
        return {
            "status": "error",
            "error": f"There was an error validating the `names`: {cleaned_error}.",
        }, None

    canonical = [
        {
            key: str(item.get(key) or "").strip()
            for key in ("first", "middle", "last", "suffix", "type")
        }
        for item in normalized
        if isinstance(item, dict)
    ]
    language = flow_manager.state.get("language", {}).get("language", "English")
    question = additional_names_prompt(canonical, language)
    flow_manager.state["_pending_additional_names"] = {
        "names": canonical,
        "prompt": question,
    }
    node = node_record_names()
    return {"status": "pending", "names": canonical}, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


@convert_and_log_result("names")
async def record_names(
    flow_manager: FlowManager, names: list[dict]
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    try:
        existing_names = []
        if "names" in flow_manager.state and "names" in flow_manager.state["names"]:
            existing_names = flow_manager.state["names"]["names"]
        all_names = existing_names + normalize_additional_names(names, existing_names)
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
    flow_manager.state.pop("_pending_additional_names", None)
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


def _normalize_address_fields(
    street: str = "",
    street_2: str | None = None,
    city: str = "",
    state: str = "",
    zip: str = "",
    county: str = "",
) -> Address:
    if all(isinstance(val, str) for val in (street, city, state, zip, county)) and (
        street_2 is None or isinstance(street_2, str)
    ):
        normalized = normalize_address_components(
            street=street,
            street_2=street_2,
            city=city,
            state=state,
            zip=zip,
            county=county,
        )
        return Address.model_validate(
            {
                **normalized,
                "street_2": normalized["street_2"] or None,
            }
        )
    return Address.model_validate(
        {
            "street": street,
            "street_2": street_2,
            "city": city,
            "state": state,
            "zip": zip,
            "county": county,
        }
    )


async def propose_address(
    flow_manager: FlowManager,
    street: str = "",
    street_2: str | None = None,
    city: str = "",
    state: str = "",
    zip: str = "",
    county: str = "",
):
    """Speak a full mailing address readback without saving."""
    flow_manager.state.pop("_pending_address", None)
    try:
        address_validated = _normalize_address_fields(
            street=street,
            street_2=street_2,
            city=city,
            state=state,
            zip=zip,
            county=county,
        )
    except ValidationError as e:
        cleaned_error = clean_pydantic_error_message(e)
        log_pydantic_validation_error("address", e)
        return {
            "status": "error",
            "error": f"There was an error validating the `address`: {cleaned_error}.",
        }, None

    canonical = {
        "street": address_validated.street,
        "street_2": address_validated.street_2 or "",
        "city": address_validated.city,
        "state": address_validated.state,
        "zip": address_validated.zip,
        "county": address_validated.county,
    }
    language = flow_manager.state.get("language", {}).get("language", "English")
    question = address_prompt(canonical, language)
    flow_manager.state["_pending_address"] = {
        "address": canonical,
        "prompt": question,
    }
    node = node_record_address()
    return {"status": "pending", "address": canonical}, cast(
        NodeConfig,
        {
            **node,
            "post_context_actions": [{"type": "tts_say", "text": question}],
            "respond_immediately": False,
        },
    )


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
        address_validated = _normalize_address_fields(
            street=street,
            street_2=street_2,
            city=city,
            state=state,
            zip=zip,
            county=county,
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
    flow_manager.state.pop("_pending_address", None)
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
    flow_manager.state.pop("_pending_address", None)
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
    builder = _intake_node_builders().get(next_step)
    if builder is None:
        raise ValueError(f"""Step '{next_step}' does not exist.""")
    return None, NodeConfig(builder())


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
        name="end_conversation",
    )


async def caller_ended_conversation(
    flow_manager: FlowManager,
) -> tuple[IntakeFlowResult | None, NodeConfig | None]:
    flow_manager.state["intake_end_reason"] = CALLER_ENDED_REASON
    return None, node_caller_ended_conversation(_caller_language(flow_manager))


def node_caller_ended_conversation(language: str = "English") -> NodeConfig:
    return _build_static_tts_node(
        prompts.get_spoken_prompt("end_goodbye", language),
        post_actions=[{"type": "end_conversation"}],
        name=CALLER_ENDED_NODE,
    )
