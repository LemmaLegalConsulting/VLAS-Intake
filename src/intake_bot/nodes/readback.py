"""App-owned readback prompts and structural confirmation checks.

Readback-gated intake fields follow a single structural contract:
1. A ``propose_*`` tool validates/normalizes the candidate value, stores it in
   ``state["_pending_*"]``, and has the application speak the deterministic
   readback prompt via ``tts_say``.
2. The commit tool (``record_*`` / ``finish_adverse_parties``) only succeeds
   when the submitted value matches the pending proposal, the caller replied
   to that completed app-issued readback, and the model quotes that actual reply.
   Interpreting the reply is the model's job.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from intake_bot.caller_stop import answer_before_caller_stop
from intake_bot.contact_safety import CONTACT_TOOLS
from intake_bot.models.intake_names import normalize_additional_names
from intake_bot.models.validator import (
    normalize_address_components,
    normalize_middle_name,
)
from intake_bot.readback_turn import CallerReply, quote_in_reply
from intake_bot.services.reference_data import ReferenceDataLoader

_ENGLISH_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_SPANISH_MONTHS = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)

_EN_ADDITIONAL_NAME_DISPLAY = {
    "Nickname": "nickname",
    "Maiden Name": "maiden name",
    "Former Name": "former name",
    "Other": "other name",
    "Legal Name": "legal name",
}
_ES_ADDITIONAL_NAME_DISPLAY = {
    "Nickname": "apodo",
    "Maiden Name": "nombre de soltera",
    "Former Name": "nombre anterior",
    "Other": "otro nombre",
    "Legal Name": "nombre legal",
}
_ES_PARTY_PHONE_DISPLAY = {
    "mobile": "móvil",
    "home": "casa",
    "business": "trabajo",
    "fax": "fax",
}


def _normalized_words(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold().replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _address_words(text: str) -> str:
    return _normalized_words(text.replace("#", " unit "))


def _normalize_us_phone_digits(digits: str) -> str:
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def _is_spanish(language: str) -> bool:
    return language.strip().casefold() in {"spanish", "es", "español", "espanol"}


# ---------------------------------------------------------------------------
# App-owned deterministic readback prompt builders (English and Spanish)
# ---------------------------------------------------------------------------


def callback_prompt(number: str, language: str = "English") -> str:
    spoken = " ".join(_normalize_us_phone_digits(re.sub(r"\D", "", number)))
    return (
        f"Su número de teléfono es {spoken}. ¿Es correcto?"
        if _is_spanish(language)
        else f"Your callback number is {spoken}. Is that correct?"
    )


def legal_name_prompt(
    *,
    first: str,
    middle: str = "",
    last: str,
    suffix: str = "",
    language: str = "English",
) -> str:
    """Build a deterministic spelled-out readback for the caller's legal name."""
    parts = []
    for raw in (first, *middle.split(), last, suffix):
        part = raw.strip()
        if not part:
            continue
        letters = " ".join(char.upper() for char in part if char.isalpha())
        parts.append(f"{part}, {letters}.")
    spelled = " ".join(parts)
    if _is_spanish(language):
        return f"Su nombre legal es {spelled} ¿Es correcto?"
    return f"Your legal name is {spelled} Is that spelling correct?"


def ssn_prompt(digits: str, language: str = "English") -> str:
    spoken = " ".join(re.sub(r"\D", "", digits))
    if _is_spanish(language):
        return (
            f"Los últimos cuatro dígitos de su número de Seguro Social son {spoken}. "
            "¿Es correcto?"
        )
    return (
        f"The last four digits of your Social Security number are {spoken}. "
        "Is that correct?"
    )


def _format_date_spoken(iso_date: str, language: str = "English") -> str:
    parsed = date.fromisoformat(iso_date)
    if _is_spanish(language):
        month = _SPANISH_MONTHS[parsed.month - 1]
        return f"{parsed.day} de {month} de {parsed.year}"
    month = _ENGLISH_MONTHS[parsed.month - 1]
    return f"{month} {parsed.day}, {parsed.year}"


def dob_prompt(iso_date: str, language: str = "English") -> str:
    spoken = _format_date_spoken(iso_date, language)
    if _is_spanish(language):
        return f"{spoken}. ¿Es correcto?"
    return f"{spoken}. Is that correct?"


def additional_names_prompt(
    names: Sequence[Mapping[str, Any]], language: str = "English"
) -> str:
    spanish = _is_spanish(language)
    labels = _ES_ADDITIONAL_NAME_DISPLAY if spanish else _EN_ADDITIONAL_NAME_DISPLAY
    clauses: list[str] = []
    for idx, item in enumerate(names):
        full = " ".join(
            str(item[key]).strip()
            for key in ("first", "middle", "last", "suffix")
            if item.get(key) and str(item[key]).strip()
        )
        label = labels.get(
            str(item.get("type", "")), "otro nombre" if spanish else "other name"
        )
        if spanish:
            prefix = "Su" if idx == 0 else "su"
            clauses.append(f"{prefix} {label} es {full}")
        else:
            prefix = "Your" if idx == 0 else "your"
            clauses.append(f"{prefix} {label} is {full}")
    joined = "; ".join(clauses)
    if spanish:
        return f"{joined}. ¿Es correcto?"
    return f"{joined}. Is that correct?"


def address_prompt(address: Mapping[str, Any], language: str = "English") -> str:
    street = str(address.get("street") or "").strip()
    street_2 = str(address.get("street_2") or "").strip()
    city = str(address.get("city") or "").strip()
    state = str(address.get("state") or "").strip()
    zip_code = str(address.get("zip") or "").strip()
    county = str(address.get("county") or "").strip()

    street_line = f"{street}, {street_2}" if street_2 else street
    state_spoken = "Virginia" if state.upper() == "VA" else state
    if _is_spanish(language):
        if county.casefold().endswith(" city"):
            county_label = f"la ciudad de {county[:-5].strip()}"
        elif county.casefold().startswith("condado de "):
            county_label = f"el {county}"
        else:
            county_label = f"el condado de {county}"
        return (
            f"Para confirmar, su dirección postal es {street_line}, {city}, "
            f"{state_spoken} {zip_code}, en {county_label}. ¿Es correcto?"
        )
    if county.casefold().endswith((" city", " county")):
        county_label = county
    else:
        county_label = f"{county} County"
    return (
        f"Just to confirm, your mailing address is {street_line}, {city}, "
        f"{state_spoken} {zip_code}, in {county_label}. Is that correct?"
    )


def adverse_parties_prompt(
    parties: Sequence[Mapping[str, Any]], language: str = "English"
) -> str:
    spanish = _is_spanish(language)
    rows: list[str] = []
    for party in parties:
        org = party.get("organization_name")
        if isinstance(org, str) and org.strip():
            name = org.strip()
        else:
            name = " ".join(
                str(party[key]).strip()
                for key in ("first", "middle", "last", "suffix")
                if party.get(key) and str(party[key]).strip()
            )
        details = [name]
        for phone in party.get("phones") or ():
            digits = _normalize_us_phone_digits(
                re.sub(r"\D", "", str(phone.get("number", "")))
            )
            if not digits:
                continue
            spoken = " ".join(digits)
            raw_type = str(phone.get("type") or "").strip().casefold()
            if spanish:
                label = _ES_PARTY_PHONE_DISPLAY.get(raw_type, "teléfono")
            else:
                label = (
                    raw_type
                    if raw_type in {"mobile", "home", "business", "fax"}
                    else "phone"
                )
            details.append(f"{label} {spoken}")
        if dob := party.get("dob"):
            spoken_dob = _format_date_spoken(str(dob), language)
            details.append(
                f"fecha de nacimiento {spoken_dob}" if spanish else f"born {spoken_dob}"
            )
        rows.append(", ".join(details))
    joined = "; ".join(rows)
    if spanish:
        return f"{joined}. ¿Es completa y correcta la lista?"
    return f"{joined}. Is the list complete and correct?"


# ---------------------------------------------------------------------------
# Existing no-value guard
# ---------------------------------------------------------------------------

_REFUSAL = re.compile(
    r"(?:i (?:don['’]t|do not) know(?: (?:my )?(?:date of birth|birth ?date|birth year|social security number|last four digits))?|"
    r"i (?:decline|refuse|prefer not)|(?:i['’]d|i would) rather not|i (?:don['’]t|do not) want to|"
    r"no s[eé](?: mi (?:fecha de nacimiento|n[uú]mero de seguro social))?|"
    r"(?:prefiero|quiero) no|no quiero|me niego)"
    r"(?: (?:to )?(?:say|share|give|confirm|provide|answer|decir|dar|confirmar|responder)(?: (?!if\b|whether\b|si\b)[^!?]*)?)?[.! ]*",
    re.IGNORECASE,
)


def _latest_readback_exchange(messages: Sequence[object]) -> tuple[str, str] | None:
    """Return (latest_assistant_question, latest_caller_reply) if the caller answered a question."""
    turns: list[tuple[str, str]] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") not in {"assistant", "user"}:
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            turns.append((msg["role"], content))
        if len(turns) == 2:
            break
    if len(turns) != 2:
        return None
    (respondent, answer), (speaker, question) = turns
    if (prefix := answer_before_caller_stop(answer)) is not None:
        answer = prefix
    if (
        speaker != "assistant"
        or respondent != "user"
        or "?" in answer
        or "¿" in answer
        or question.count("?") != 1
    ):
        return None
    return question.strip(), answer.strip()


def _canonical_legal_name(args: Mapping[str, object]) -> dict[str, str]:
    return {
        "first": str(args.get("first") or "").strip(),
        "middle": normalize_middle_name(str(args.get("middle") or "")),
        "last": str(args.get("last") or "").strip(),
        "suffix": str(args.get("suffix") or "").strip(),
    }


def _canonical_additional_names(
    names: Sequence[Mapping[str, Any]],
    existing_names: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    normalized = normalize_additional_names(names, existing_names)
    return [
        {
            key: str(item.get(key) or "").strip()
            for key in ("first", "middle", "last", "suffix", "type")
        }
        for item in normalized
        if isinstance(item, Mapping)
    ]


def _canonical_address(args: Mapping[str, object]) -> dict[str, str]:
    return normalize_address_components(
        street=str(args.get("street") or ""),
        street_2=str(args.get("street_2") or ""),
        city=str(args.get("city") or ""),
        state=str(args.get("state") or ""),
        zip=str(args.get("zip") or ""),
        county=str(args.get("county") or ""),
    )


def matching_pending_readback_prompt(
    name: str,
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> str | None:
    """Return the pending app-owned readback prompt when arguments match the pending proposal."""
    if name == "record_phone_number":
        supplied = arguments.get("phone_number")
        candidate = _normalize_us_phone_digits(
            re.sub(r"\D", "", supplied) if isinstance(supplied, str) else ""
        )
        pending_num = state.get("_pending_callback")
        expected = (
            _normalize_us_phone_digits(re.sub(r"\D", "", pending_num))
            if isinstance(pending_num, str)
            else ""
        )
        prompt = str(state.get("_pending_callback_prompt") or "")
        return (
            prompt
            if len(candidate) == 10 and candidate == expected and prompt
            else None
        )

    if name == "record_name":
        if arguments.get("nickname"):
            return None
        pending = state.get("_pending_legal_name")
        if not isinstance(pending, Mapping):
            return None
        if _canonical_legal_name(arguments) != _canonical_legal_name(pending):
            return None
        return str(pending.get("prompt") or "") or None

    if name == "record_ssn_last_4":
        pending = state.get("_pending_ssn_last_4")
        if not isinstance(pending, Mapping):
            return None
        expected_digits = str(pending.get("digits") or "")
        supplied = arguments.get("ssn_last_4")
        candidate = re.sub(r"[- _]", "", supplied) if isinstance(supplied, str) else ""
        if not re.fullmatch(r"[0-9]{4}", candidate) or candidate != expected_digits:
            return None
        return str(pending.get("prompt") or "") or None

    if name == "record_date_of_birth":
        pending = state.get("_pending_dob")
        if not isinstance(pending, Mapping):
            return None
        expected = str(pending.get("date_of_birth") or "")
        supplied = arguments.get("date_of_birth")
        if (
            not isinstance(supplied, str)
            or not supplied.strip()
            or supplied.strip() != expected
        ):
            return None
        return str(pending.get("prompt") or "") or None

    if name == "record_names":
        names = arguments.get("names")
        if not isinstance(names, Sequence) or isinstance(names, str) or not names:
            return None
        pending = state.get("_pending_additional_names")
        if not isinstance(pending, Mapping):
            return None
        existing = state.get("names", {}).get("names", [])
        expected = pending.get("names")
        if not isinstance(expected, list):
            return None
        if _canonical_additional_names(names, existing) != expected:
            return None
        return str(pending.get("prompt") or "") or None

    if name == "record_address":
        pending = state.get("_pending_address")
        if not isinstance(pending, Mapping):
            return None
        expected = pending.get("address")
        if not isinstance(expected, Mapping):
            return None
        if _canonical_address(arguments) != dict(expected):
            return None
        return str(pending.get("prompt") or "") or None

    if name == "finish_adverse_parties" and arguments.get("confirmed") is True:
        from intake_bot.all_llm_flow import draft_parties, pending_party_summary

        parties = draft_parties(state)
        if not parties:
            return None
        pending = pending_party_summary(state)
        if not isinstance(pending, Mapping) or pending.get("parties") != parties:
            return None
        return str(pending.get("prompt") or "") or None

    return None


def _pending_readback_confirmed(
    name: str,
    reply: CallerReply | None,
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> bool:
    prompt = matching_pending_readback_prompt(name, arguments, state)
    return bool(
        prompt and reply and reply.confirms(prompt, arguments.get("caller_quote"))
    )


def _pending_adverse_parties_confirmed(
    reply: CallerReply | None,
    state: Mapping[str, Any],
    quote: object,
) -> bool:
    from intake_bot.all_llm_flow import draft_parties

    parties = draft_parties(state)
    if not parties:
        # The app speaks no readback for an empty list, so the model asks for the
        # "no other parties" confirmation in its own words and only the caller
        # quote can be checked. Requiring a pending summary here would never pass.
        return bool(reply and quote_in_reply(quote, reply.text))
    return _pending_readback_confirmed(
        "finish_adverse_parties",
        reply,
        {"confirmed": True, "caller_quote": quote},
        state,
    )


def _is_explicit_refusal(reply: str) -> bool:
    if not reply:
        return False
    answer = answer_before_caller_stop(reply)
    target = (reply if answer is None else answer).strip()
    return bool(_REFUSAL.fullmatch(target))


# ---------------------------------------------------------------------------
# Non-readback step guards (phone type, benefits, incident locality, language)
# ---------------------------------------------------------------------------

_PHONE_ANSWERS = {
    "mobile": r"mobile|cell(?:ular)?(?: ?phone)?|m[oó]vil|celular",
    "home": r"home(?: phone)?|landline|(?:de )?casa|fijo",
    "work": r"work(?: phone)?|(?:del? )?trabajo|laboral",
    "other": r"other(?: type)?|otro(?: tipo)?",
}


def _phone_type_answer(value: object, answer: str) -> bool:
    if not isinstance(value, str):
        return False
    selected = next(
        (
            pattern
            for kind, pattern in _PHONE_ANSWERS.items()
            if re.fullmatch(rf"{kind}|{pattern}", value.strip(), re.IGNORECASE)
        ),
        None,
    )
    if selected is None:
        return False
    return (
        re.fullmatch(
            r"(?:(?:actually|en realidad)[, ]+)?(?:(?:yes|s[ií])[, ]+|no\s*,\s*)?"
            r"(?:(?:it(?:['’]s| is)|this is|es)(?: (?:a|my|the|un|mi|el))? )?"
            rf"(?:tel[eé]fono )?(?:{selected})(?: phone| number)?[.! ]*",
            answer.strip(),
            re.IGNORECASE,
        )
        is not None
    )


_BENEFITS = (
    r"(?:medicaid|ssi|tanf)(?:[ ,]+(?:(?:and|or|y|o|ni) )?(?:medicaid|ssi|tanf))*"
)
_BENEFIT_NAME = re.compile(r"\b(?:medicaid|ssi|tanf)\b", re.IGNORECASE)
_EXHAUSTIVE_BENEFITS_INTRO = re.compile(
    r"(?:benefits (?:from|such as)|any of (?:these|the following)(?: benefits)?|"
    r"beneficios (?:de|como)|alguno de (?:estos|los siguientes)(?: beneficios)?)[ :]+",
    re.IGNORECASE,
)
_BENEFITS_QUESTION = re.compile(
    r"\b(?:do you (?:(?:personally|currently) )?(?:receive|get|have)|are you (?:currently )?receiving|(?:recibe|tiene)(?: usted)?(?: personalmente| actualmente)?)\b([^?]*)\?\s*$",
    re.IGNORECASE,
)


def _benefits_answer(
    value: object, answer: str, question: str, *, require_subject: bool
) -> bool:
    if type(value) is not bool:
        return False
    mentioned = set(_BENEFIT_NAME.findall(answer.casefold()))
    if (
        require_subject
        and not mentioned
        and not re.search(r"\b(?:benefits?|beneficios?)\b", answer, re.IGNORECASE)
    ):
        return False
    if mentioned:
        requested = _BENEFITS_QUESTION.search(question)
        asked = set(
            _BENEFIT_NAME.findall((requested[1] if requested else question).casefold())
        )
        programs = (
            _EXHAUSTIVE_BENEFITS_INTRO.sub("", requested[1].strip())
            if requested
            else ""
        )
        if value is False and (
            not re.fullmatch(_BENEFITS, programs, re.IGNORECASE)
            or not asked <= mentioned
        ):
            return False
        if require_subject and value is True and asked and not asked & mentioned:
            return False
    positive = rf"(?:yes|s[ií])(?:[, ]+(?:i do|i (?:receive|get|have) {_BENEFITS}|(?:recibo|tengo) {_BENEFITS}))?|(?:i (?:receive|get|have)|recibo|tengo) {_BENEFITS}"
    negative = rf"(?:no)(?:[, ]+(?:i (?:don['’]t|do not)(?: (?:receive|get|have) (?:{_BENEFITS}|(?:any of )?(?:those|them)|any benefits))?|(?:no )?(?:recibo|tengo) (?:{_BENEFITS}|ning[uú]n beneficio|ningunos? beneficios|ningun[oa]?(?: de (?:esos|ellos))?)))?"
    return (
        re.fullmatch(
            rf"(?:{positive if value else negative})[.! ]*", answer, re.IGNORECASE
        )
        is not None
    )


_INCIDENT_SUBJECT_EN = (
    r"(?:the|this|your) (?:(?:legal )?(?:issue|problem|incident)|events?)"
)
_INCIDENT_EN = rf"(?:it|{_INCIDENT_SUBJECT_EN})"
_INCIDENT_SUBJECT_ES = r"(?:(?:el|la|este|esta|su) )?(?:problema|incidente|asunto|situacion|hechos?)(?: legal(?:es)?)?"
_INCIDENT_ES = rf"(?:{_INCIDENT_SUBJECT_ES}|eso)"
_PLACE_EN = r"(?:city|county|locality|place)(?: or (?:city|county))?"
_PLACE_ES = r"(?:ciudad|condado|localidad|lugar)(?: o (?:ciudad|condado))?"
_HAPPEN_ES = r"(?:ocurrio|sucedio|paso|tuvo lugar)"
_HAPPEN_EN = r"(?:happen|occur|take place)"
_HAPPENED_EN = r"(?:happened|occurred|took place)"
_ASK_PLACE_EN = rf"(?:where(?: exactly)?|(?:in )?(?:what|which) {_PLACE_EN})"
_TELL_ME_EN = r"(?:can|could) you (?:please )?tell me"
_TELL_ME_ES = r"(?:podria|puede) (?:por favor )?decirme(?: por favor)?"
_EVENT_ES = rf"(?:{_HAPPEN_ES}(?: {_INCIDENT_ES})?|{_INCIDENT_ES} {_HAPPEN_ES})"
_INCIDENT_QUESTION = re.compile(
    rf"(?:{_ASK_PLACE_EN} did (?:{_INCIDENT_EN}|this|that) {_HAPPEN_EN}(?: in)?|"
    rf"(?:what|which) is the {_PLACE_EN} where {_INCIDENT_SUBJECT_EN} {_HAPPENED_EN}|"
    rf"{_TELL_ME_EN} (?:{_ASK_PLACE_EN}|the {_PLACE_EN} where) (?:{_INCIDENT_EN}|this|that) {_HAPPENED_EN}(?: in)?|"
    rf"(?:{_TELL_ME_ES} )?(?:donde|en que {_PLACE_ES}) {_EVENT_ES}|"
    rf"{_TELL_ME_ES} (?:el|la) {_PLACE_ES} donde {_EVENT_ES})"
)
_EXPLICIT_INCIDENT_SUBJECT = re.compile(
    rf"\b(?:{_INCIDENT_SUBJECT_EN}|{_INCIDENT_SUBJECT_ES})\b"
)
_INCIDENT_NEUTRAL_PREFACE = re.compile(
    r"(?:thanks|thank you|okay|ok|all right|i understand|take your time|"
    r"(?:i m )?sorry(?: i can t do that)?|gracias|entiendo|bien|de acuerdo|tomese su tiempo|"
    r"lo siento(?: no puedo hacer eso)?|disculpe)"
)
_INCIDENT_REPAIR_QUESTION = re.compile(
    rf"(?:{_TELL_ME_EN} (?:(?:that|the) (?:location|place)|(?:what|which) {_PLACE_EN} it was in)"
    r"(?: or would you prefer to say you don t know)?|"
    r"podria decirme (?:(?:el|ese) lugar|esa informacion|el nombre de (?:la ciudad(?: o (?:el )?condado)?|el condado)))"
)
_INCIDENT_REPAIR_REFERENCE = re.compile(
    rf"(?:i need to know the {_PLACE_EN} where {_INCIDENT_EN} {_HAPPENED_EN}"
    r"(?: to (?:see if we can help|continue))?|"
    r"(?:i m sorry )?i can only ask about the location of the legal issue|"
    rf"necesito saber (?:en que {_PLACE_ES}|la ciudad o el condado donde) {_EVENT_ES}(?: para continuar(?: con su solicitud)?)?)"
)


def is_incident_location_question(text: str) -> bool:
    """Check that the question asks where the event occurred, not where someone lives."""
    if not text.rstrip().endswith("?") or text.count("?") != 1:
        return False
    clauses = [
        words for part in re.split(r"[.!;¿\n]", text) if (words := _address_words(part))
    ]
    if not clauses:
        return False
    question = clauses[-1]
    if _INCIDENT_QUESTION.fullmatch(question):
        return bool(_EXPLICIT_INCIDENT_SUBJECT.search(question)) or all(
            _INCIDENT_NEUTRAL_PREFACE.fullmatch(clause)
            or _INCIDENT_REPAIR_REFERENCE.fullmatch(clause)
            for clause in clauses[:-1]
        )
    return bool(
        len(clauses) > 1
        and _INCIDENT_REPAIR_QUESTION.fullmatch(question)
        and _INCIDENT_REPAIR_REFERENCE.fullmatch(clauses[-2])
        and all(_INCIDENT_NEUTRAL_PREFACE.fullmatch(clause) for clause in clauses[:-2])
    )


SERVICE_AREA_PENDING_KEY = "_pending_service_area"


def service_area_question(candidates: Sequence[str], language: str) -> str:
    spanish = _is_spanish(language)
    if len(candidates) == 1:
        if spanish:
            return f"¿Ocurrió el incidente en {candidates[0]}?"
        return f"Did the incident happen in {candidates[0]}?"
    if len(candidates) == 2:
        first, second = candidates
        if spanish:
            return f"¿Ocurrió el incidente en {first} o en {second}?"
        return f"Did the incident happen in {first} or {second}?"
    if spanish:
        return "¿En qué ciudad o condado ocurrió el problema legal?"
    return "What city or county did the legal issue happen in?"


def collapse_spelled_words(words: str) -> str:
    """Join contiguous runs of two or more single-letter tokens into one word."""
    tokens = words.split()
    out: list[str] = []
    run: list[str] = []
    for tok in tokens:
        if len(tok) == 1 and tok.isalpha():
            run.append(tok)
        else:
            if len(run) >= 2:
                out.append("".join(run))
            else:
                out.extend(run)
            run = []
            out.append(tok)
    if len(run) >= 2:
        out.append("".join(run))
    else:
        out.extend(run)
    return " ".join(out)


def _place_in_quote(location: str, quote: str) -> bool:
    place = _address_words(location)
    if not place:
        return False
    quoted = _address_words(quote)
    if f" {place} " in f" {quoted} ":
        return True
    collapsed_quote = collapse_spelled_words(quoted)
    if collapsed_quote == quoted:
        return False
    collapsed_place = collapse_spelled_words(place)
    if f" {collapsed_place} " in f" {collapsed_quote} ":
        return True
    joined_place = "".join(collapsed_place.split())
    return bool(joined_place) and joined_place in collapsed_quote.split()


def service_area_decision_is_grounded(
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
    reply: CallerReply | None,
    *,
    final_answer: str | None = None,
) -> bool:
    """Bind the model's decision to the whole reply and any current app readback."""
    answer = final_answer if final_answer is not None else reply.text if reply else ""
    quote = arguments.get("caller_quote")
    if not isinstance(quote, str) or not (
        quote_in_reply(quote, answer) and quote_in_reply(answer, quote)
    ):
        return False
    decision = arguments.get("decision")
    location = arguments.get("location")
    if not isinstance(location, str):
        return False
    if decision == "location":
        # A faithful quote alone doesn't ground a different, invented locality.
        return _place_in_quote(location, quote)
    if decision == "unknown":
        return not location

    pending = state.get(SERVICE_AREA_PENDING_KEY, {})
    candidates = pending.get("candidates", ())
    if not reply or not candidates or not reply.confirms(pending["prompt"], quote):
        return False
    if decision == "confirm":
        return len(candidates) == 1 and location == candidates[0]
    if decision == "select":
        # For a qualified answer, a mentioned candidate may be the rejected one.
        # Resolve the model's affirmative place span, not the entire sentence.
        span = arguments.get("selected_place_quote", answer)
        if not isinstance(span, str) or not _address_words(span):
            return False
        return (
            len(candidates) == 2
            and location in candidates
            and f" {_address_words(span)} " in f" {_address_words(quote)} "
            and (
                _address_words(span) == _address_words(location)
                or ReferenceDataLoader().resolve_service_area(span)["canonical_name"]
                == location
            )
        )
    return decision == "reject" and not location


def final_service_area_is_grounded(
    arguments: Mapping[str, object],
    answer: str,
    messages: Sequence[object],
    state: Mapping[str, Any],
    reply: CallerReply | None,
) -> bool:
    if not service_area_decision_is_grounded(
        arguments, state, reply, final_answer=answer
    ):
        return False
    if arguments.get("decision") in ("confirm", "select"):
        return True
    if arguments.get("decision") != "location":
        return False
    # Never drop a qualification when settling a hang-up. Accept a standalone
    # place, or the model's explicit incident statement covering the whole answer.
    statement = arguments.get("explicit_incident_quote")
    exchange = _latest_readback_exchange(messages)
    answer_words = _address_words(answer)
    loc_words = _address_words(str(arguments["location"]))
    collapsed_answer = collapse_spelled_words(answer_words)
    collapsed_loc = collapse_spelled_words(loc_words)
    standalone_place = answer_words == loc_words or (
        collapsed_answer != answer_words
        and collapsed_answer in {collapsed_loc, "".join(collapsed_loc.split())}
    )
    return bool(
        exchange
        and is_incident_location_question(exchange[0])
        and (
            standalone_place
            or (isinstance(statement, str) and statement.strip() == answer.strip())
        )
    )


_LANGUAGE_ALIASES = {
    "english": "English",
    "ingles": "English",
    "spanish": "Spanish",
    "espanol": "Spanish",
}
_LANGUAGE_NAME = r"english|ingles|spanish|espanol"
_LANGUAGE_CHOICE = re.compile(
    r"(?:(?:yes|yeah|yep|si|ok|okay|sure|well|bueno|claro|hello|hola|hi|uh|um|eh|actually|perdon|mejor|please|por favor) )*"
    r"(?:(?:i )?(?:would like|would prefer|d like|d prefer|prefer|want|choose|ll take)(?: to (?:continue|speak))? |"
    r"(?:prefiero|quiero|elijo)(?: (?:seguir|continuar|hablar))? |(?:let s|podemos) (?:continue|continuar) )?"
    rf"(?:(?:in|en) )?(?P<language>{_LANGUAGE_NAME})(?: (?:is fine|works|please|por favor|gracias|thank you))*"
)
_LANGUAGE_CONTRAST = re.compile(r"[,;.]|\b(?:but|pero|actually|mejor|perd[oó]n)\b")
_LANGUAGE_BACKGROUND = re.compile(
    rf"(?:(?:i )?(?:(?:do not|don t|cannot|can t) )?(?:speak|understand)|(?:no )?(?:hablo|entiendo)) (?:{_LANGUAGE_NAME})"
)


def _explicit_language_choice(text: str) -> str | None:
    if "?" in text or "¿" in text:
        return None
    words = _normalized_words(text)
    if choice := _LANGUAGE_CHOICE.fullmatch(words):
        return _LANGUAGE_ALIASES[choice["language"]]
    parts = [
        part
        for raw in _LANGUAGE_CONTRAST.split(text.casefold())
        if (part := _normalized_words(raw))
    ]
    if len(parts) >= 2 and all(
        _LANGUAGE_BACKGROUND.fullmatch(part) for part in parts[:-1]
    ):
        if choice := _LANGUAGE_CHOICE.fullmatch(parts[-1]):
            return _LANGUAGE_ALIASES[choice["language"]]
        return None
    correction = re.split(
        r"\b(?:actually|mejor|perd[oó]n)\b", text, flags=re.IGNORECASE
    )
    if (
        len(correction) == 2
        and _LANGUAGE_CHOICE.fullmatch(_normalized_words(correction[0]))
        and (choice := _LANGUAGE_CHOICE.fullmatch(_normalized_words(correction[1])))
    ):
        return _LANGUAGE_ALIASES[choice["language"]]
    return None


def language_choice_error(language: object, messages: Sequence[object]) -> str | None:
    """Require the caller's latest reply to name English or Spanish explicitly."""
    if not isinstance(language, str):
        return (
            "Nothing saved. Ask in both English and Spanish whether the caller "
            "prefers English or Spanish."
        )
    target = _LANGUAGE_ALIASES.get(_normalized_words(language))
    if target is None:
        return None

    latest_reply = ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "assistant" and isinstance(content, str) and content.strip():
            break
        if (
            role == "user"
            and isinstance(content, str)
            and content.strip()
            and not content.startswith(
                ("Confirmed intake facts", "Active intake step:")
            )
        ):
            prefix = answer_before_caller_stop(content)
            latest_reply = content if prefix is None else prefix
            break

    if _explicit_language_choice(latest_reply) != target:
        return (
            "Nothing saved. The caller did not explicitly choose English or Spanish. "
            "Ask in both English and Spanish whether they want English or Spanish."
        )
    return None


# ---------------------------------------------------------------------------
# Unified transition and final-answer validation entrypoints
# ---------------------------------------------------------------------------


READBACK_COMMIT_TOOLS = frozenset(
    {
        "record_phone_number",
        "record_name",
        "record_names",
        "record_ssn_last_4",
        "record_date_of_birth",
        "record_address",
        "finish_adverse_parties",
    }
)

TURN_EVIDENCE_TOOLS = READBACK_COMMIT_TOOLS | {"record_service_area"} | CONTACT_TOOLS

READBACK_INVALIDATING_TOOLS = frozenset(
    {
        "propose_callback_number",
        "propose_legal_name",
        "propose_additional_names",
        "propose_ssn_last_4",
        "propose_date_of_birth",
        "propose_address",
        "propose_adverse_parties",
        "record_individual_party",
        "record_organization_party",
        "record_party_details",
        "finish_party_details",
        "correct_party",
        "skip_mailing_address",
    }
)

READBACK_QUOTE = {
    "type": "string",
    "description": (
        "For a readback commit, quote the caller's latest direct confirmation verbatim, "
        "including any words that qualify it. Do not quote the assistant or an earlier reply. "
        "For a permitted no-value answer, quote an explicit refusal if given; otherwise use an empty string."
    ),
}


def _repeat_readback_error(proposal_tool: str) -> str:
    return (
        "Nothing saved. Do NOT speak a readback in text; spoken text cannot confirm or save. "
        f"Call {proposal_tool} with the complete pending value (with any caller correction applied); "
        "do not ask for known details again. Wait for a new direct confirmation and quote it before recording."
    )


def transition_readback_error(
    name: str,
    arguments: Mapping[str, object],
    messages: Sequence[object],
    state: Mapping[str, Any],
    reply: CallerReply | None = None,
) -> str | None:
    """Validate skips against the originating reply and confirmations against pending proposals."""
    if name == "record_language":
        return language_choice_error(arguments.get("language"), messages)

    if name == "record_phone_number":
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_callback_number")

    if name == "record_name":
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_legal_name")

    if name == "record_ssn_last_4":
        digits = arguments.get("ssn_last_4")
        if not digits:
            if reply is not None and _is_explicit_refusal(reply.text):
                return None
            return (
                "Nothing saved. Skip only after the caller explicitly declines or "
                "says they do not know."
            )
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_ssn_last_4")

    if name == "record_date_of_birth":
        value = arguments.get("date_of_birth")
        if not value:
            if reply is not None and quote_in_reply(
                arguments.get("caller_quote"), reply.text
            ):
                return None
            ask_again = (
                _repeat_readback_error("propose_date_of_birth")
                if state.get("_pending_dob")
                else "Ask for the caller's date of birth."
            )
            return (
                "Nothing saved. Skip only if the caller explicitly declines or says they do not know. "
                + ask_again
            )
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_date_of_birth")

    if name == "record_names":
        names = arguments.get("names")
        if not isinstance(names, Sequence) or isinstance(names, str) or not names:
            return None
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_additional_names")

    if name == "record_address":
        if _pending_readback_confirmed(name, reply, arguments, state):
            return None
        return _repeat_readback_error("propose_address")

    if name == "finish_adverse_parties" and arguments.get("confirmed") is True:
        if _pending_adverse_parties_confirmed(
            reply, state, arguments.get("caller_quote")
        ):
            return None
        return _repeat_readback_error("propose_adverse_parties")

    return None


def final_answer_error(
    name: str,
    arguments: Mapping[str, object],
    messages: Sequence[object],
    answer: str,
    state: Mapping[str, Any],
    *,
    from_clarification: bool = False,
    reply: CallerReply | None = None,
) -> str | None:
    """Reject plausible-looking final arguments not supported by the transcript."""
    if (name == "record_date_of_birth" and not arguments.get("date_of_birth")) or (
        name == "record_ssn_last_4" and not arguments.get("ssn_last_4")
    ):
        # The stop controller already selected the caller's intake answer. It
        # may be held from before a later stop-control turn.
        return (
            None
            if _REFUSAL.fullmatch(answer)
            else "No explicit refusal or confirmed value"
        )
    if error := transition_readback_error(name, arguments, messages, state, reply):
        return error
    if name == "record_phone_type" and not _phone_type_answer(
        arguments.get("phone_type"), answer
    ):
        return "No unambiguous matching phone type"
    if name == "record_assets_receives_benefits":
        exchange = _latest_readback_exchange(messages)
        if not _benefits_answer(
            arguments.get("receives_benefits"),
            answer,
            exchange[0] if exchange else "",
            require_subject=from_clarification,
        ):
            return "Expected an explicit answer about the benefit(s) asked"
    if name == "skip_mailing_address" and not (
        _REFUSAL.fullmatch(answer)
        or re.search(
            r"\b(?:no (?:mailing )?address|i (?:don['’]t|do not) have (?:an? |a mailing )?address|no tengo direcci[oó]n)\b",
            answer,
            re.IGNORECASE,
        )
    ):
        return "No explicit refusal or lack of address"
    return None
