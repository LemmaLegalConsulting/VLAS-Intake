"""App-owned readback prompts and structural confirmation checks.

Readback-gated intake fields follow a single structural contract:
1. A ``propose_*`` tool validates/normalizes the candidate value, stores it in
   ``state["_pending_*"]``, and has the application speak the deterministic
   readback prompt via ``tts_say``.
2. The commit tool (``record_*`` / ``finish_adverse_parties``) only succeeds
   when the submitted value matches the pending proposal, the caller replied
   after the readback, and the caller's reply is a natural confirmation without
   negation, correction, pause, uncertainty, refusal, or conflicting digits.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from intake_bot.caller_stop import answer_before_caller_stop, is_readback_assent
from intake_bot.models.intake_names import normalize_additional_names
from intake_bot.services.reference_data import non_va_state_name

_DIGITS = {
    word: str(value)
    for words in (
        "zero one two three four five six seven eight nine",
        "cero uno dos tres cuatro cinco seis siete ocho nueve",
    )
    for value, word in enumerate(words.split())
}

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

READBACK_DIGIT_TOKEN = rf"\b(?:[0-9]+|{'|'.join(_DIGITS)})\b"


def _normalized_words(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold().replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _address_words(text: str) -> str:
    return _normalized_words(text.replace("#", " unit "))


def _digit_tokens(text: str) -> list[str]:
    text = re.sub(
        r"\b(?:last (?:four|4)|[úu]ltimos (?:cuatro|4))\b", "", text.casefold()
    )
    return [
        _DIGITS.get(t, t)
        for t in re.findall(r"\w+", text)
        if t in _DIGITS or t.isdigit()
    ]


def readback_digits(text: str) -> str:
    return "".join(_digit_tokens(text))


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
    for raw in (first, middle, last, suffix):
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
# Natural real-world confirmation verification (structural + blocker-based)
# ---------------------------------------------------------------------------

_HARMLESS_NO_PHRASES = re.compile(
    r"\b(?:"
    r"no (?:problem|worries|issue|issues|middle name|suffix|apartment|unit|apt)|"
    r"there (?:is nobody|are no other parties|is no one) else|"
    r"there are no (?:other|more) parties|"
    r"no (?:other|more) parties|no one else|nobody else|"
    r"no hay (?:problema|otras partes|mas partes|nadie mas)|"
    r"sin problema|ninguna otra parte|nadie mas"
    r")\b"
)

_BLOCKER_TERMS = re.compile(
    r"\b(?:"
    # Negation, correction, contrast
    r"no|not|nope|nah|wrong|incorrect|actually|except|but|instead|"
    r"change|changed|fix|missed|missing|forgot|different|should be|supposed to be|"
    r"spelled|spell|"
    r"incorrecto|incorrecta|incorrectos|incorrectas|mal|equivocado|equivocada|"
    r"pero|sino|excepto|en realidad|en lugar|en vez|cambiar|cambia|"
    r"falta|faltan|se escribe|deletrea|"
    # Pause / hold on
    r"wait|hold on|hang on|one second|a second|a moment|one moment|"
    r"give me a|let me check|checking|"
    r"espere|espera|un momento|un segundo|dejeme ver|verificando|"
    # Uncertainty / refusal
    r"maybe|perhaps|might|not sure|unsure|uncertain|dont know|do not know|"
    r"guess|i think|probably|decline|refuse|prefer not|rather not|"
    r"dont want|do not want|skip|"
    r"tal vez|quizas|quiza|no estoy seguro|no estoy segura|no se|"
    r"creo que|probablemente|prefiero no|no quiero|me niego|saltar|omitir"
    r")\b"
)

_CONFIRMATION_CUES = re.compile(
    r"\b(?:"
    # English natural confirmations (including colloquial & polite variants)
    r"yes|yeah|yep|yup|uh huh|uhhuh|mm hmm|mmhmm|mhm|sure|ok|okay|alright|all right|"
    r"correct|right|accurate|exact|exactly|sounds good|sounds right|you got it|got it|"
    r"thats it|that is it|thats me|that is me|thats my|that is my|this is my|"
    r"it is|they are|good|fine|great|perfect|go ahead|confirmed|confirm|"
    r"affirmative|indeed|absolutely|definitely|spot on|true|"
    # Spanish natural confirmations
    r"si|claro|correcto|correcta|correctos|correctas|bien|bueno|vale|dale|sale|"
    r"exacto|exactamente|asi es|de acuerdo|perfecto|listo|confirmado|confirmo|"
    r"aja|por supuesto|afirmativo|seguro|ciertamente|cierto|"
    r"ese es mi|esa es mi|es mi|esos son mis|son mis"
    r")\b"
)

_REFUSAL = re.compile(
    r"(?:i (?:don['’]t|do not) know(?: (?:my )?(?:date of birth|birth ?date|birth year|social security number|last four digits))?|"
    r"i (?:decline|refuse|prefer not)|(?:i['’]d|i would) rather not|i (?:don['’]t|do not) want to|"
    r"no s[eé](?: mi (?:fecha de nacimiento|n[uú]mero de seguro social))?|"
    r"(?:prefiero|quiero) no|no quiero|me niego)"
    r"(?: (?:to )?(?:say|share|give|confirm|provide|answer|decir|dar|confirmar|responder)(?: (?!if\b|whether\b|si\b)[^!?]*)?)?[.! ]*",
    re.IGNORECASE,
)


def _strip_apostrophes_for_words(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold().replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.replace("'", "")))


def is_natural_readback_confirmation(
    answer: str,
    *,
    pending_digits: str = "",
    allowed_digit_tokens: Sequence[str] = (),
) -> bool:
    """Accept natural EN/ES confirmations while blocking corrections, pauses, and uncertainty."""
    raw = answer.strip()
    if not raw or "?" in raw or "¿" in raw:
        return False
    if (prefix := answer_before_caller_stop(raw)) is not None:
        raw = prefix.strip()
        if not raw or "?" in raw or "¿" in raw:
            return False

    words = _strip_apostrophes_for_words(raw)
    if not words:
        return False

    # Check for conflicting digits if the caller echoed numbers back.
    if pending_digits:
        spoken_digits = readback_digits(raw)
        if spoken_digits:
            norm_spoken = _normalize_us_phone_digits(spoken_digits)
            norm_pending = _normalize_us_phone_digits(pending_digits)
            if norm_spoken != norm_pending:
                return False
    elif allowed_digit_tokens:
        spoken_numbers = re.findall(r"\d+", raw)
        if spoken_numbers and any(
            tok not in allowed_digit_tokens for tok in spoken_numbers
        ):
            return False

    cleaned = _HARMLESS_NO_PHRASES.sub(" ", words)
    if _BLOCKER_TERMS.search(cleaned):
        return False
    return bool(_CONFIRMATION_CUES.search(cleaned))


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


def _prompt_was_spoken(messages: Sequence[object], prompt: str) -> bool:
    """Confirm the app-owned prompt was spoken in the current step's history."""
    target = prompt.strip()
    if not target:
        return False
    return any(
        isinstance(msg, dict)
        and msg.get("role") == "assistant"
        and isinstance(content := msg.get("content"), str)
        and content.strip() == target
        for msg in reversed(messages)
    )


def _pending_confirmed(
    messages: Sequence[object],
    prompt: str,
    *,
    pending_digits: str = "",
    allowed_digit_tokens: Sequence[str] = (),
    require_current_prompt: bool = False,
) -> bool:
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return False
    question, answer = exchange
    if question != prompt.strip() and (
        require_current_prompt or not _prompt_was_spoken(messages, prompt)
    ):
        return False
    return is_natural_readback_confirmation(
        answer,
        pending_digits=pending_digits,
        allowed_digit_tokens=allowed_digit_tokens,
    )


# ---------------------------------------------------------------------------
# Per-step pending-proposal verification helpers
# ---------------------------------------------------------------------------


def pending_callback_confirmed(
    messages: Sequence[object], state: Mapping[str, Any]
) -> bool:
    number = state.get("_pending_callback")
    if not isinstance(number, str) or not number.strip():
        return False
    language = state.get("language", {}).get("language", "English")
    prompt = state.get("_pending_callback_prompt") or callback_prompt(number, language)
    digits = _normalize_us_phone_digits(re.sub(r"\D", "", number))
    return _pending_confirmed(
        messages, prompt, pending_digits=digits, require_current_prompt=True
    )


def _canonical_legal_name(args: Mapping[str, object]) -> dict[str, str]:
    return {
        key: str(args.get(key) or "").strip()
        for key in ("first", "middle", "last", "suffix")
    }


def _pending_legal_name_confirmed(
    messages: Sequence[object],
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> bool:
    pending = state.get("_pending_legal_name")
    if not isinstance(pending, Mapping):
        return False
    expected = {
        key: str(pending.get(key) or "").strip()
        for key in ("first", "middle", "last", "suffix")
    }
    if _canonical_legal_name(arguments) != expected:
        return False
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt)


def _pending_ssn_confirmed(
    messages: Sequence[object],
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> bool:
    pending = state.get("_pending_ssn_last_4")
    if not isinstance(pending, Mapping):
        return False
    expected_digits = str(pending.get("digits") or "")
    supplied = arguments.get("ssn_last_4")
    candidate = re.sub(r"[- _]", "", supplied) if isinstance(supplied, str) else ""
    if not re.fullmatch(r"[0-9]{4}", candidate) or candidate != expected_digits:
        return False
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt, pending_digits=expected_digits)


def _pending_dob_confirmed(
    messages: Sequence[object],
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> bool:
    pending = state.get("_pending_dob")
    if not isinstance(pending, Mapping):
        return False
    expected = str(pending.get("date_of_birth") or "")
    supplied = arguments.get("date_of_birth")
    if not isinstance(supplied, str) or supplied.strip() != expected:
        return False
    try:
        parsed = date.fromisoformat(expected)
    except ValueError:
        return False
    allowed_tokens = (
        str(parsed.year),
        str(parsed.month),
        f"{parsed.month:02d}",
        str(parsed.day),
        f"{parsed.day:02d}",
    )
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt, allowed_digit_tokens=allowed_tokens)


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


def _pending_additional_names_confirmed(
    messages: Sequence[object],
    names: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
) -> bool:
    pending = state.get("_pending_additional_names")
    if not isinstance(pending, Mapping):
        return False
    existing = state.get("names", {}).get("names", [])
    expected = pending.get("names")
    if not isinstance(expected, list):
        return False
    if _canonical_additional_names(names, existing) != expected:
        return False
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt)


def _canonical_address(args: Mapping[str, object]) -> dict[str, str]:
    raw_state = str(args.get("state") or "").strip()
    norm_state = {"virginia": "VA"}.get(raw_state.casefold(), raw_state.upper())
    raw_county = str(args.get("county") or "").strip()
    norm_county = re.sub(
        r"^(?:and\s+)?(?:the\s+)?county\s+as\s+", "", raw_county, flags=re.IGNORECASE
    )
    if norm_county.casefold().startswith("in "):
        norm_county = norm_county[3:].strip()
    if norm_county.casefold().endswith(" county"):
        norm_county = norm_county[:-7].strip()
    return {
        "street": str(args.get("street") or "").strip(),
        "street_2": str(args.get("street_2") or "").strip(),
        "city": str(args.get("city") or "").strip(),
        "state": norm_state,
        "zip": str(args.get("zip") or "").strip(),
        "county": norm_county,
    }


def _pending_address_confirmed(
    messages: Sequence[object],
    arguments: Mapping[str, object],
    state: Mapping[str, Any],
) -> bool:
    pending = state.get("_pending_address")
    if not isinstance(pending, Mapping):
        return False
    expected = pending.get("address")
    if not isinstance(expected, Mapping):
        return False
    if _canonical_address(arguments) != dict(expected):
        return False
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt)


def _pending_adverse_parties_confirmed(
    messages: Sequence[object],
    parties: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
) -> bool:
    if not parties:
        return True
    draft = state.get("_llm_parties")
    if not isinstance(draft, Mapping):
        return False
    pending = draft.get("pending_summary")
    if not isinstance(pending, Mapping):
        return False
    if pending.get("parties") != list(parties):
        return False
    prompt = str(pending.get("prompt") or "")
    return _pending_confirmed(messages, prompt)


def _latest_caller_reply(messages: Sequence[object]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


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


def _asks_for_pending_incident_choice(question: str, candidates: Sequence[str]) -> bool:
    words = _address_words(question)
    names = [_address_words(choice) for choice in candidates]
    list_head, list_last = re.escape(" ".join(names[:-1])), re.escape(names[-1])
    if re.fullmatch(
        rf"i found multiple matching locations {list_head} (?:and )?{list_last} which one is correct|"
        rf"encontre varias ubicaciones coincidentes {list_head} (?:y )?{list_last} cual (?:de (?:estos|esos) lugares )?es (?:el )?correcto",
        words,
    ):
        return True
    if len(names) != 2:
        return False
    for first, second in (names, names[::-1]):
        if re.fullmatch(
            rf"(?:(?:was|is) {_INCIDENT_EN} (?:in )?|did {_INCIDENT_EN} {_HAPPEN_EN} in ){re.escape(first)} or (?:in )?{re.escape(second)}|"
            rf"{_EVENT_ES} en {re.escape(first)} o (?:en )?{re.escape(second)}",
            words,
        ):
            return True
    return False


def final_service_area_location(
    location: object,
    answer: str,
    messages: Sequence[object],
    pending_candidates: Sequence[str],
) -> str | None:
    """Return a location supported by the incident answer, not by residence."""
    if (
        "?" in answer
        or not isinstance(location, str)
        or not (proposed := _address_words(location))
    ):
        return None
    exchange = _latest_readback_exchange(messages)
    if exchange:
        question, reply = exchange
        if len(pending_candidates) == 1:
            candidate = _address_words(pending_candidates[0])
            asked = re.fullmatch(
                r"(?:please confirm )?(?:did (?:it|the (?:incident|issue)(?: itself)?) (?:happen|occur) in|did you mean|"
                r"(?:ocurrio|sucedio) (?:el incidente )?en|quiso decir) (?P<place>.+)",
                _address_words(question),
            )
            pending_state = non_va_state_name(pending_candidates[0])
            asked_matches = asked is not None and (
                asked["place"] == candidate
                or (
                    pending_state is not None
                    and non_va_state_name(asked["place"]) == pending_state
                )
            )
            if (
                is_natural_readback_confirmation(reply)
                and asked_matches
                and (is_readback_assent(proposed) or proposed == candidate)
            ):
                return "yes"
        elif len(pending_candidates) > 1 and _asks_for_pending_incident_choice(
            question, pending_candidates
        ):
            for choice in pending_candidates:
                if _address_words(choice) == proposed == _address_words(answer):
                    return choice

    place = proposed.removesuffix(" virginia").removesuffix(" va")
    if (
        not place
        or is_readback_assent(place)
        or re.search(
            r"\b(?:i live|vivo|reside|resido|but|pero|not|didn t|no ocurrio|no sucedio)\b",
            place,
        )
    ):
        return None
    place_pattern = rf"{re.escape(place)}(?: virginia| va)?"
    reply_text = _address_words(answer)
    incident = re.match(
        r"(?:(?:it|the (?:incident|issue|problem)) (?:happened|occurred|took place) in |"
        r"(?:el (?:incidente|problema) )?(?:ocurrio|sucedio|paso) en (?:el |la )?)",
        reply_text,
    )
    if incident:
        given_place = reply_text[incident.end() :]
    elif exchange and is_incident_location_question(exchange[0]):
        given_place = reply_text
    else:
        return None
    if re.fullmatch(place_pattern, given_place):
        return location
    state = non_va_state_name(location)
    if state and non_va_state_name(given_place) == state:
        return location
    if state and answer.count(",") == 1:
        city_raw, state_text = answer.split(",")
        state_words = _address_words(state_text)
        if (
            state_words
            and given_place.endswith(state_words)
            and non_va_state_name(state_text.strip(" .!?")) == state
            and re.fullmatch(r"[\w '’.-]+", city_raw.strip())
        ):
            city_prefix = given_place.removesuffix(state_words).strip()
            if not incident:
                city_prefix = re.sub(r"^(?:in|en) ", "", city_prefix)
            if (
                city_prefix
                and re.fullmatch(r"[a-z]+(?: [a-z]+){0,3}", city_prefix)
                and not re.search(
                    r"\b(?:i|we|you|he|she|they|it|yo|ella|ellos|nosotros|ustedes|"
                    r"mi|my|our|his|her|their|"
                    r"live[sd]?|living|viv[eoia]\w*|reside[sd]?|resido|moved|"
                    r"court|judge|landlord|attorney|lawyer|home|house|apartment|"
                    r"is|are|was|were|es|fue|era|esta|did|didn|does|doesn|don|"
                    r"never|nunca|not|no|but|pero|in|en|from)\b",
                    city_prefix,
                )
            ):
                return location
    return None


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


def transition_readback_error(
    name: str,
    arguments: Mapping[str, object],
    messages: Sequence[object],
    state: Mapping[str, Any],
) -> str | None:
    """Validate confirmations against app-owned pending proposals."""
    if name == "record_language":
        return language_choice_error(arguments.get("language"), messages)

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
        if (
            len(candidate) == 10
            and candidate == expected
            and pending_callback_confirmed(messages, state)
        ):
            return None
        return (
            "Nothing saved. Call propose_callback_number with the complete callback "
            "number and wait for caller confirmation before recording."
        )

    if name == "record_name":
        if _pending_legal_name_confirmed(messages, arguments, state):
            return None
        return (
            "Nothing saved. Call propose_legal_name with the complete legal name "
            "and wait for caller confirmation before recording."
        )

    if name == "record_ssn_last_4":
        digits = arguments.get("ssn_last_4")
        if not digits:
            if _is_explicit_refusal(_latest_caller_reply(messages)):
                return None
            return (
                "Nothing saved. Skip only after the caller explicitly declines or "
                "says they do not know."
            )
        if _pending_ssn_confirmed(messages, arguments, state):
            return None
        return (
            "Nothing saved. Call propose_ssn_last_4 with the four digits and wait "
            "for caller confirmation before recording."
        )

    if name == "record_date_of_birth":
        value = arguments.get("date_of_birth")
        if not value:
            return None
        if _pending_dob_confirmed(messages, arguments, state):
            return None
        return (
            "Nothing saved. Call propose_date_of_birth with YYYY-MM-DD and wait "
            "for caller confirmation before recording."
        )

    if name == "record_names":
        names = arguments.get("names")
        if not isinstance(names, Sequence) or isinstance(names, str) or not names:
            return None
        if _pending_additional_names_confirmed(messages, names, state):
            return None
        return (
            "Nothing saved. Call propose_additional_names with every additional "
            "name and its type, then wait for caller confirmation before recording."
        )

    if name == "record_address":
        if _pending_address_confirmed(messages, arguments, state):
            return None
        return (
            "Nothing saved. Call propose_address with the complete mailing address "
            "and wait for caller confirmation before recording."
        )

    if name == "finish_adverse_parties" and arguments.get("confirmed") is True:
        parties = state.get("_llm_parties", {}).get("parties", [])
        if _pending_adverse_parties_confirmed(messages, parties, state):
            return None
        return (
            "Nothing saved. Call propose_adverse_parties to read back the full "
            "party list and wait for caller confirmation before finishing."
        )

    return None


def final_answer_error(
    name: str,
    arguments: Mapping[str, object],
    messages: Sequence[object],
    answer: str,
    state: Mapping[str, Any],
    *,
    from_clarification: bool = False,
) -> str | None:
    """Reject plausible-looking final arguments not supported by the transcript."""
    if error := transition_readback_error(name, arguments, messages, state):
        return error
    if (
        name in {"record_date_of_birth", "record_ssn_last_4"}
        and not arguments.get(name.removeprefix("record_"))
        and not _REFUSAL.fullmatch(answer)
    ):
        return "No explicit refusal or confirmed value"
    if name == "record_name" and arguments.get("nickname"):
        return "Submitted nickname did not match a confirmed readback"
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
