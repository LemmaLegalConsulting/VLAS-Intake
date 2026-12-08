"""Check identity-field writes against the latest readback and caller reply."""

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

from num2words import num2words

from intake_bot.caller_stop import (
    answer_before_caller_stop,
    is_readback_assent,
    normalize_readback_assent,
)
from intake_bot.models.intake_names import fold_name, normalize_additional_names
from intake_bot.services.reference_data import non_va_state_name

_DIGITS = {
    word: str(value)
    for words in (
        "zero one two three four five six seven eight nine",
        "cero uno dos tres cuatro cinco seis siete ocho nueve",
    )
    for value, word in enumerate(words.split())
}


def _digit_tokens(text: str) -> list[str]:
    # 'Your last four digits are...' introduces the readback, not an extra 4.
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


def _latest_readback_exchange(messages: Sequence[object]) -> tuple[str, str] | None:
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
        or not question.rstrip().endswith("?")
        or question.count("?") != 1
    ):
        return None
    return question, normalize_readback_assent(answer)


_EN_ASSENT_LEAD = r"(?:(?:yes|yeah|yep) )?"
_ES_ASSENT_LEAD = r"(?:si )?"
_EN_COURTESY_TAIL = r"(?: (?:thank you|thanks|ma'am|sir))?"
_ES_COURTESY_TAIL = r"(?: (?:gracias|senor|senora))?"

_POLITE_READBACK_ASSENT = re.compile(
    r"(?:(?:yes|yeah|yep) )?(?:(?:that's|that is|it's|it is) (?:right|correct)|correct|right) "
    r"(?:thank you|thanks|ma'am|sir)|"
    r"(?:yes|yeah|yep) (?:thank you|thanks|ma'am|sir)|"
    r"(?:si )?(?:(?:es |esos son |son )?correct[oa]s?|esta bien|asi es) (?:gracias|senor|senora)|"
    r"si (?:gracias|senor|senora)"
)

# A tag asking about another field cannot confirm an attributed identity
# assertion. Keep such tags out of the neutral set used for SSN and name.
_NEUTRAL_CONFIRMATION_TAG = (
    r"(?:is (?:that|this|it) (?:right|correct|accurate)|"
    r"did i get (?:that|it)(?: right| correct)?|"
    r"(?:es|est[aá]) (?:eso )?(?:correct[oa]s?|bien|cierto)|verdad|correct[oa]?|right)"
)
_DOB_CONFIRMATION_TAG = (
    rf"(?:{_NEUTRAL_CONFIRMATION_TAG}|"
    r"is (?:that|this) date (?:right|correct|accurate))"
)
_DOB_LABEL_EN = r"(?:date of birth|birth ?date|birthday|date)"
_DOB_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:"
    rf"(?:that|this|the|my) {_DOB_LABEL_EN} is (?:right|correct|accurate)|"
    rf"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) {_DOB_LABEL_EN}"
    rf"){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:"
    r"(?:esa|esta|la|mi) fecha(?: de nacimiento)? (?:es|esta) (?:correcta|bien)|"
    r"(?:ese|este|el|mi) cumpleanos (?:es|esta) (?:correcto|bien)|"
    r"(?:(?:esa|esta) )?es (?:mi fecha(?: de nacimiento)?|la fecha(?: de nacimiento)? correcta)|"
    r"(?:(?:ese|este) )?es (?:mi cumpleanos|el cumpleanos correcto)"
    rf"){_ES_COURTESY_TAIL}"
)
_SSN_EN = r"(?:social security number|ssn)"
_SSN_ES = r"(?:numero de )?(?:seguro|seguridad) social"
_SSN_LAST_EN = rf"(?:the )?(?:last|final) (?:four|4) digits of your {_SSN_EN}"
_SSN_LAST_ES = rf"(?:los )?(?:ultimos|finales) (?:cuatro|4) digitos de su {_SSN_ES}"
_SSN_DIGIT = rf"(?:[0-9]|{'|'.join(_DIGITS)})"
_SSN_VALUE = rf"(?P<digits>{_SSN_DIGIT}(?: {_SSN_DIGIT}){{3}})"
_SSN_TAG = rf"(?:{_NEUTRAL_CONFIRMATION_TAG}|are (?:those|these)(?: digits)? (?:right|correct)|son correctos|es asi)"
_SSN_DIGITS_EN = r"(?:(?:last|final) (?:four|4) )?digits"
_SSN_DIGITS_ES = r"(?:(?:ultimos|finales) (?:cuatro|4) )?digitos"
_SSN_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:"
    rf"(?:those|these|the|my) {_SSN_DIGITS_EN} are (?:right|correct|accurate)|"
    rf"(?:those|these|they) are (?:right|correct|accurate|my {_SSN_DIGITS_EN}|"
    rf"the (?:right|correct|accurate) {_SSN_DIGITS_EN}|the (?:last|final) (?:four|4) digits)|"
    rf"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) (?:last (?:four|4)|{_SSN_EN})"
    rf"){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:"
    rf"(?:esos|estos|los|mis) {_SSN_DIGITS_ES} (?:son|estan) (?:correctos|bien)|"
    rf"(?:(?:esos|estos) )?son (?:mis {_SSN_DIGITS_ES}|los {_SSN_DIGITS_ES} correctos|"
    r"los (?:ultimos|finales) (?:cuatro|4) digitos)"
    rf"){_ES_COURTESY_TAIL}"
)


def _is_dob_assent(answer: str) -> bool:
    return bool(
        is_readback_assent(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _DOB_ASSENT.fullmatch(answer)
    )


def _is_ssn_assent(answer: str) -> bool:
    return bool(
        is_readback_assent(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _SSN_ASSENT.fullmatch(answer)
    )


_SSN_LEAD = (
    r"(?:(?:thank you|thanks|gracias|okay|ok|bien|de acuerdo) )*"
    r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?"
)
_SSN_READBACK = re.compile(
    rf"{_SSN_LEAD}(?:{_SSN_LAST_EN} (?:are|were)|your {_SSN_EN} ends in|"
    rf"{_SSN_LAST_ES} son|su {_SSN_ES} termina en) {_SSN_VALUE} {_SSN_TAG}"
)
_SSN_READBACK_QUESTION = re.compile(
    rf"{_SSN_LEAD}(?:are {_SSN_LAST_EN}|son {_SSN_LAST_ES}) {_SSN_VALUE}"
)


def ssn_readback_digits(question: str) -> str:
    """A single caller-owned last-four assertion, not any four digits in a turn."""
    if not question.rstrip().endswith("?") or question.count("?") != 1:
        return ""
    words = _address_words(question)
    match = _SSN_READBACK.fullmatch(words) or _SSN_READBACK_QUESTION.fullmatch(words)
    return readback_digits(match["digits"]) if match else ""


_SPANISH_MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre"
_DOB_DATE_FIRST_ES = rf"es (?:el )?[\w -]+ de (?:{'|'.join(_SPANISH_MONTHS.split())}) de [\w -]+ su fecha de nacimiento"
_DOB_CONFIRMATION_QUESTION = (
    r"(?:(?:is|was) (?:that your|your) (?:date of birth|birth date)(?: .+)?|"
    r"(?:can|could) you(?: please)? confirm (?:that )?your (?:date of birth|birth date) is .+|"
    r"(?:podr[ií]a |puede )?confirm(?:arme|ar|a|e)(?: si| que)? su fecha de nacimiento es .+|"
    r"es su fecha de nacimiento(?: .+)?|"
    r"(?:es|está) (?:correct[oa]|bien) (?:que su fecha de nacimiento es .+|"
    rf"(?:el )?[\w -]+ de (?:{'|'.join(_SPANISH_MONTHS.split())}) de .+)|{_DOB_DATE_FIRST_ES})"
)


def _confirmed_dob_question(messages: Sequence[object]) -> str:
    """Latest DOB confirmation question, followed by assent."""
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return ""
    question, answer = exchange
    if not _is_dob_assent(answer) or re.search(
        r"\b(?:not|no es|incorrect[oa]?|wrong|instead|en lugar de)\b",
        question,
        re.IGNORECASE,
    ):
        return ""
    text = question.strip().removesuffix("?").strip()
    if re.search(rf"(?:^|[.!,:;¿\s]){_DOB_CONFIRMATION_TAG}$", text, re.IGNORECASE):
        return question
    question_clause = re.split(r"[.!;¿]", text)[-1].strip()
    question_clause = re.sub(
        r"^(?:just to (?:confirm|be (?:absolutely )?sure)|to confirm|(?:solo )?para confirmar),?\s+",
        "",
        question_clause,
        flags=re.IGNORECASE,
    )
    if re.fullmatch(_DOB_CONFIRMATION_QUESTION, question_clause, re.IGNORECASE):
        return question
    return ""


def _date_words(text: str) -> str:
    return " ".join(
        w
        for w in re.findall(r"\w+", text.casefold())
        if w not in {"the", "of", "and", "de"}
    )


def _iter_date_phrases(dob: date):
    for lang, months in (
        (
            "en",
            "January February March April May June July August September October November December",
        ),
        ("es", _SPANISH_MONTHS),
    ):
        month = months.split()[dob.month - 1]
        days = {str(dob.day), f"{dob.day:02d}", num2words(dob.day, lang=lang)}
        if lang == "en":
            days.update(
                num2words(dob.day, lang=lang, to=form)
                for form in ("ordinal", "ordinal_num")
            )
        elif dob.day == 1:
            days.add("primero")
        years = {
            str(dob.year),
            num2words(dob.year, lang=lang, to="year"),
            num2words(dob.year, lang=lang),
        }
        for day in days:
            for year in years:
                for phrase in (f"{month} {day} {year}", f"{day} {month} {year}"):
                    yield lang, _date_words(phrase)


def _date_read_back(question: str, value: str) -> bool:
    try:
        dob = date.fromisoformat(value)
    except ValueError:
        return False

    if not question:
        return False
    text = _date_words(question)
    for lang, phrase in _iter_date_phrases(dob):
        # The entire readback must assert this date; a date
        # mentioned in a correction or list is not confirmation.
        if re.fullmatch(
            r"(?:(?:thank you|thanks|take your time|excuse me|sorry|gracias|disculpe|lo siento|okay|ok|bien|(?:de )?acuerdo) )*"
            r"(?:(?:just to (?:confirm|be (?:absolutely )?sure)|to confirm|(?:solo )?para confirmar) )?"
            r"(?:(?:can|could) you(?: please)? confirm(?: that)? |"
            r"(?:podr[ií]a |puede )?confirm(?:arme|ar|a|e)(?: si| que)? |"
            r"(?:es|est[aá]) (?:correct[oa]|bien)(?: que)? )?"
            r"(?:you said (?:your (?:date birth|birth date|birthday) (?:is|was) )?|"
            r"i (?:have|heard) (?:your date birth as )?|"
            r"(?:(?:is|was) )?your (?:date birth|birth date|birthday) (?:(?:is|was) )?|"
            r"(?:es )?su fecha nacimiento (?:es )?)?(?:el )?"
            rf"{phrase}(?: {_DOB_CONFIRMATION_TAG})?",
            text,
        ) or (
            lang == "es"
            and re.fullmatch(
                rf"es (?:el )?{phrase} su fecha nacimiento",
                text,
            )
        ):
            return True
    return False


_PHONE_LABEL = r"(?:(?:call ?back|phone|telephone) )?number"
_SPANISH_PHONE_LABEL = r"n[uú]mero(?: de tel[eé]fono)?"
READBACK_DIGIT_TOKEN = rf"\b(?:[0-9]+|{'|'.join(_DIGITS)})\b"
_CALLBACK_NUMBER = (
    rf"\+?\(?{READBACK_DIGIT_TOKEN}(?:[-+().,\s]+{READBACK_DIGIT_TOKEN})*\)?"
)
_CALLBACK_TAG = (
    rf"(?:{_NEUTRAL_CONFIRMATION_TAG}|"
    rf"is (?:that|this|it) (?:the correct|your) {_PHONE_LABEL}|"
    rf"is (?:that|this) {_PHONE_LABEL} (?:right|correct|accurate)|"
    rf"es (?:ese|este) su {_SPANISH_PHONE_LABEL}|"
    rf"(?:es|est[aá]) (?:correcto|bien) (?:ese|este|el) {_SPANISH_PHONE_LABEL})"
)
_CALLBACK_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:"
    rf"(?:that|this|the|my) {_PHONE_LABEL} is (?:right|correct|accurate)|"
    rf"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) {_PHONE_LABEL}"
    rf"){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:"
    rf"(?:ese|este|el|mi) {_SPANISH_PHONE_LABEL} (?:es|esta) (?:correcto|bien)|"
    rf"(?:(?:ese|este) )?es (?:mi {_SPANISH_PHONE_LABEL}|el {_SPANISH_PHONE_LABEL} correcto)"
    rf"){_ES_COURTESY_TAIL}"
)


def _is_callback_assent(answer: str) -> bool:
    return bool(
        is_readback_assent(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _CALLBACK_ASSENT.fullmatch(answer)
    )


_CALLBACK_ASSERTION_LABEL = (
    rf"(?:i (?:have|heard|wrote down)(?: your {_PHONE_LABEL} as)?|"
    rf"you said(?: your {_PHONE_LABEL} (?:is|was))?|your {_PHONE_LABEL} (?:is|was)|"
    rf"tengo(?: su {_SPANISH_PHONE_LABEL}(?: como)?)?|su {_SPANISH_PHONE_LABEL} es)"
)
_CALLBACK_ASSERTION = (
    rf"(?:(?:{_CALLBACK_ASSERTION_LABEL}|(?P<recorded_label>i have recorded:?)) )?"
    rf"(?P<number>{_CALLBACK_NUMBER})"
)
_LINE_SPLIT_CALLBACK_LABEL = re.compile(
    rf"(?:your {_PHONE_LABEL} (?:is|was)|su {_SPANISH_PHONE_LABEL} es)", re.IGNORECASE
)
_CALLBACK_QUESTION = re.compile(
    rf"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar),?\s+)?"
    rf"(?:is your {_PHONE_LABEL}[, ]+|"
    rf"(?:can|could) you(?: please)? confirm (?:that )?your {_PHONE_LABEL} is |"
    rf"es su {_SPANISH_PHONE_LABEL}[, ]+|"
    rf"(?:podr[ií]a |puede )?confirm(?:arme|ar|a|e)(?: si| que)? su {_SPANISH_PHONE_LABEL} es |"
    rf"es correcto el {_SPANISH_PHONE_LABEL} )"
    rf"(?P<number>{_CALLBACK_NUMBER})(?:\s+(?:correct|right|accurate))?",
    re.IGNORECASE,
)
_CALLBACK_VALUE_QUESTION = re.compile(
    rf"(?:is (?P<number>{_CALLBACK_NUMBER})\s+(?:the correct|your) {_PHONE_LABEL}|"
    rf"es (?P<spanish_number>{_CALLBACK_NUMBER})\s+el {_SPANISH_PHONE_LABEL} correcto)",
    re.IGNORECASE,
)
# A bare number or generic recorded-value label may continue an earlier
# clause. Only neutral readback introductions can precede it, not a broken-off
# rejection or change-from clause.
_CALLBACK_NEUTRAL_INTRO = re.compile(
    r"(?:okay|ok|thanks|thank you|all right|just to confirm|to confirm|i(?: have|'ve) corrected (?:that|it)|"
    r"let me (?:read (?:it|that|the number) back|confirm)|"
    r"bien|de acuerdo|gracias|(?:solo )?para confirmar)",
    re.IGNORECASE,
)
_SUPERSEDED_CALLBACK = re.compile(
    rf"\b(?:(?:this|that|it|here) (?:is|was) (?:your|the) (?:old|previous) (?:call ?back |phone |telephone )?number|"
    r"(?:i (?:still )?have|that s) (?:your|the) (?:old|previous) (?:call ?back |phone |telephone )?number|"
    r"not (?:your|the) new (?:number|one)|"
    r"(?:chang(?:e|ing)|switch(?:ing)?) from|(?:do not|don t) use (?:this|that|the) number|"
    rf"(?:este|ese) (?:es|era) (?:su|el) {_SPANISH_PHONE_LABEL} (?:anterior|viejo|antiguo)|"
    r"no es (?:su|el) (?:nuevo numero|numero nuevo)|"
    r"(?:cambiar|cambiando) (?:de|desde)|no use (?:este|ese|el) numero)\b"
)
_OLD_CALLBACK_MENTION = re.compile(
    r"\b(?:(?:old|previous) (?:call ?back |phone |telephone )?number|"
    rf"{_SPANISH_PHONE_LABEL} (?:anterior|viejo|antiguo))\b"
)
_NEGATED_CALLBACK_VALUE = re.compile(
    rf"(?:^|[,;:—–-]\s*|\b(?:and|or|y|o|ni)\s+)(?:(?:please )?(?:do not|don['’]t) use|(?:por favor,? )?no use) "
    rf"(?P<digits>{_CALLBACK_NUMBER})(?=$|[\s,:])",
    re.IGNORECASE,
)
_OLD_CALLBACK_VALUE = re.compile(
    rf"(?:(?:your|the) (?:old|previous) {_PHONE_LABEL} (?:ended in|was|is)|"
    rf"(?:su|el) {_SPANISH_PHONE_LABEL} (?:anterior|viejo|antiguo) (?:terminaba en|era|es)) "
    rf"(?P<digits>{_CALLBACK_NUMBER})",
    re.IGNORECASE,
)


def _normalize_us_phone_digits(digits: str) -> str:
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def _matches_old_callback_digits(proposed_digits: str, old_digits: str) -> bool:
    if not old_digits:
        return True
    norm_proposed = _normalize_us_phone_digits(proposed_digits)
    norm_old = _normalize_us_phone_digits(old_digits)
    if len(norm_old) >= 10:
        return norm_proposed == norm_old
    return norm_proposed.endswith(norm_old)


def _rejected_callback_values(value: str) -> list[str]:
    # Commas can delimit either spoken digit groups or complete numbers.
    values = [""]
    for group in value.split(","):
        if len(values[-1]) >= 10:
            values.append("")
        values[-1] += readback_digits(group)
    return values


def _check_callback_context(clauses: Sequence[str], number: str) -> str:
    digits = readback_digits(number)
    for clause in clauses:
        words = _address_words(clause)
        if _SUPERSEDED_CALLBACK.search(words):
            return ""
        # A trailing qualifier does not undo a directive to reject a number.
        rejections = list(_NEGATED_CALLBACK_VALUE.finditer(clause))
        for index, rejected in enumerate(rejections):
            end = (
                rejections[index + 1].start()
                if index + 1 < len(rejections)
                else len(clause)
            )
            remainder = clause[rejected.end() : end]
            values = _rejected_callback_values(rejected["digits"])
            # A positive directive starts a new assertion, not another object
            # of the rejection. Do not split inside another negated "do not use" / "no use".
            objects = re.split(
                r"(?<!not )(?<!n['’]t )(?<!no )\b(?:use|usa|utilice)\b",
                remainder,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if re.search(r"(?:,|\b(?:or|and|ni|o|y)\b)", objects, re.IGNORECASE):
                for value in re.findall(_CALLBACK_NUMBER, objects, re.IGNORECASE):
                    values.extend(_rejected_callback_values(value))
            if any(_matches_old_callback_digits(digits, value) for value in values):
                return ""
        if rejections and rejections[0].start() == 0:
            clause = clause[rejections[0].end() :].strip()
            words = _address_words(clause)
        if not _OLD_CALLBACK_MENTION.search(words):
            continue
        if not readback_digits(clause):
            continue
        # An explicit contrast can identify a different old number or suffix
        # without negating the value asserted in the confirmation question.
        old_value = _OLD_CALLBACK_VALUE.fullmatch(clause)
        if old_value is None or _matches_old_callback_digits(
            digits, readback_digits(old_value["digits"])
        ):
            return ""
    return digits


def callback_readback_digits(question: str) -> str:
    """Extract the single positively asserted value in a callback confirmation."""
    question = question.strip()
    if not question.endswith("?") or question.count("?") != 1:
        return ""
    # A number may be dotted; only a period outside a numeric group ends a clause.
    clauses = [
        clause.strip()
        for clause in re.split(r"(?<![0-9])\.|\.(?![0-9])|[!;¿\n]", question[:-1])
        if clause.strip()
    ]
    if not clauses:
        return ""
    last = clauses[-1]
    if match := _CALLBACK_QUESTION.fullmatch(last):
        return _check_callback_context(clauses[:-1], match["number"])
    if match := _CALLBACK_VALUE_QUESTION.fullmatch(last):
        return _check_callback_context(
            clauses[:-1], match["number"] or match["spanish_number"]
        )
    if re.fullmatch(_CALLBACK_TAG, last, re.IGNORECASE):
        if len(clauses) < 2:
            return ""
        match = re.fullmatch(_CALLBACK_ASSERTION, clauses[-2], re.IGNORECASE)
        intro = clauses[:-2]
    else:
        match = re.fullmatch(
            rf"{_CALLBACK_ASSERTION}[,\s]+{_CALLBACK_TAG}", last, re.IGNORECASE
        )
        intro = clauses[:-1]
    if not match:
        return ""
    bare = not match.start("number")
    if bare and intro and _LINE_SPLIT_CALLBACK_LABEL.fullmatch(intro[-1].rstrip(": ")):
        # A transcript can put the exact, digit-free label on a separate line.
        intro = intro[:-1]
    if (bare or match["recorded_label"]) and not all(
        _CALLBACK_NEUTRAL_INTRO.fullmatch(clause) for clause in intro
    ):
        return ""
    return _check_callback_context(intro, match["number"])


def callback_prompt(number: str, language: str) -> str:
    spoken = " ".join(number.removeprefix("+1"))
    return (
        f"Su número de teléfono es {spoken}. ¿Es correcto?"
        if language == "Spanish"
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
    if language == "Spanish":
        return f"Su nombre legal es {spelled} ¿Es correcto?"
    return f"Your legal name is {spelled} Is that spelling correct?"


def pending_callback_confirmed(
    messages: Sequence[object], state: Mapping[str, Any]
) -> bool:
    number = state.get("_pending_callback")
    exchange = _latest_readback_exchange(messages)
    if not isinstance(number, str) or not exchange:
        return False
    question, answer = exchange
    return question.strip() == callback_prompt(
        number, state.get("language", {}).get("language", "English")
    ) and _is_callback_assent(answer)


def _confirmed_callback_digits(messages: Sequence[object]) -> str:
    if (exchange := _latest_readback_exchange(messages)) is not None:
        question, answer = exchange
        if _is_callback_assent(answer):
            return callback_readback_digits(question)
    return ""


def readback_error(
    tool: str, arguments: Mapping[str, object], messages: Sequence[object]
) -> str | None:
    if tool == "record_name":
        legal_name = {key: val for key, val in arguments.items() if key != "nickname"}
        if _confirmed_name(messages, legal_name):
            return None
        return "Nothing saved. Call propose_legal_name with the complete legal name and wait for confirmation before recording."
    if tool == "record_date_of_birth":
        value = arguments.get("date_of_birth")
        if not value or (
            isinstance(value, str)
            and _date_read_back(_confirmed_dob_question(messages), value)
        ):
            return None
        return "Nothing saved. Clarify any ambiguity. Read back the month by name, numeric day and full year, and ask the caller to answer yes or no. After confirmation record that same date as YYYY-MM-DD."
    if tool == "record_ssn_last_4":
        digits = arguments.get("ssn_last_4")
        if not digits:
            reply = next(
                (
                    message.get("content")
                    for message in reversed(messages)
                    if isinstance(message, dict) and message.get("role") == "user"
                ),
                None,
            )
            if isinstance(reply, str):
                answer = answer_before_caller_stop(reply)
                if _REFUSAL.fullmatch((reply if answer is None else answer).strip()):
                    return None
            return "Nothing saved. Skip only after the caller explicitly declines or says they do not know."
        candidate = re.sub(r"[- _]", "", digits) if isinstance(digits, str) else ""
        exchange = _latest_readback_exchange(messages)
        if (
            re.fullmatch(r"[0-9]{4}", candidate)
            and exchange
            and _is_ssn_assent(exchange[1])
            and ssn_readback_digits(exchange[0]) == candidate
        ):
            return None
        return "Nothing saved. Read back the last four digits of the caller's Social Security number one at a time and wait for explicit confirmation."
    elif tool == "record_phone_number":
        supplied = arguments.get("phone_number")
        candidate = _normalize_us_phone_digits(
            re.sub(r"\D", "", supplied) if isinstance(supplied, str) else ""
        )
        spoken = _normalize_us_phone_digits(_confirmed_callback_digits(messages))
        # An optional US country code doesn't change the callback number.
        if len(candidate) == 10 and spoken == candidate:
            return None
        label = "complete callback number"
    else:
        return None
    return f"Nothing saved. Clarify any incomplete answer. Read the {label} back digit by digit and ask the caller to answer yes or no. Wait before recording."


_REFUSAL = re.compile(
    r"(?:i (?:don['’]t|do not) know(?: (?:my )?(?:date of birth|birth ?date|birth year|social security number|last four digits))?|"
    r"i (?:decline|refuse|prefer not)|(?:i['’]d|i would) rather not|i (?:don['’]t|do not) want to|"
    r"no s[eé](?: mi (?:fecha de nacimiento|n[uú]mero de seguro social))?|"
    r"(?:prefiero|quiero) no|no quiero|me niego)"
    r"(?: (?:to )?(?:say|share|give|confirm|provide|answer|decir|dar|confirmar|responder)(?: (?!if\b|whether\b|si\b)[^!?]*)?)?[.! ]*",
    re.IGNORECASE,
)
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


_SPELLING_ASSENT_CORE = (
    r"(?:(?:that|this|the) spelling (?:is |looks )?(?:right|correct|accurate)|"
    r"(?:that's|that is|it's|it is) (?:the (?:right|correct|accurate) spelling|spelled (?:right|correctly|accurately))|"
    r"(?:that's|that is) how (?:(?:it's|it is) spelled|(?:you|to) spell (?:it|that))|"
    r"spelled (?:right|correctly|accurately))"
)
_CALLER_SPELLING_ASSENT_CORE = (
    rf"(?:{_SPELLING_ASSENT_CORE}|"
    r"my spelling (?:is |looks )?(?:right|correct|accurate)|"
    r"(?:that's|that is) how (?:you|to) spell my name)"
)
_SPANISH_SPELLING_ASSENT_CORE = (
    r"(?:(?:esa|esta|la) ortografia (?:es|esta) (?:correcta|bien)|"
    r"(?:es correcta|esta bien) (?:esa|esta|la) ortografia|"
    r"(?:(?:eso|esto) )?(?:esta|es) (?:bien|correctamente) escrit[oa]|"
    r"asi se escribe|"
    r"(?:ese|este|el) deletreo (?:es|esta) (?:correcto|bien))"
)
_CALLER_SPANISH_SPELLING_ASSENT_CORE = (
    rf"(?:{_SPANISH_SPELLING_ASSENT_CORE}|asi se escribe mi nombre)"
)
_LEGAL_NAME_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:{_CALLER_SPELLING_ASSENT_CORE}|"
    r"(?:that|this|the|my) (?:(?:full )?(?:legal )?)?name is (?:right|correct|accurate)|"
    r"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) (?:full )?(?:legal )?name)"
    rf"{_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:{_CALLER_SPANISH_SPELLING_ASSENT_CORE}|"
    r"(?:ese|este|el|mi) nombre(?: legal| completo){0,2} (?:es|esta) (?:correcto|bien)|"
    r"(?:(?:ese|este) )?es (?:mi nombre(?: legal| completo){0,2}|el nombre(?: legal| completo){0,2} correcto))"
    rf"{_ES_COURTESY_TAIL}"
)


def _is_legal_name_assent(answer: str) -> bool:
    return bool(
        is_readback_assent(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _LEGAL_NAME_ASSENT.fullmatch(answer)
    )


def _confirmed_name(messages: Sequence[object], args: Mapping[str, object]) -> bool:
    exchange = _latest_readback_exchange(messages)
    return bool(
        exchange
        and _is_legal_name_assent(exchange[1])
        and _name_read_back(exchange[0], args)
    )


def _name_read_back(question: str, args: Mapping[str, object]) -> bool:
    parts = [args.get(key, "") for key in ("first", "middle", "last", "suffix")]
    if not all(isinstance(part, str) for part in parts) or not parts[0] or not parts[2]:
        return False
    if not question or args.get("nickname"):
        return False

    # The prompt reads each part as a word, then spells it with spaces (also
    # accepting commas or hyphens). Check each pair in order, including the
    # exact number of spelled parts.
    pairs = []
    for part in parts:
        if isinstance(part, str) and part.strip():
            part = fold_name(part.strip())
            letters = [letter for letter in part if letter.isalpha()]
            if not letters or any(char.isdecimal() for char in part):
                return False
            spelling = r"(?:\s*[-–—,]\s*|\s+)".join(map(re.escape, letters))
            pairs.append(rf"\b{re.escape(part)}[\s,:.]+{spelling}\b")
    spelled_name = r"[\s,:.]+(?:(?:and|y)\s+)?".join(pairs)
    return bool(
        re.fullmatch(
            r"(?:(?:thanks|thank you|gracias|okay|ok|bien|de acuerdo)[\s,:.]+)*"
            r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar|let me confirm|voy a confirmar)[\s,:.]+)?"
            r"(?:your (?:full )?(?:legal )?name(?: (?:is|was))?|"
            r"su nombre(?: (?:legal|completo)){0,2}(?: es)?)[\s,:.]+"
            rf"{spelled_name}[\s,:.¿]+(?:{_NEUTRAL_CONFIRMATION_TAG}|"
            r"is that (?:spelled correctly|spelling (?:right|correct|accurate))|"
            r"(?:esta|es) (?:bien|correctamente) escrit[oa]|"
            r"(?:asi|es asi)|(?:es correcta|esta bien) la ortografia)\s*\?",
            fold_name(question).strip(),
            re.IGNORECASE,
        )
    )


_ADDRESS_UNIT = r"(?:apt|apartment|apartamento|suite|unit|unidad|numero) "
_ADDRESS_STATE = {"virginia": "va", "v a": "va"}


def _normalized_words(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold())
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _address_words(text: str) -> str:
    return _normalized_words(text.replace("#", " unit "))


def _address_read_back(question: str, args: Mapping[str, object]) -> bool:
    fields = ("street", "city", "state", "zip", "county")
    street, city, state, zip_code, county = (
        _address_words(value) if isinstance(value := args.get(field), str) else ""
        for field in fields
    )
    if not all((street, city, state, zip_code, county)):
        return False
    if (
        not re.fullmatch(r"[0-9]+[a-z]? .+", street)
        or not re.fullmatch(r"[0-9]{5}(?: [0-9]{4})?", zip_code)
        or re.search(rf"\b{_ADDRESS_UNIT}", street)
        or re.search(r"\d", f"{city} {state} {county}")
    ):
        return False
    state = _ADDRESS_STATE.get(state, state)
    state_pattern = r"(?:va|v a|virginia)" if state == "va" else re.escape(state)
    county = county.removesuffix(" county").removeprefix("condado de ")
    if not county:
        return False
    unit_arg = args.get("street_2")
    unit_pattern = ""
    if unit_arg not in (None, ""):
        if not isinstance(unit_arg, str):
            return False
        unit = re.sub(rf"^{_ADDRESS_UNIT}", "", _address_words(unit_arg))
        if not re.fullmatch(r"[a-z0-9]+", unit):
            return False
        unit_pattern = rf" {_ADDRESS_UNIT}{re.escape(unit)}"

    # Accept a single complete readback in address order. Anchoring avoids
    # taking a matching fragment from two addresses, a correction, or a
    # separate confirmation question. Unrecognized formats are not verified.
    address = (
        rf"{re.escape(street)}{unit_pattern} {re.escape(city)} {state_pattern} "
        rf"(?:(?:zip(?: code)?|codigo postal) )?{re.escape(zip_code)} "
        rf"(?:(?:in|en(?: el)?) )?(?:condado de )?{re.escape(county)}(?: county)?"
    )
    return (
        re.fullmatch(
            r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?"
            rf"(?:(?:is your (?:mailing )?address|es su direccion(?: postal)?) {address}|"
            r"(?:(?:your (?:mailing )?address is|i have(?: your (?:mailing )?address as)?|su direccion(?: postal)? es) )?"
            rf"{address} "
            r"(?:is (?:that|this|it) (?:right|correct|accurate)|"
            r"is (?:that|this) (?:mailing )?address (?:right|correct|accurate)|"
            r"(?:es|esta) (?:correct[oa]|bien)(?: (?:esa|esta|la) direccion(?: postal)?)?|"
            r"correct[oa]|correct|right))",
            _address_words(question),
        )
        is not None
    )


_ADDRESS_LABEL_EN = r"(?:mailing )?address"
_ADDRESS_LABEL_ES = r"direccion(?: postal)?"
_ADDRESS_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:"
    rf"(?:that|this|the|my) {_ADDRESS_LABEL_EN} is (?:right|correct|accurate)|"
    rf"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) {_ADDRESS_LABEL_EN}"
    rf"){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:"
    rf"(?:esa|esta|la|mi) {_ADDRESS_LABEL_ES} (?:es|esta) (?:correcta|bien)|"
    rf"(?:(?:esa|esta) )?es (?:mi {_ADDRESS_LABEL_ES}|la {_ADDRESS_LABEL_ES} correcta)"
    rf"){_ES_COURTESY_TAIL}"
)


def _confirmed_address(messages: Sequence[object], args: Mapping[str, object]) -> bool:
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return False
    question, answer = exchange
    # Match the entire reply so an address-specific yes cannot hide a correction.
    return bool(
        (
            is_readback_assent(answer)
            or _POLITE_READBACK_ASSENT.fullmatch(answer)
            or _ADDRESS_ASSENT.fullmatch(answer)
        )
        and _address_read_back(question, args)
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
        # A denial of named programs can stand for the whole answer only if
        # the question explicitly enumerates them, with no implicit options.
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
        # With no explicit subject, an earlier clause can establish a different
        # referent. The active incident step supplies the default only when the
        # turn is standalone or its context is neutral or incident-specific.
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
    # Match the complete handler prompt, not just a generic question at the
    # end of a turn that could be asking about an entirely different location.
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


_SERVICE_AREA_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:"
    r"it did|it (?:happened|occurred) there|"
    r"(?:that's|that is) where (?:it|the (?:incident|issue|problem)) (?:happened|occurred)|"
    r"(?:that|this|the) (?:location|place|city|county|state) is (?:right|correct|accurate)|"
    r"(?:that's|that is|it's|it is) the (?:right|correct|accurate) (?:location|place|city|county|state)"
    rf"){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:"
    r"(?:ahi|alli) (?:ocurrio|sucedio|paso)|(?:ocurrio|sucedio|paso) (?:ahi|alli)|"
    r"(?:ese|este|el) (?:lugar|condado|estado) (?:es|esta) (?:correcto|bien)|"
    r"(?:esa|esta|la) (?:ubicacion|ciudad) (?:es|esta) (?:correcta|bien)"
    rf"){_ES_COURTESY_TAIL}"
)


def _is_service_area_assent(answer: str) -> bool:
    return bool(
        is_readback_assent(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _SERVICE_AREA_ASSENT.fullmatch(answer)
    )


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
                _is_service_area_assent(reply)
                and asked_matches
                and (is_readback_assent(proposed) or proposed == candidate)
            ):
                return "yes"  # Use the audited handler's pending-candidate route.
        elif len(pending_candidates) > 1 and _asks_for_pending_incident_choice(
            question, pending_candidates
        ):
            for choice in pending_candidates:
                if _address_words(choice) == proposed == _address_words(answer):
                    return choice

    # Only a question about the incident establishes what a bare place refers
    # to. An explicit caller statement can identify the incident on its own.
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
    # A comma explicitly separates city from state. Do not guess a state from
    # the final words of an arbitrary sentence, residence, or contrast.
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


_PARTY_PHONE_LABELS = {
    "mobile": r"mobile|cell(?:ular)?|movil|celular",
    "home": r"home|landline|casa|fijo|de casa",
    "business": r"business|work|office|trabajo|oficina|negocio|de trabajo",
    "fax": r"fax",
}
_EN_ADDITIONAL_NAME_LABELS = {
    "Nickname": r"nickname|nick name",
    "Maiden Name": r"maiden name",
    "Former Name": r"former name|previous name",
    "Other": r"other name",
    "Legal Name": r"legal name",
}
_ES_ADDITIONAL_NAME_LABELS = {
    "Nickname": r"apodo|sobrenombre",
    "Maiden Name": r"(?:nombre|apellido) de soltera",
    "Former Name": r"nombre (?:anterior|previo)",
    "Other": r"otro nombre",
    "Legal Name": r"nombre legal",
}
_ADDITIONAL_NAME_LABELS = {
    kind: rf"{_EN_ADDITIONAL_NAME_LABELS[kind]}|{_ES_ADDITIONAL_NAME_LABELS[kind]}"
    for kind in _EN_ADDITIONAL_NAME_LABELS
}
_PLURAL_SPELLING_OR_NAMES_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:{_CALLER_SPELLING_ASSENT_CORE}|"
    r"(?:those|these|the) spellings (?:are |look )?(?:right|correct|accurate)|"
    r"(?:they're|they are|those are|these are) (?:(?:the )?(?:right|correct|accurate) (?:names|spellings)|spelled (?:right|correctly|accurately))|"
    r"(?:those|these|the|my) (?:other |additional )?names are (?:right|correct|accurate)|"
    r"(?:those|these) are my (?:other |additional )?names)"
    rf"{_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:{_CALLER_SPANISH_SPELLING_ASSENT_CORE}|"
    r"(?:(?:esos|estos) )?(?:estan|son) (?:bien|correctamente) escrit[oa]s|"
    r"(?:esos|estos|los|mis) (?:otros )?nombres (?:son|estan) (?:correctos|bien)|"
    r"(?:(?:esos|estos) )?son (?:mis (?:otros )?nombres|los (?:otros )?nombres correctos))"
    rf"{_ES_COURTESY_TAIL}"
)
_SINGLE_NAME_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:{_SPELLING_ASSENT_CORE}|"
    r"(?:that|this|the) name is (?:right|correct|accurate)|"
    r"(?:that's|that is|it's|it is) the (?:right|correct|accurate) name)"
    rf"{_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:{_SPANISH_SPELLING_ASSENT_CORE}|"
    r"(?:ese|este|el) nombre (?:es|esta) (?:correcto|bien)|"
    r"(?:(?:ese|este) )?es el nombre correcto)"
    rf"{_ES_COURTESY_TAIL}"
)
_PARTY_PLURAL_NAMES_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:{_SPELLING_ASSENT_CORE}|"
    r"(?:those|these|the) spellings (?:are |look )?(?:right|correct|accurate)|"
    r"(?:they're|they are|those are|these are) (?:(?:the )?(?:right|correct|accurate) (?:names|spellings)|spelled (?:right|correctly|accurately))|"
    r"(?:those|these|the) names are (?:right|correct|accurate))"
    rf"{_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:{_SPANISH_SPELLING_ASSENT_CORE}|"
    r"(?:(?:esos|estos) )?(?:estan|son) (?:bien|correctamente) escrit[oa]s|"
    r"(?:esos|estos|los) nombres (?:son|estan) (?:correctos|bien)|"
    r"(?:(?:esos|estos) )?son los nombres correctos)"
    rf"{_ES_COURTESY_TAIL}"
)
_ADDITIONAL_NAMES_TAG = re.compile(
    r"(?:is (?:that|this) (?:spelled (?:right|correctly|accurately)|(?:spelling|name) (?:right|correct|accurate))|"
    r"are (?:those|these) (?:names|spellings) (?:right|correct|accurate)|"
    r"(?:esta|es) (?:bien|correctamente) escrit[oa]|"
    r"(?:estan|son) (?:bien|correctamente) escrit[oa]s|"
    r"(?:es correcta|esta bien) la ortografia|"
    r"(?:es|esta) (?:correcto|bien) (?:ese|este|el) nombre|"
    r"(?:son|estan) (?:correctos|bien) (?:esos|estos|los) nombres)$"
)
_SUMMARY_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:(?:that(?:'s| is)|it(?:'s| is)) )?"
    rf"(?:complete and correct|correct and complete){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:(?:es|esta) )?"
    rf"(?:complet[oa] y correct[oa]|correct[oa] y complet[oa]){_ES_COURTESY_TAIL}"
)
_PARTY_SUMMARY_ASSENT = re.compile(
    rf"{_EN_ASSENT_LEAD}(?:that(?:'s| is) the complete and correct list|"
    rf"that(?:'s| is) (?:right|correct) there are no other parties){_EN_COURTESY_TAIL}|"
    rf"{_ES_ASSENT_LEAD}(?:esa es la lista completa y correcta|"
    rf"es correct[oa] no hay otras partes){_ES_COURTESY_TAIL}"
)
_PARTY_FOLLOWUP_TAG = re.compile(
    r" is (?:that|this) (?:right|correct) and is there (?:anyone else|another party)$"
)
_PARTY_FOLLOWUP_ASSENT = re.compile(
    r"yes (?:and )?(?:nobody else|no one else|there (?:is nobody|are no other parties))"
)
_SUMMARY_TAG = re.compile(
    r"(?:is (?:that|this|it|(?:this|the) list) (?:complete and correct|correct and complete)|"
    r"(?:es|esta) (?:la lista )?(?:complet[oa] y correct[oa]|correct[oa] y complet[oa])(?: (?:esta|la) lista)?|"
    r"is (?:the|this) list (?:right|correct)|es (?:esta|la) lista correct[oa]|"
    rf"{_NEUTRAL_CONFIRMATION_TAG})$"
)


def _is_additional_names_assent(answer: str, items: Sequence[object]) -> bool:
    if (
        is_readback_assent(answer)
        or _SUMMARY_ASSENT.fullmatch(answer)
        or _POLITE_READBACK_ASSENT.fullmatch(answer)
        or _PLURAL_SPELLING_OR_NAMES_ASSENT.fullmatch(answer)
    ):
        return True
    if len(items) != 1:
        return False
    if _SINGLE_NAME_ASSENT.fullmatch(answer):
        return True
    item = items[0]
    if not isinstance(item, Mapping):
        return False
    item_type = item.get("type")
    if not isinstance(item_type, str):
        return False
    en_label = _EN_ADDITIONAL_NAME_LABELS.get(item_type)
    es_label = _ES_ADDITIONAL_NAME_LABELS.get(item_type)
    if not en_label or not es_label:
        return False
    return bool(
        re.fullmatch(
            rf"{_EN_ASSENT_LEAD}(?:(?:that|this|the|my) (?:{en_label}) is (?:right|correct|accurate)|"
            rf"(?:that's|that is|it's|it is) (?:my|the (?:right|correct|accurate)) (?:{en_label})){_EN_COURTESY_TAIL}|"
            rf"{_ES_ASSENT_LEAD}(?:(?:ese|este|esa|esta|el|la|mi) (?:{es_label}) (?:es|esta) (?:correct[oa]|bien)|"
            rf"(?:(?:ese|este|esa|esta) )?es (?:mi (?:{es_label})|(?:el|la) (?:{es_label}) correct[oa])){_ES_COURTESY_TAIL}",
            answer,
        )
    )


def _summary_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", fold_name(text).casefold()))


def _confirmed_summary_rows(
    messages: Sequence[object],
    *,
    party_list: bool = False,
    assent_check: Callable[[str], bool] | None = None,
    extra_tag: re.Pattern[str] | None = None,
) -> list[str]:
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return []
    question, answer = exchange
    # A separate clause per record keeps details attached to their owner.
    # Preserve semicolons until after splitting, then match each entire row.
    text = question.rstrip().removesuffix("?")
    rows = [_summary_words(part) for part in text.split(";")]
    rows[0] = re.sub(
        r"^(?:(?:thank you|thanks|okay|ok|gracias|bien) )*"
        r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?",
        "",
        rows[0],
    )
    if party_list and (followup := _PARTY_FOLLOWUP_TAG.search(rows[-1])):
        # A bare yes is ambiguous when a compound question also asks whether
        # there is anyone else. Require assent and an explicit negative.
        if not _PARTY_FOLLOWUP_ASSENT.fullmatch(answer):
            return []
        rows[-1] = rows[-1][: followup.start()]
        return rows
    if not (
        is_readback_assent(answer)
        or _SUMMARY_ASSENT.fullmatch(answer)
        or (party_list and _PARTY_SUMMARY_ASSENT.fullmatch(answer))
        or (assent_check is not None and assent_check(answer))
    ):
        return []
    tag = (
        extra_tag.search(rows[-1]) if extra_tag is not None else None
    ) or _SUMMARY_TAG.search(rows[-1])
    if tag is None or tag.start() == 0 or rows[-1][tag.start() - 1] != " ":
        return []
    rows[-1] = rows[-1][: tag.start()].rstrip()
    if party_list:
        rows[-1] = rows[-1].removesuffix(" is the complete list")
    return rows


def _full_name_words(record: Mapping[str, object]) -> str:
    return _summary_words(
        " ".join(
            value
            for field in ("first", "middle", "last", "suffix")
            if isinstance(value := record.get(field), str)
        )
    )


def _party_summary_pattern(party: Mapping[str, Any]) -> str:
    org = party.get("organization_name")
    name = (
        _summary_words(org)
        if isinstance(org, str) and org.strip()
        else _full_name_words(party)
    )
    pattern = rf"(?:(?:i have|tengo(?: a)?|party|parte|the other party is) )?{re.escape(name)}"
    for phone in party.get("phones") or ():
        digits = _normalize_us_phone_digits(
            re.sub(r"[^0-9]", "", str(phone.get("number", "")))
        )
        if not digits:
            return r"(?!)"
        phone_type = _PARTY_PHONE_LABELS.get(str(phone.get("type") or "").casefold())
        label = (
            rf"(?:(?:phone|telefono) )?(?:{phone_type})(?: (?:phone|number|telefono))?"
            if phone_type
            else r"(?:phone(?: number)?|telephone|telefono|numero de telefono)"
        )
        spoken_digits = " ".join(
            rf"(?:{digit}|{'|'.join(word for word, value in _DIGITS.items() if value == digit)})"
            for digit in digits
        )
        pattern += rf" (?:and |y )?{label} {spoken_digits}"
    if dob := party.get("dob"):
        try:
            parsed = date.fromisoformat(dob)
        except (ValueError, TypeError):
            return r"(?!)"
        phrases = {
            " (?:de )?".join(map(re.escape, fold_name(phrase).split(" ")))
            if lang == "es"
            else re.escape(fold_name(phrase))
            for lang, phrase in _iter_date_phrases(parsed)
        }
        pattern += rf" (?:and |y )?(?:born(?: on)?|date of birth|birthday|fecha de nacimiento|nacio|nacid[oa]) (?:el )?(?:{'|'.join(sorted(phrases))})"
    return pattern


def adverse_parties_readback_error(
    parties: Sequence[Mapping[str, Any]], messages: Sequence[object]
) -> str | None:
    """Ensure every adverse party and all recorded details were read back and confirmed."""
    if not parties:
        return None
    names_only = all(
        not party.get("phones") and not party.get("dob") for party in parties
    )
    rows = _confirmed_summary_rows(
        messages,
        party_list=True,
        assent_check=lambda answer: bool(
            _POLITE_READBACK_ASSENT.fullmatch(answer)
            or (
                names_only
                and (
                    _PARTY_PLURAL_NAMES_ASSENT.fullmatch(answer)
                    or (len(parties) == 1 and _SINGLE_NAME_ASSENT.fullmatch(answer))
                )
            )
        ),
    )
    if len(rows) == len(parties) and all(
        re.fullmatch(_party_summary_pattern(party), row)
        for party, row in zip(parties, rows, strict=True)
    ):
        return None
    return (
        "Nothing saved. Read back each party in draft order: full name, then phone type "
        "(or 'phone') and separate digits, then 'born' and the full date with month by name, "
        "only where recorded. Separate parties with semicolons. Ask 'Is the list complete "
        "and correct?' in the caller's language and wait for explicit confirmation."
    )


def additional_names_readback_error(
    names: Sequence[Mapping[str, Any]],
    existing_names: Sequence[Mapping[str, Any]],
    messages: Sequence[object],
) -> str | None:
    """Ensure non-empty additional names and their types were read back and confirmed."""
    if not names:
        return None

    def matches(item: object, row: str) -> bool:
        if not isinstance(item, Mapping) or not all(
            isinstance(field := item.get(key), str) and field.strip()
            for key in ("first", "last", "type")
        ):
            return False
        label = _ADDITIONAL_NAME_LABELS.get(item["type"])
        return bool(
            label
            and re.fullmatch(
                rf"(?:(?:your|su) )?(?:{label}) (?:(?:is|was|es|era) )?{re.escape(_full_name_words(item))}",
                row,
            )
        )

    normalized = normalize_additional_names(names, existing_names)
    rows = _confirmed_summary_rows(
        messages,
        assent_check=lambda answer: _is_additional_names_assent(answer, normalized),
        extra_tag=_ADDITIONAL_NAMES_TAG,
    )
    if len(rows) == len(normalized) and all(
        matches(item, row) for item, row in zip(normalized, rows, strict=True)
    ):
        return None
    if len(normalized) == 1 and (exchange := _latest_readback_exchange(messages)):
        question, answer = exchange
        item = normalized[0]
        if (
            _is_additional_names_assent(answer, normalized)
            and isinstance(item, Mapping)
            and all(
                isinstance(field := item.get(key), str) and field.strip()
                for key in ("first", "last", "type")
            )
            and (label := _ADDITIONAL_NAME_LABELS.get(item["type"]))
        ):
            direct = _summary_words(question.rstrip().removesuffix("?"))
            direct = re.sub(
                r"^(?:(?:thank you|thanks|okay|ok|gracias|bien) )*"
                r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?",
                "",
                direct,
            )
            if re.fullmatch(
                rf"(?:(?:is|was|es|era) (?:(?:your|su) )?(?:{label})|"
                rf"(?:your|su) (?:{label}) (?:is|was|es|era)) {re.escape(_full_name_words(item))}",
                direct,
            ):
                return None
    return (
        "Nothing saved. Read back each name with its type (for example, 'Your nickname "
        "is Jack Adamson'). Separate names with semicolons and pass them in the same order. "
        "Ask 'Is that correct?' in the caller's language and wait for explicit confirmation."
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
    # An explicit self-correction can replace an earlier named choice.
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


def transition_readback_error(
    name: str,
    arguments: Mapping[str, object],
    messages: Sequence[object],
    state: Mapping[str, Any],
) -> str | None:
    """Validate confirmations for both ordinary commits and final answers."""
    if name == "record_language":
        return language_choice_error(arguments.get("language"), messages)
    if name == "record_phone_number":
        if not pending_callback_confirmed(messages, state):
            return "Nothing saved. Propose the complete callback number and wait for confirmation."
        return None
    if name == "finish_adverse_parties" and arguments.get("confirmed") is True:
        parties = state.get("_llm_parties", {}).get("parties", [])
        return adverse_parties_readback_error(parties, messages)
    if name == "record_names":
        names = arguments.get("names")
        if isinstance(names, Sequence) and not isinstance(names, str):
            return additional_names_readback_error(
                names, state.get("names", {}).get("names", []), messages
            )
    return readback_error(name, arguments, messages)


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
    if name == "record_address" and not _confirmed_address(messages, arguments):
        return "Submitted mailing address did not match a full confirmed readback"
    return None
