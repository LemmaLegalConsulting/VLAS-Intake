"""Check identity-field writes against the latest readback and caller reply."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import date

from num2words import num2words

from intake_bot.caller_stop import answer_before_caller_stop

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


_READBACK_ASSENT = re.compile(
    r"(?:(?:yes|yeah|yep|sí|si) )?(?:yes|yeah|yep|sí|si|correct|right|exactly|"
    r"it is|they are|that's it|(?:that's|that is|it's|it is) (?:right|correct|(?:the correct|my) number)|"
    r"(?:es |esos son |son )?correct[oa]s?|así es|está bien|exacto)"
)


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
    answer = " ".join(re.findall(r"[\w']+", answer.casefold().replace("’", "'")))
    return question, answer


def confirmed_readback_question(messages: Sequence[object]) -> str:
    """Latest spoken question if followed by unqualified assent, otherwise empty."""
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return ""
    question, answer = exchange
    if _READBACK_ASSENT.fullmatch(answer) and re.search(
        r"\b(?:correct|right|accurate|confirm(?:a|ar|arme|e|eme|as)?|did I get that|is that your|is your date of birth|correct[oa]s?|bien|cierto|verdad|es su)\b",
        question,
        re.IGNORECASE,
    ):
        return question
    return ""


def _date_read_back(question: str, value: str) -> bool:
    try:
        dob = date.fromisoformat(value)
    except ValueError:
        return False

    def normalized(text: str) -> str:
        return " ".join(
            w
            for w in re.findall(r"\w+", text.casefold())
            if w not in {"the", "of", "and", "de"}
        )

    if not question:
        return False
    text = normalized(question)
    for lang, months in (
        (
            "en",
            "January February March April May June July August September October November December",
        ),
        (
            "es",
            "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
        ),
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
                    # A year may be a prefix of another ('nineteen eighty-six'
                    # is not a readback of 1980). Require the date to end here
                    # or lead directly into the confirmation question.
                    if re.search(
                        rf"\b{normalized(phrase)}(?:$| (?:is|are|did|does|correct|right|es|está|cierto|verdad|correct[oa])\b)",
                        text,
                    ):
                        return True
    return False


READBACK_TOOLS = {"record_date_of_birth", "record_ssn_last_4", "record_phone_number"}


def readback_error(
    tool: str, arguments: Mapping[str, object], messages: Sequence[object]
) -> str | None:
    if tool == "record_date_of_birth":
        value = arguments.get("date_of_birth")
        if not value or (
            isinstance(value, str)
            and _date_read_back(confirmed_readback_question(messages), value)
        ):
            return None
        return "Nothing saved. Clarify any ambiguity. Read back the month by name, numeric day and full year, and ask the caller to answer yes or no. After confirmation record that same date as YYYY-MM-DD."
    if tool == "record_ssn_last_4":
        digits = arguments.get("ssn_last_4")
        if not digits:  # Existing tool handles refusal and unknown, not a digit write.
            return None
        candidate = re.sub(r"[- _]", "", digits) if isinstance(digits, str) else ""
        if len(candidate) == 4 and _digit_tokens(
            confirmed_readback_question(messages)
        ) == list(candidate):
            return None
        label = "latest four digits"
    elif tool == "record_phone_number":
        supplied = arguments.get("phone_number")
        candidate = re.sub(r"\D", "", supplied) if isinstance(supplied, str) else ""
        spoken = readback_digits(confirmed_readback_question(messages))
        # An optional US country code doesn't change the callback number.
        if len(candidate) == 11 and candidate.startswith("1"):
            candidate = candidate[1:]
        if len(candidate) == 10 and spoken in (candidate, "1" + candidate):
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
            r"(?:(?:yes|s[ií])[, ]+|no\s*,\s*)?"
            r"(?:(?:it(?:['’]s| is)|this is|es)(?: (?:a|my|the|un|mi|el))? )?"
            rf"(?:tel[eé]fono )?(?:{selected})(?: phone| number)?[.! ]*",
            answer.strip(),
            re.IGNORECASE,
        )
        is not None
    )


def _name_read_back(question: str, args: Mapping[str, object]) -> bool:
    parts = [args.get(key, "") for key in ("first", "middle", "last", "suffix")]
    if not all(isinstance(part, str) for part in parts) or not parts[0] or not parts[2]:
        return False
    if not question or args.get("nickname"):
        return False
    # The prompt reads each part as a word, then spells it using hyphens. Check
    # each pair in order, including the exact number of spelled parts.
    pairs = []
    for part in parts:
        if isinstance(part, str) and part.strip():
            letters = [letter for letter in part if letter.isalpha()]
            if not letters:
                return False
            spelling = r"\s*[-–—]\s*".join(map(re.escape, letters))
            pairs.append(rf"\b{re.escape(part.strip())}[\s,:.]+{spelling}\b")
    match = re.search(r"[\s,:.]+".join(pairs), question, re.IGNORECASE)
    return bool(
        match
        and not re.search(
            r"\b\w\s*[-–—]\s*\w\b", question[: match.start()] + question[match.end() :]
        )
    )


_ADDRESS_UNIT = r"(?:apt|apartment|apartamento|suite|unit|unidad|numero) "
_ADDRESS_STATE = {"virginia": "va", "v a": "va"}


def _address_words(text: str) -> str:
    # Normalize spelling and punctuation, not numbers or whole address guesses.
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold())
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.replace("#", " unit ")))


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
            r"(?:is (?:that|this|it) (?:right|correct|accurate)|(?:es|esta) (?:correct[oa]|bien)|correct[oa]|correct|right))",
            _address_words(question),
        )
        is not None
    )


def _confirmed_address(messages: Sequence[object], args: Mapping[str, object]) -> bool:
    exchange = _latest_readback_exchange(messages)
    if exchange is None:
        return False
    question, answer = exchange
    # Match the entire reply so an address-specific yes cannot hide a correction.
    return bool(
        (
            _READBACK_ASSENT.fullmatch(answer)
            or re.fullmatch(
                r"(?:yes )?(?:that is|that's|it is|it's) my (?:mailing )?address|"
                r"(?:sí |si )?(?:(?:esa|esta) )?es mi dirección(?: postal)?",
                answer,
            )
        )
        and _address_read_back(question, args)
    )


_BENEFITS = r"(?:medicaid|ssi|tanf)(?:[ ,]+(?:(?:and|or|y|o) )?(?:medicaid|ssi|tanf))*"


def _benefits_answer(value: object, answer: str) -> bool:
    if type(value) is not bool:
        return False
    positive = rf"(?:yes|s[ií])(?:[, ]+(?:i do|i (?:receive|get|have) {_BENEFITS}|(?:recibo|tengo) {_BENEFITS}))?|(?:i (?:receive|get|have)|recibo|tengo) {_BENEFITS}"
    negative = rf"(?:no)(?:[, ]+(?:i (?:don['’]t|do not)(?: (?:receive|get|have) (?:{_BENEFITS}|(?:any of )?(?:those|them)|any benefits))?|(?:no )?(?:recibo|tengo) (?:{_BENEFITS}|ningun[oa]?(?: de (?:esos|ellos))?)))?"
    return (
        re.fullmatch(
            rf"(?:{positive if value else negative})[.! ]*", answer, re.IGNORECASE
        )
        is not None
    )


def final_answer_error(
    name: str, arguments: Mapping[str, object], messages: Sequence[object], answer: str
) -> str | None:
    """Reject plausible-looking final arguments not supported by the transcript."""
    if name in READBACK_TOOLS:
        field = name.removeprefix("record_")
        if not arguments.get(field) and not _REFUSAL.fullmatch(answer):
            return "No explicit refusal or confirmed value"
        return readback_error(name, arguments, messages)
    if name == "record_name" and not _name_read_back(
        confirmed_readback_question(messages), arguments
    ):
        return "Submitted name did not match a confirmed readback"
    if name == "record_phone_type" and not _phone_type_answer(
        arguments.get("phone_type"), answer
    ):
        return "No unambiguous matching phone type"
    if name == "record_assets_receives_benefits" and not _benefits_answer(
        arguments.get("receives_benefits"), answer
    ):
        return "Expected an explicit yes or no"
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
