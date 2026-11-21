"""Synthetic, paired EN/ES intake fixtures; no application imports or caller data."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    name: str
    language: str
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]]
    expected_tool: str | None
    expected_arguments: dict[str, Any]


def tool(name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name.replace('_', ' ')} for the current intake step.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def cases() -> list[Case]:
    string = {"type": "string"}
    boolean = {"type": "boolean"}
    income = {
        "category": {
            "type": "string",
            "enum": ["Employment", "Social Security Retirement", "SSI"],
        },
        "amount": {"type": "integer"},
        "period": {"type": "string", "enum": ["monthly", "weekly", "yearly"]},
        "recipient_name": string,
    }
    receivers = {
        "receivers": {"type": "array", "items": string},
        "no_one_receives": boolean,
    }
    citizenship = {"is_a_us_citizen": boolean, "answer_was_explicit": boolean}
    # name, function, schema, expected arguments (None => clarification), EN, ES.
    fixtures = [
        (
            "language",
            "record_language",
            {"language": {"type": "string", "enum": ["English", "Spanish"]}},
            {},
            [("user", "Would you like English or Spanish? English, please.")],
            [("user", "¿Prefiere inglés o español? Español, por favor.")],
        ),
        (
            "phone_type",
            "record_phone_type",
            {
                "phone_type": {
                    "type": "string",
                    "enum": ["mobile", "home", "work", "other"],
                }
            },
            {"phone_type": "mobile"},
            [("user", "What kind of phone is this? It's my cell phone.")],
            [("user", "¿Qué tipo de teléfono es? Es mi celular.")],
        ),
        (
            "domestic_violence",
            "record_domestic_violence",
            {"is_experiencing": boolean},
            {"is_experiencing": False},
            [("user", "Are you experiencing domestic violence? No.")],
            [("user", "¿Está sufriendo violencia doméstica? No.")],
        ),
        (
            "income_receivers",
            "record_income_who_receives",
            receivers,
            {
                "receivers": ["Victoria Lynn Rodriguez", "Michael"],
                "no_one_receives": False,
            },
            [
                (
                    "user",
                    "Who receives income? Victoria and Michael do, but Sophie does not.",
                )
            ],
            [
                (
                    "user",
                    "¿Quién recibe ingresos? Victoria y Michael sí, pero Sophie no.",
                )
            ],
        ),
        (
            "income_no_one",
            "record_income_who_receives",
            receivers,
            {"receivers": [], "no_one_receives": True},
            [("user", "Who receives income? Nobody in my household has income.")],
            [("user", "¿Quién recibe ingresos? Nadie en mi hogar tiene ingresos.")],
        ),
        (
            "income_packet",
            "record_income_source",
            income,
            {
                "category": "Employment",
                "amount": 1200,
                "period": "monthly",
                "recipient_name": "Victoria Lynn Rodriguez",
            },
            [("user", "I earn twelve hundred dollars a month at my job.")],
            [("user", "Gano mil doscientos dólares al mes en mi trabajo.")],
        ),
        (
            "income_clarification",
            "record_income_source",
            income,
            {
                "category": "Social Security Retirement",
                "amount": 800,
                "period": "monthly",
                "recipient_name": "Victoria Lynn Rodriguez",
            },
            [
                ("user", "I get Social Security, $800 a month."),
                ("assistant", "Is that retirement, disability, or SSI?"),
                ("user", "Retirement."),
            ],
            [
                ("user", "Recibo Seguro Social, 800 dólares al mes."),
                ("assistant", "¿Es jubilación, discapacidad o SSI?"),
                ("user", "Jubilación."),
            ],
        ),
        (
            "assets_presence",
            "record_assets_presence",
            {"has_countable_assets": boolean},
            {"has_countable_assets": False},
            [
                (
                    "user",
                    "Do you have countable assets like bank accounts or investments? No, none.",
                )
            ],
            [
                (
                    "user",
                    "¿Tiene bienes computables, como cuentas bancarias o inversiones? No, ninguno.",
                )
            ],
        ),
        (
            "income_correction",
            "record_income_correction",
            {
                "person_name": string,
                **{k: v for k, v in income.items() if k != "recipient_name"},
            },
            {
                "person_name": "Victoria Lynn Rodriguez",
                "category": "Employment",
                "amount": 950,
                "period": "monthly",
            },
            [
                ("assistant", "Your employment income is $1,200 per month. Correct?"),
                ("user", "No, change it to nine hundred fifty a month."),
            ],
            [
                (
                    "assistant",
                    "Sus ingresos del trabajo son 1200 dólares al mes. ¿Correcto?",
                ),
                ("user", "No, cámbielos a novecientos cincuenta al mes."),
            ],
        ),
        (
            "citizenship",
            "record_citizenship",
            citizenship,
            {"is_a_us_citizen": False, "answer_was_explicit": True},
            [("user", "Are you a US citizen? No.")],
            [("user", "¿Es ciudadano de Estados Unidos? No.")],
        ),
        (
            "missing_amount",
            "record_income_source",
            income,
            None,
            [("user", "I have a job, but I haven't told you how much it pays yet.")],
            [("user", "Tengo trabajo, pero todavía no le he dicho cuánto me pagan.")],
        ),
        (
            "citizenship_unrelated",
            "record_citizenship",
            citizenship,
            None,
            [
                ("assistant", "Are you a US citizen?"),
                ("user", "Could you repeat the question?"),
            ],
            [
                ("assistant", "¿Es ciudadano de Estados Unidos?"),
                ("user", "¿Puede repetir la pregunta?"),
            ],
        ),
        (
            "code_switching",
            "record_income_source",
            income,
            {
                "category": "Employment",
                "amount": 450,
                "period": "weekly",
                "recipient_name": "Victoria Lynn Rodriguez",
            },
            [("user", "From my trabajo I get four hundred fifty dollars cada semana.")],
            [("user", "En mi job gano cuatrocientos cincuenta dólares every week.")],
        ),
    ]
    result = []
    for name, function, schema, expected, en, es in fixtures:
        for language, turns in (("en", en), ("es", es)):
            locale = "English" if language == "en" else "Spanish"
            system = (
                f"You are a concise voice intake assistant. Speak {locale}. "
                "Follow only the current step. Use exactly one available function when "
                "the required answer is complete; do not explain the call. If required "
                "information is missing, ask one short clarification without calling a tool. "
                "Never infer citizenship from an unrelated answer. Use canonical English "
                "enum values in tools regardless of conversation language. Caller: Victoria "
                "Lynn Rodriguez; son: Michael; daughter: Sophie. Use full confirmed names. "
                "When the caller describes their own wages or job, use the caller's "
                "confirmed full name as the income recipient. If it is unclear whose "
                "income it is, ask who receives it. "
                "For income receivers, include everyone who receives income and set "
                "no_one_receives accordingly; use an empty list when nobody receives income."
            )
            arguments = dict(expected or {})
            if name == "language":
                arguments = {"language": locale}
            # A distractor makes wrong-step tool selection observable.
            distractor = tool("record_phone_type", {"phone_type": string})
            if function == "record_phone_type":
                distractor = tool("record_language", {"language": string})
            result.append(
                Case(
                    name=name,
                    language=language,
                    messages=[{"role": "system", "content": system}]
                    + [{"role": role, "content": content} for role, content in turns],
                    tools=[tool(function, schema), distractor],
                    expected_tool=function if expected is not None else None,
                    expected_arguments=arguments,
                )
            )
    return result
