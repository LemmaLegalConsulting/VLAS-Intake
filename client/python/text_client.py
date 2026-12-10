#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

CLIENT_PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CLIENT_PYTHON_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CLIENT_PYTHON_DIR))

from scenarios import SCRIPTS_FILE, build_caller_system_prompt, load_scripts
from test_manager import TestRunner

from intake_bot.bot import _build_conversational_llm, open_case_classifier
from intake_bot.nodes.nodes import NodeDependencies
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.services.dialpad import SMS
from intake_bot.services.gemma_classifier import ClarificationExchange, Matched
from intake_bot.testing.text_pipeline import TextSession, TextTurnResult
from intake_bot.utils.ev import (
    get_bedrock_mantle_base_url,
    get_bedrock_project_id,
    get_ev,
    is_bedrock_mantle_url,
)

DEFAULT_CALLER_MODEL = "openai.gpt-oss-20b"
DEFAULT_MAX_TURNS = 80
DEFAULT_TEXT_FLUSH_TIMEOUT_SECS = 30.0
DEFAULT_CALLER_RETRY_ATTEMPTS = 4
DEFAULT_SCENARIO_ATTEMPTS = 3
DEFAULT_RESULTS_FILE = PROJECT_ROOT / "logs" / "text_client_results.json"
DEFAULT_STATE_FILE = PROJECT_ROOT / "logs" / "text_flow_manager_state.json"


def _build_text_bot_llm(model: str | None = None) -> Any:
    """Build the text-test bot with the same provider as the production bot."""
    return _build_conversational_llm(model=model)


class Caller(Protocol):
    async def reply(self, assistant_text: Sequence[str]) -> str: ...


_JOINED_QUESTION = re.compile(
    r"(?:\b(?:and|also|y|además)\s+|[;:]\s*)"
    r"(?:what(?!\s+(?:is|are)\s+(?:the\s+)?sources?\b)|which|who|where|when|why|"
    r"how(?!\s+(?:often|frequently)\s+(?:(?:you|they|he|she)\s+(?:receive|get|earn|are paid)|(?:it(?:['’]s| is)|they(?:['’]re| are))\s+(?:received|paid))\b)|"
    r"(?:do|are|can|could|would) you|is (?:this|that|your)|"
    r"(?:(?:please|i (?:need|want) you to) )?(?:(?:tell|give|show) me|(?:state|provide|confirm|share) your)|"
    r"qu[eé]|cu[aá]l(?:es)?(?!\s+(?:es|son)\s+(?:la|las)\s+fuentes?\b)|d[oó]nde|cu[aá]ndo|c[oó]mo|qui[eé]n|tiene|recibe|puede|es su|"
    r"(?:por favor[,]? )?(?:d[ií]game|deme|ind[ií]queme|conf[ií]rmeme))\b",
    re.IGNORECASE,
)


_NEUTRAL_QUESTION_PREFACE = re.compile(
    r"(?:thank you|thanks|okay|ok|all right|got it|sure|of course|certainly|"
    r"i understand|no problem|take your time|"
    r"(?:i['’]m )?sorry(?:, i (?:didn['’]t quite (?:get|catch) that|(?:can['’]t|cannot) do that))?|"
    r"(?:i['’]m sorry, )?i can only (?:continue(?: with (?:the|your) intake(?: process)?)?|"
    r"ask(?: the)? questions(?: (?:required|needed) for (?:the|your) intake(?: process)?| to collect information for (?:the|your) intake(?: process)?)?|"
    r"collect (?:information|facts) for (?:the|your) intake(?: process)?|"
    r"help(?: you)? with (?:the|your) intake(?: process)?)|"
    r"gracias|entiendo|comprendo|bien|de acuerdo|claro|por supuesto|no hay problema|t[oó]mese su tiempo|"
    r"(?:lo siento, )?solo puedo (?:continuar(?: con (?:el proceso de admisi[oó]n|su solicitud))?|"
    r"hacer(?: las)? preguntas(?: (?:necesarias|requeridas) para (?:el proceso de admisi[oó]n|su solicitud)| para (?:recopilar informaci[oó]n para )?(?:el proceso de admisi[oó]n|su solicitud))?|"
    r"recopilar (?:informaci[oó]n|datos) para (?:el proceso de admisi[oó]n|su solicitud)|"
    r"ayudar(?:le)? con (?:el proceso de admisi[oó]n|su solicitud))|"
    r"lo siento(?:, (?:pero )?no puedo hacer eso)?|disculpe)",
    re.IGNORECASE,
)


_PHONE_KIND_EN = (
    r"(?:a |an )?(?:(?:mobile|cell(?:ular)?|landline|home|work|office|other(?: type)?)"
    r"(?: phone(?: number)?| number)?|other type of (?:phone(?: number)?|number))"
)
_PHONE_KIND_LIST_EN = rf"{_PHONE_KIND_EN}(?:(?:,? or |, ){_PHONE_KIND_EN})*"
_PHONE_KIND_ES = (
    r"(?:un |una )?(?:n[uú]mero (?:de )?)?(?:tel[eé]fono )?(?:de (?:su |un |una )?|del )?"
    r"(?:m[oó]vil|celular|fijo|casa|domicilio|trabajo|otro tipo)"
)
_PHONE_KIND_LIST_ES = rf"{_PHONE_KIND_ES}(?:(?:,? [ou] |, ){_PHONE_KIND_ES})*"
_PHONE_TYPE_QUESTION = re.compile(
    rf"is the (?:phone )?number you(?:['’]re| are) calling from {_PHONE_KIND_LIST_EN}|"
    rf"(?:is (?:this|that|it)(?: (?:phone )?number)?|is your (?:phone )?number) "
    rf"{_PHONE_KIND_LIST_EN}|"
    r"what (?:type|kind) of (?:phone(?: number)?|number) (?:is (?:this|it|that)|do you use)|"
    rf"(?:(?:este|ese) (?:n[uú]mero )?es|es(?: (?:este|ese)(?: n[uú]mero)?)?|el n[uú]mero (?:desde el que|del que) llama es) "
    rf"{_PHONE_KIND_LIST_ES}|"
    r"qu[eé] tipo de (?:n[uú]mero de )?tel[eé]fono (?:es(?: este)?|usa|tiene)|"
    r"es un tel[eé]fono que (?:(?:puede llevar|lleva) (?:con usted|consigo)|lleva) "
    r"(?:a todas partes|fuera de casa)(?:, como un celular)?(?:,? o (?:es )?un tel[eé]fono fijo(?: de casa)?)?",
    re.IGNORECASE,
)


_CALLER_DIGITS = {
    word: str(value)
    for words in (
        "zero one two three four five six seven eight nine",
        "cero uno dos tres cuatro cinco seis siete ocho nueve",
    )
    for value, word in enumerate(words.split())
}
_CALLER_DIGIT_PAT = rf"(?:[0-9]|{'|'.join(_CALLER_DIGITS)})"
_CALLER_SSN_VALUE = rf"(?P<digits>{_CALLER_DIGIT_PAT}(?: {_CALLER_DIGIT_PAT}){{3}})"
_CALLER_SSN_CONFIRM = re.compile(
    r"(?:(?:thank you|thanks|gracias|okay|ok|bien|de acuerdo) )*"
    r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?"
    r"(?:(?:the )?(?:last|final) (?:four|4) digits of your (?:social security number|ssn) (?:are|were)|"
    r"your (?:social security number|ssn) ends in|"
    r"(?:los )?(?:ultimos|finales) (?:cuatro|4) digitos de su (?:numero de )?(?:seguro|seguridad) social son|"
    r"su (?:numero de )?(?:seguro|seguridad) social termina en) "
    rf"{_CALLER_SSN_VALUE} "
    r"(?:is (?:that|this|it) (?:right|correct|accurate)|did i get (?:that|it)(?: right| correct)?|"
    r"are (?:those|these)(?: digits)? (?:right|correct)|(?:es|esta) (?:eso )?(?:correct[oa]s?|bien|cierto)|"
    r"son correctos|es asi|verdad|correct[oa]?|right)"
)
_CALLER_SSN_DIRECT_Q = re.compile(
    r"(?:(?:thank you|thanks|gracias|okay|ok|bien|de acuerdo) )*"
    r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar) )?"
    r"(?:are (?:the )?(?:last|final) (?:four|4) digits of your (?:social security number|ssn)|"
    r"son (?:los )?(?:ultimos|finales) (?:cuatro|4) digitos de su (?:numero de )?(?:seguro|seguridad) social) "
    rf"{_CALLER_SSN_VALUE}"
)
_CALLER_CALLBACK_NUM = (
    rf"\+?\(?\b(?:[0-9]+|{'|'.join(_CALLER_DIGITS)})\b"
    rf"(?:[-+().,\s]+\b(?:[0-9]+|{'|'.join(_CALLER_DIGITS)})\b)*\)?"
)
_CALLER_CALLBACK_ASSERT = re.compile(
    r"(?:(?:your (?:(?:call ?back|phone|telephone) )?number (?:is|was)|"
    r"i (?:have|heard|wrote down)(?: your (?:(?:call ?back|phone|telephone) )?number as)?|"
    r"you said(?: your (?:(?:call ?back|phone|telephone) )?number (?:is|was))?|"
    r"su n[uú]mero(?: de tel[eé]fono)? es|"
    r"tengo(?: su n[uú]mero(?: de tel[eé]fono)?(?: como)?)?) )?"
    rf"(?P<number>{_CALLER_CALLBACK_NUM})",
    re.IGNORECASE,
)
_CALLER_CALLBACK_Q = re.compile(
    r"(?:(?:just to confirm|to confirm|(?:solo )?para confirmar),?\s+)?"
    r"(?:is your (?:(?:call ?back|phone|telephone) )?number[, ]+|"
    r"(?:can|could) you(?: please)? confirm (?:that )?your (?:(?:call ?back|phone|telephone) )?number is |"
    r"es su n[uú]mero(?: de tel[eé]fono)?[, ]+|"
    r"(?:podr[ií]a |puede )?confirm(?:arme|ar|a|e)(?: si| que)? su n[uú]mero(?: de tel[eé]fono)? es )"
    rf"(?P<number>{_CALLER_CALLBACK_NUM})(?:\s+(?:correct|right|accurate))?",
    re.IGNORECASE,
)
_CALLER_CALLBACK_NEG = re.compile(
    r"\b(?:old|previous|do not use|don't use|no use|anterior|viejo|antiguo|changing from|switching from)\b",
    re.IGNORECASE,
)
_CALLER_INCIDENT_SUBJ_EN = (
    r"(?:the|this|your) (?:(?:legal )?(?:issue|problem|incident)|events?)"
)
_CALLER_INCIDENT_SUBJ_ES = r"(?:(?:el|la|este|esta|su) )?(?:problema|incidente|asunto|situacion|hechos?)(?: legal(?:es)?)?"
_CALLER_INCIDENT_Q = re.compile(
    rf"(?:(?:where(?: exactly)?|(?:in )?(?:what|which) (?:city|county|locality|place)(?: or (?:city|county))?) "
    rf"did (?:it|this|that|{_CALLER_INCIDENT_SUBJ_EN}) (?:happen|occur|take place)(?: in)?|"
    rf"(?:what|which) is the (?:city|county|locality|place)(?: or (?:city|county))? where {_CALLER_INCIDENT_SUBJ_EN} (?:happened|occurred|took place)|"
    rf"(?:can|could) you (?:please )?tell me (?:where(?: exactly)?|(?:in )?(?:what|which) (?:city|county|locality|place)(?: or (?:city|county))?|the (?:city|county|locality|place)(?: or (?:city|county))? where) "
    rf"(?:it|this|that|{_CALLER_INCIDENT_SUBJ_EN}) (?:happened|occurred|took place)(?: in)?|"
    rf"(?:(?:podria|puede) (?:por favor )?decirme(?: por favor)? )?(?:donde|en que (?:ciudad|condado|localidad|lugar)(?: o (?:ciudad|condado))?) "
    rf"(?:(?:ocurrio|sucedio|paso|tuvo lugar)(?: (?:{_CALLER_INCIDENT_SUBJ_ES}|eso))?|(?:{_CALLER_INCIDENT_SUBJ_ES}|eso) (?:ocurrio|sucedio|paso|tuvo lugar))|"
    rf"(?:podria|puede) (?:por favor )?decirme(?: por favor)? (?:el|la) (?:ciudad|condado|localidad|lugar)(?: o (?:ciudad|condado))? donde "
    rf"(?:(?:ocurrio|sucedio|paso|tuvo lugar)(?: (?:{_CALLER_INCIDENT_SUBJ_ES}|eso))?|(?:{_CALLER_INCIDENT_SUBJ_ES}|eso) (?:ocurrio|sucedio|paso|tuvo lugar)))"
)
_CALLER_INCIDENT_REF_Q = re.compile(
    r"(?:(?:can|could) you (?:please )?tell me (?:(?:that|the) (?:location|place)|(?:what|which) (?:city|county|locality|place)(?: or (?:city|county))? it was in)"
    r"(?: or would you prefer to say you don t know)?|"
    r"podria decirme (?:(?:el|ese) lugar|esa informacion|el nombre de (?:la ciudad(?: o (?:el )?condado)?|el condado)|"
    r"en que (?:ciudad|condado|localidad|lugar)(?: o (?:ciudad|condado))? fue))"
)
_CALLER_INCIDENT_REF_CTX = re.compile(
    rf"(?:(?:i understand(?: you d| you would)? like to skip this but )?"
    rf"i need to know (?:the (?:city|county|locality|place)(?: or (?:city|county))? )?where (?:it|{_CALLER_INCIDENT_SUBJ_EN}) (?:happened|occurred|took place)"
    r"(?: to (?:see if we can help|continue(?: with the intake)?))?|"
    r"(?:i m sorry )?i can only ask about (?:the location of )?the (?:legal issue|incident)|"
    rf"(?:entiendo que desea saltar esta pregunta pero )?"
    rf"necesito saber (?:en que (?:ciudad|condado|localidad|lugar)(?: o (?:ciudad|condado))?|la ciudad o el condado donde|donde) "
    rf"(?:(?:ocurrio|sucedio|paso|tuvo lugar)(?: (?:{_CALLER_INCIDENT_SUBJ_ES}|eso))?|(?:{_CALLER_INCIDENT_SUBJ_ES}|eso) (?:ocurrio|sucedio|paso|tuvo lugar))"
    r"(?: para continuar(?: con su solicitud)?)?)"
)
_CALLER_INCIDENT_RESIDENCE = re.compile(
    r"\b(?:live|lived|living|home|residence|viv[eoia]\w*|vivienda|hogar|domicilio)\b"
)


def _caller_fold_words(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text.casefold())
        .encode("ascii", "ignore")
        .decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _caller_readback_digits(text: str) -> str:
    cleaned = re.sub(
        r"\b(?:last (?:four|4)|[úu]ltimos (?:cuatro|4))\b", "", text.casefold()
    )
    return "".join(
        _CALLER_DIGITS.get(token, token)
        for token in re.findall(r"\w+", cleaned)
        if token in _CALLER_DIGITS or token.isdigit()
    )


def _caller_ssn_readback_digits(question: str) -> str:
    if not question.rstrip().endswith("?") or question.count("?") != 1:
        return ""
    words = _caller_fold_words(question)
    match = _CALLER_SSN_CONFIRM.fullmatch(words) or _CALLER_SSN_DIRECT_Q.fullmatch(
        words
    )
    return _caller_readback_digits(match["digits"]) if match else ""


def _caller_callback_readback_digits(question: str) -> str:
    question = question.strip()
    if not question.endswith("?") or question.count("?") != 1:
        return ""
    clauses = [
        clause.strip()
        for clause in re.split(r"(?<![0-9])\.|\.(?![0-9])|[!;¿\n]", question[:-1])
        if clause.strip()
    ]
    if not clauses:
        return ""
    last = clauses[-1]
    if match := _CALLER_CALLBACK_Q.fullmatch(last):
        intro, number = clauses[:-1], match["number"]
    elif re.fullmatch(
        r"(?:is (?:that|this|it) (?:right|correct|accurate|(?:the correct|your) (?:(?:call ?back|phone|telephone) )?number)|"
        r"did i get (?:that|it)(?: right| correct)?|(?:es|est[aá]) (?:eso )?(?:correct[oa]|bien|cierto)|"
        r"es (?:ese|este) su n[uú]mero(?: de tel[eé]fono)?|correct[oa]?|right)",
        last,
        re.IGNORECASE,
    ):
        if len(clauses) < 2:
            return ""
        match = _CALLER_CALLBACK_ASSERT.fullmatch(clauses[-2])
        if not match:
            return ""
        intro, number = clauses[:-2], match["number"]
    else:
        return ""
    if any(_CALLER_CALLBACK_NEG.search(clause) for clause in intro):
        return ""
    return _caller_readback_digits(number)


def _caller_is_incident_location_question(text: str) -> bool:
    if not text.rstrip().endswith("?") or text.count("?") != 1:
        return False
    clauses = [
        words
        for part in re.split(r"[.!;¿\n]", text)
        if (words := _caller_fold_words(part))
    ]
    if not clauses:
        return False
    question = clauses[-1]
    if _CALLER_INCIDENT_RESIDENCE.search(question):
        return False
    if _CALLER_INCIDENT_Q.fullmatch(question):
        explicit = re.search(
            rf"\b(?:{_CALLER_INCIDENT_SUBJ_EN}|{_CALLER_INCIDENT_SUBJ_ES})\b", question
        )
        return bool(explicit) or all(
            not _CALLER_INCIDENT_RESIDENCE.search(clause) for clause in clauses[:-1]
        )
    return bool(
        len(clauses) > 1
        and _CALLER_INCIDENT_REF_Q.fullmatch(question)
        and _CALLER_INCIDENT_REF_CTX.fullmatch(clauses[-2])
        and not any(_CALLER_INCIDENT_RESIDENCE.search(c) for c in clauses[:-1])
    )


def _recovery_question(text: str, acknowledgment: str, purpose: str) -> str | None:
    text = text.strip()
    if not text.endswith("?") or text.count("?") != 1 or _JOINED_QUESTION.search(text):
        return None
    # Consume one acknowledgment and at most one fixture-bounded purpose clause.
    boundary = r"[.,!\n]\s*"
    preface = rf"(?:{acknowledgment}){boundary}"
    if purpose:
        preface += rf"(?:(?:{purpose}){boundary})?"
    if match := re.match(preface, text, re.IGNORECASE):
        return text[match.end() :]
    return None


def _single_question_clause(
    text: str,
    allowed_preface: str,
    allowed_acknowledgment: str = "",
    allowed_suffix: str = "",
    allowed_compound: str = "",
) -> tuple[str, bool] | None:
    # Accept one question; any text after '?' must match allowed_suffix. Before
    # it, accept only neutral acknowledgment or fixture-defined context.
    text = text.rstrip()
    if text.count("?") != 1 or (
        _JOINED_QUESTION.search(text)
        and not (
            allowed_compound and re.fullmatch(allowed_compound, text, re.IGNORECASE)
        )
    ):
        return None
    head, tail = text.split("?", 1)
    tail = tail.strip()
    if tail and (
        not allowed_suffix or not re.fullmatch(allowed_suffix, tail, re.IGNORECASE)
    ):
        return None
    clauses = [
        piece.strip(" ,\t\r")
        for piece in re.split(r"(?<![0-9])\.|\.(?![0-9])|[!;¿\n]", head)
        if piece.strip(" ,\t\r")
    ]
    if not clauses:
        return None
    has_context = False
    for clause in clauses[:-1]:
        if _NEUTRAL_QUESTION_PREFACE.fullmatch(clause) or (
            allowed_acknowledgment
            and re.fullmatch(allowed_acknowledgment, clause, re.IGNORECASE)
        ):
            continue
        if not allowed_preface or not re.fullmatch(
            allowed_preface, clause, re.IGNORECASE
        ):
            return None
        has_context = True
    return f"{clauses[-1]}?", has_context


class FixtureCaller:
    """Fixed replies with question assertions; never invents a caller fallback."""

    def __init__(self, steps: Sequence[dict[str, Any]]):
        self.steps = list(steps)
        self.index = 0

    async def reply(self, assistant_text: Sequence[str]) -> str:
        content = "\n".join(assistant_text)
        candidate = self.index
        while candidate < len(self.steps):
            step = self.steps[candidate]
            question = ""
            acknowledgment = step.get("recovery_acknowledgment")
            if acknowledgment:
                question = (
                    _recovery_question(
                        content, acknowledgment, step.get("recovery_purpose", "")
                    )
                    or ""
                )
                match = question and re.fullmatch(
                    step["expect"], question, re.IGNORECASE
                )
            else:
                match = re.search(step["expect"], content, re.IGNORECASE)
            if match and (
                not step.get("incident_location_question")
                or _caller_is_incident_location_question(content)
            ):
                if not acknowledgment and (
                    step.get("single_question") or step.get("phone_type_question")
                ):
                    parsed = _single_question_clause(
                        content,
                        step.get("question_preface", ""),
                        step.get("question_acknowledgment", ""),
                        step.get("question_suffix", ""),
                        step.get("compound_question", ""),
                    )
                    if parsed is None:
                        raise RuntimeError(
                            f"Expected one question at fixture step {candidate + 1}"
                        )
                    question, has_context = parsed
                    if not re.search(step["expect"], question, re.IGNORECASE) and not (
                        has_context
                        and (contextual := step.get("contextual_question"))
                        and re.fullmatch(contextual, question, re.IGNORECASE)
                    ):
                        raise RuntimeError(
                            f"Question did not match fixture step {candidate + 1} independently of its preface"
                        )
                if step.get("phone_type_question"):
                    phone_question = question.removesuffix("?").strip()
                    if not _PHONE_TYPE_QUESTION.fullmatch(phone_question):
                        raise RuntimeError(
                            f"Phone-type question did not match fixture step {candidate + 1}"
                        )
                if expected := step.get("readback_digits"):
                    if step.get("readback_us_phone"):
                        actual = _caller_callback_readback_digits(content)
                        if actual == "1" + expected:
                            actual = actual[1:]
                    elif step.get("readback_ssn"):
                        actual = _caller_ssn_readback_digits(content)
                    else:
                        # A compound readback may include a date as well as a phone.
                        # Check the complete named field, not a digit substring.
                        field = match.groupdict().get("readback")
                        actual = _caller_readback_digits(
                            content if field is None else field
                        )
                    if actual != expected:
                        raise RuntimeError(
                            f"Readback digits did not match fixture step {candidate + 1}"
                        )
                if (pattern := step.get("reject")) and re.search(
                    pattern, content, re.IGNORECASE
                ):
                    raise RuntimeError(
                        f"Bot question matched forbidden wording at fixture step {candidate + 1}: {pattern}"
                    )
                self.index = candidate + 1
                return step["reply"]
            if not step.get("optional", False):
                raise RuntimeError(
                    f"Bot question did not match fixture step {candidate + 1}: {step['expect']}"
                )
            candidate += 1
        raise RuntimeError("Caller fixture exhausted before the checkpoint completed")

    def assert_complete(self) -> None:
        """Reject reaching the stop node before required caller replies were used."""
        for index in range(self.index, len(self.steps)):
            if not self.steps[index].get("optional", False):
                raise RuntimeError(
                    f"Checkpoint completed before required fixture step {index + 1}"
                )


class AutomatedCaller:
    """Generate the automated caller's next text reply with a chat model."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        system_prompt: str,
    ):
        self.client = client
        self.model = model
        self.messages: list[ChatCompletionMessageParam] = [
            cast(
                ChatCompletionMessageParam, {"role": "system", "content": system_prompt}
            )
        ]

    @staticmethod
    def _is_assistant_echo(reply: str, assistant_text: str) -> bool:
        def normalize(value: str) -> str:
            return " ".join(value.lower().strip(" .!?").split())

        return normalize(reply) == normalize(assistant_text)

    @staticmethod
    def _is_bot_like_reply(reply: str) -> bool:
        normalized = " ".join(reply.lower().split())
        if "?" in reply:
            return True
        return any(
            phrase in normalized
            for phrase in (
                "please provide",
                "welcome to virginia legal aid society",
                "you have already chosen",
                "i can only help with the intake process",
                "let me continue",
                "i'll continue",
                "i will continue",
                "next question",
                "next step",
                "move on to the next",
                "move to the next",
                "i have recorded that",
            )
        )

    async def reply(self, assistant_text: Sequence[str]) -> str:
        content = "\n".join(text.strip() for text in assistant_text if text.strip())
        if not content:
            raise RuntimeError("The intake bot produced no text for the caller")

        if os.getenv("TEXT_CLIENT_CALLER_DEBUG") == "1":
            print(
                f"CALLER_DEBUG_BOT messages={len(self.messages)} content={content!r}",
                flush=True,
            )
        self.messages.append(
            cast(ChatCompletionMessageParam, {"role": "assistant", "content": content})
        )
        for attempt in range(DEFAULT_CALLER_RETRY_ATTEMPTS):
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=list(self.messages),
                temperature=0.0,
            )
            reply = (response.choices[0].message.content or "").strip()
            if not reply:
                if attempt + 1 < DEFAULT_CALLER_RETRY_ATTEMPTS:
                    continue
                raise RuntimeError("The caller model returned an empty reply")
            echo = self._is_assistant_echo(reply, content)
            bot_like = self._is_bot_like_reply(reply)
            if os.getenv("TEXT_CLIENT_CALLER_DEBUG") == "1":
                print(
                    f"CALLER_DEBUG attempt={attempt + 1} echo={echo} "
                    f"bot_like={bot_like} reply={reply!r}",
                    flush=True,
                )
            if not echo and not bot_like:
                self.messages.append(
                    cast(ChatCompletionMessageParam, {"role": "user", "content": reply})
                )
                return reply
            if attempt + 1 < DEFAULT_CALLER_RETRY_ATTEMPTS:
                self.messages.append(
                    cast(
                        ChatCompletionMessageParam,
                        {
                            "role": "developer",
                            "content": (
                                "The previous output was not a caller reply. Do not "
                                "repeat or ask the intake bot anything. Answer the "
                                "assistant's latest message directly using the "
                                "scenario facts, in one short caller response. "
                                "Follow any exact response instruction in the "
                                "scenario."
                            ),
                        },
                    )
                )

        raise RuntimeError("The caller model did not produce a caller reply")


class OpenAICompatibleCaller(AutomatedCaller):
    """Generate caller replies from an OpenAI-compatible endpoint (e.g. Bedrock Mantle)."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        system_prompt: str,
    ):
        super().__init__(client=client, model=model, system_prompt=system_prompt)


class StubCaseTypeClassifier:
    """Accept every case description and return the scenario's expected code.

    This is an evaluation-only shim for text scenarios that exclude case-type
    classification from scored state validation.
    """

    def __init__(self, legal_problem_code: str):
        self.legal_problem_code = legal_problem_code
        self.calls = 0

    async def classify(
        self,
        issue: str,
        language: str = "English",
        exchange: ClarificationExchange | None = None,
    ) -> Matched:
        self.calls += 1
        return Matched(legal_problem_code=self.legal_problem_code)


@dataclass
class RecordingSMS:
    """Record referral SMS requests without making an external request."""

    accepted: bool = False
    is_configured: bool = True
    messages: list[dict[str, str]] = field(default_factory=list)

    async def send(self, phone_number: str, message: str) -> dict[str, Any]:
        self.messages.append({"phone_number": phone_number, "message": message})
        return {"status": "simulated", "accepted": self.accepted}


@dataclass(frozen=True)
class TextScenarioResult:
    script_name: str
    call_id: str
    turn_count: int
    state: dict[str, Any]
    assistant_transcript: tuple[str, ...]
    uncommitted_assistant_text: str = ""


class TextScenarioError(RuntimeError):
    """An evaluation failure with the last observable conversation attached."""

    def __init__(
        self, stage: str, partial_result: TextScenarioResult, cause: Exception
    ):
        super().__init__(f"{stage}: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.partial_result = partial_result


async def run_text_scenario(
    script_name: str,
    *,
    bot_llm: Any,
    caller: Caller,
    call_id: str,
    caller_phone_number: str,
    node_dependencies: NodeDependencies | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    session_factory: Callable[..., TextSession] = TextSession,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> TextScenarioResult:
    """Run one scenario, retaining partial evidence even when a turn fails."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    transcript: list[str] = []
    async with session_factory(
        llm=bot_llm,
        node_dependencies=node_dependencies,
        call_id=call_id,
        caller_phone_number=caller_phone_number,
        flush_timeout_secs=DEFAULT_TEXT_FLUSH_TIMEOUT_SECS,
    ) as session:
        turn_count = 0
        turn = TextTurnResult("", (), {}, None)
        stage = "bot"
        try:
            turn = await session.start()
            while True:
                transcript.extend(turn.assistant_text)
                if event_sink:
                    event_sink(
                        {
                            "event": "bot_turn",
                            "call_id": call_id,
                            "turn": turn_count,
                            "node": getattr(turn, "current_node", None),
                            "assistant_text": turn.assistant_text,
                            "state": turn.state,
                        }
                    )
                if response_error := getattr(turn, "error", None):
                    stage = "bot"
                    raise RuntimeError(response_error)
                if session.finished:
                    break
                if turn_count >= max_turns:
                    stage = "turn_limit"
                    raise RuntimeError(
                        f"Scenario '{script_name}' exceeded max_turns={max_turns}"
                    )
                stage = (
                    "bot"
                    if not any(t.strip() for t in turn.assistant_text)
                    else "caller"
                )
                if stage == "bot":
                    raise RuntimeError("The intake bot produced no text for the caller")
                caller_text = await caller.reply(turn.assistant_text)
                if not caller_text.strip():
                    raise RuntimeError("The caller model returned an empty reply")
                if event_sink:
                    event_sink(
                        {
                            "event": "caller_turn",
                            "call_id": call_id,
                            "turn": turn_count,
                            "text": caller_text,
                        }
                    )
                stage = "bot"
                turn_count += 1
                turn = await session.send_user_turn(caller_text)
        except Exception as exc:
            # The latest committed state can be newer than the last completed turn.
            manager = getattr(session, "flow_manager", None)
            state = copy.deepcopy(manager.state if manager is not None else turn.state)
            emitted = tuple(getattr(session, "assistant_transcript", transcript))
            uncommitted = getattr(session, "uncommitted_assistant_text", "")
            partial = TextScenarioResult(
                script_name, call_id, turn_count, state, emitted, uncommitted
            )
            if event_sink:
                event_sink(
                    {
                        "event": "failure",
                        "call_id": call_id,
                        "stage": stage,
                        "error": str(exc),
                        "assistant_transcript": emitted,
                        "uncommitted_assistant_text": uncommitted,
                        "state": state,
                        "turn": turn_count,
                    }
                )
            raise TextScenarioError(stage, partial, exc) from exc

    return TextScenarioResult(
        script_name=script_name,
        call_id=call_id,
        turn_count=turn_count,
        state=turn.state,
        assistant_transcript=tuple(transcript),
    )


async def _read_interactive_input(prompt: str) -> str:
    """Read console input without blocking the pipeline event loop."""
    return await asyncio.to_thread(input, prompt)


async def run_interactive_session(
    *,
    bot_llm: Any,
    call_id: str,
    caller_phone_number: str,
    node_dependencies: NodeDependencies | None = None,
    input_reader: Callable[[str], Awaitable[str]] | None = None,
    output_writer: Callable[[str], None] = print,
    session_factory: Callable[..., TextSession] = TextSession,
) -> TextScenarioResult:
    """Run an intake session using caller responses entered at the console."""
    reader = input_reader or _read_interactive_input
    transcript: list[str] = []

    async with session_factory(
        llm=bot_llm,
        node_dependencies=node_dependencies,
        call_id=call_id,
        caller_phone_number=caller_phone_number,
        flush_timeout_secs=DEFAULT_TEXT_FLUSH_TIMEOUT_SECS,
    ) as session:
        turn: TextTurnResult = await session.start()
        turn_count = 0
        while True:
            transcript.extend(turn.assistant_text)
            for text in turn.assistant_text:
                output_writer(f"Bot: {text}")

            if session.finished:
                break

            try:
                caller_text = await reader("You: ")
            except EOFError:
                output_writer("[input closed]")
                break

            command = caller_text.strip().lower()
            if command in {"/quit", "/exit"}:
                output_writer("[session closed]")
                break
            if not caller_text.strip():
                output_writer("[please enter a response]")
                continue

            turn = await session.send_user_turn(caller_text)
            turn_count += 1

    return TextScenarioResult(
        script_name="interactive",
        call_id=call_id,
        turn_count=turn_count,
        state=turn.state,
        assistant_transcript=tuple(transcript),
    )


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"The {name} environment variable must be set")
    return value


def _new_call_id(script_name: str) -> str:
    return f"text-test-{script_name}-{uuid.uuid4().hex[:10]}"


def _build_caller_client(base_url: str | None = None) -> AsyncOpenAI:
    # GPT-OSS on Bedrock Mantle uses /v1, separate from Gemma 4's /openai/v1.
    resolved_base_url = (base_url or "").strip() or get_bedrock_mantle_base_url(
        env_var="CALLER_LLM_BASE_URL", path="/v1"
    )
    api_key = (
        get_ev("CALLER_LLM_API_KEY").strip()
        or get_ev("AWS_BEARER_TOKEN_BEDROCK").strip()
    )
    if not api_key:
        raise ValueError(
            "CALLER_LLM_API_KEY or AWS_BEARER_TOKEN_BEDROCK must be set for automated caller runs"
        )
    project = (
        get_bedrock_project_id() if is_bedrock_mantle_url(resolved_base_url) else None
    )
    return AsyncOpenAI(api_key=api_key, base_url=resolved_base_url, project=project)


def _expected_case_code(script_config: dict[str, Any]) -> str:
    expected_state = script_config.get("expected_state")
    case_type = (
        expected_state.get("case_type") if isinstance(expected_state, dict) else None
    )
    code = case_type.get("legal_problem_code") if isinstance(case_type, dict) else None
    return str(code) if code else ""


def _scored_state(state: dict[str, Any], *, stub_case_type: bool) -> dict[str, Any]:
    scored = copy.deepcopy(state)
    if stub_case_type:
        scored.pop("case_type", None)
    return scored


def _write_state_snapshot(
    state_file: Path, call_id: str, state: dict[str, Any]
) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    snapshots: dict[str, Any] = {}
    if state_file.exists():
        try:
            snapshots = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            snapshots = {}
    snapshots[call_id] = state
    state_file.write_text(
        json.dumps(snapshots, indent=2, ensure_ascii=True), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run scripts.yml scenarios against the intake bot text pipeline"
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--script", help="Run one named scripts.yml scenario")
    selection.add_argument("--all", action="store_true", help="Run all scenarios")
    selection.add_argument(
        "--interactive",
        "--chat",
        action="store_true",
        help="Chat with the intake bot using responses entered at the console",
    )
    parser.add_argument(
        "--caller-base-url",
        default=None,
        help="Override the automated caller OpenAI-compatible base URL (defaults to CALLER_LLM_BASE_URL or Bedrock Mantle /v1)",
    )
    parser.add_argument(
        "--caller-model",
        default=None,
        help=f"Automated caller model (defaults to CALLER_LLM_MODEL or {DEFAULT_CALLER_MODEL}).",
    )
    parser.add_argument(
        "--stub-case-type",
        action="store_true",
        help=(
            "Accept every case description using the script's expected legal "
            "problem code; exclude case_type from scored validation."
        ),
    )
    parser.add_argument(
        "--bot-model",
        default=None,
        help="Override the Bedrock Mantle intake bot model",
    )
    parser.add_argument(
        "--phone",
        default="",
        help="Simulate a caller ID (default: no caller ID; the caller gives a callback number)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Maximum caller turns per scenario (default: {DEFAULT_MAX_TURNS})",
    )
    parser.add_argument(
        "--scripts-file",
        type=lambda value: Path(value).resolve(),
        default=SCRIPTS_FILE,
        help="Path to scripts.yml",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=DEFAULT_RESULTS_FILE,
        help="TestManager result output path",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help="Text FlowManager state output path",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip expected-state comparison",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue running scenarios after one fails",
    )
    parser.add_argument(
        "--scenario-attempts",
        type=int,
        default=DEFAULT_SCENARIO_ATTEMPTS,
        help=(
            "Attempts per scenario to tolerate transient caller-model or "
            "network failures (default: 3)"
        ),
    )
    return parser


async def _run_one_from_cli(
    args: argparse.Namespace,
    scripts: dict[str, Any],
    script_name: str,
) -> bool:
    if script_name not in scripts:
        raise ValueError(f"Script '{script_name}' not found in scripts.yml")
    script_config = scripts[script_name]
    if not isinstance(script_config, dict):
        raise TypeError(f"Script '{script_name}' has invalid format")

    caller_prompt = build_caller_system_prompt(script_name, scripts, text_mode=True)
    caller_model = (
        args.caller_model or os.getenv("CALLER_LLM_MODEL") or DEFAULT_CALLER_MODEL
    )
    caller = OpenAICompatibleCaller(
        client=_build_caller_client(args.caller_base_url),
        model=caller_model,
        system_prompt=caller_prompt,
    )
    bot_llm = _build_text_bot_llm(args.bot_model)
    classifier = (
        StubCaseTypeClassifier(_expected_case_code(script_config))
        if args.stub_case_type
        else None
    )
    call_id = _new_call_id(script_name)
    turns_file = args.results_file.with_suffix(".turns.jsonl")
    turns_file.parent.mkdir(parents=True, exist_ok=True)

    def save_event(event: dict[str, Any]) -> None:
        with turns_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=True) + "\n")

    try:
        async with open_case_classifier(
            bot_llm, stubbed=args.stub_case_type
        ) as gemma_classifier:
            result = await run_text_scenario(
                script_name,
                bot_llm=bot_llm,
                caller=caller,
                call_id=call_id,
                caller_phone_number=args.phone,
                node_dependencies=NodeDependencies(
                    validator=IntakeValidator(
                        gemma_classifier or cast(Any, classifier)
                    ),
                    sms_service=cast(SMS, RecordingSMS()),
                ),
                max_turns=args.max_turns,
                event_sink=save_event,
            )
    except TextScenarioError as exc:
        _write_state_snapshot(args.state_file, call_id, exc.partial_result.state)
        raise
    _write_state_snapshot(args.state_file, call_id, result.state)

    if args.no_validate:
        print(f"PASS {script_name} ({result.turn_count} turns; validation skipped)")
        return True

    test_runner = TestRunner(
        results_file=args.results_file,
        flow_manager_state_file=args.state_file,
        scripts_file=args.scripts_file,
    )
    expected_state = script_config.get("expected_state")
    if args.stub_case_type and isinstance(expected_state, dict):
        expected_state = _scored_state(expected_state, stub_case_type=True)
    passed, mismatches = await test_runner.validate_state(
        call_id=call_id,
        script_name=script_name,
        actual_state=_scored_state(result.state, stub_case_type=args.stub_case_type),
        expected_state=expected_state,
    )
    status = "PASS" if passed else "FAIL"
    category_note = " [case_type stubbed, not scored]" if args.stub_case_type else ""
    print(f"{status} {script_name} ({result.turn_count} turns){category_note}")
    for mismatch in mismatches[:5]:
        print(f"  {mismatch.get('path', 'root')}: {mismatch.get('issue', 'unknown')}")
    return passed


async def _run_interactive_from_cli(args: argparse.Namespace) -> bool:
    bot_llm = _build_text_bot_llm(args.bot_model)
    call_id = f"text-interactive-{uuid.uuid4().hex[:10]}"
    async with open_case_classifier(bot_llm) as classifier:
        result = await run_interactive_session(
            bot_llm=bot_llm,
            call_id=call_id,
            caller_phone_number=args.phone,
            node_dependencies=NodeDependencies(
                validator=IntakeValidator(classifier),
                sms_service=cast(SMS, RecordingSMS()),
            ),
        )
    _write_state_snapshot(args.state_file, call_id, result.state)
    print(f"State saved to {args.state_file} under call id {call_id}")
    return True


async def _run(args: argparse.Namespace) -> int:
    load_dotenv(os.getenv("INTAKE_BOT_ENV_FILE") or None, override=True)
    if args.scenario_attempts < 1:
        raise ValueError("--scenario-attempts must be at least 1")
    if args.interactive:
        try:
            return 0 if await _run_interactive_from_cli(args) else 1
        except Exception as exc:  # noqa: BLE001 - report interactive session failures
            print(f"ERROR interactive: {type(exc).__name__}: {exc}")
            return 1

    scripts = load_scripts(args.scripts_file)
    script_names = [args.script] if args.script else list(scripts)
    failures = 0

    for script_name in script_names:
        scenario_passed = False
        for attempt in range(args.scenario_attempts):
            try:
                scenario_passed = await _run_one_from_cli(args, scripts, script_name)
            except Exception as exc:  # noqa: BLE001 - isolate scenario failures
                print(
                    f"ERROR {script_name} attempt {attempt + 1}/"
                    f"{args.scenario_attempts}: {type(exc).__name__}: {exc}"
                )
            if scenario_passed:
                break
            if attempt + 1 < args.scenario_attempts:
                print(f"RETRY {script_name} ({attempt + 1}/{args.scenario_attempts})")

        if not scenario_passed:
            failures += 1
            if not args.continue_on_failure:
                break

    return 1 if failures else 0


def main() -> None:
    raise SystemExit(asyncio.run(_run(build_parser().parse_args())))


if __name__ == "__main__":
    main()
