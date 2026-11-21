import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest

CLIENT_PYTHON_DIR = Path(__file__).parents[1] / "client" / "python"
sys.path.insert(0, str(CLIENT_PYTHON_DIR))
try:
    from scenarios import build_caller_system_prompt, load_scripts
    from text_client import (
        AzureCaller,
        FixtureCaller,
        StubCaseTypeClassifier,
        TextScenarioError,
        TextScenarioResult,
        _build_text_bot_llm,
        _scenario_phone_number,
        _scored_state,
        build_parser,
        run_interactive_session,
        run_text_scenario,
    )
finally:
    sys.path.remove(str(CLIENT_PYTHON_DIR))


def test_scenario_loader_reads_expected_state_and_prompt():
    scripts = load_scripts()

    assert "celeste" in scripts
    assert "expected_state" in scripts["celeste"]
    assert "Scenario:" in build_caller_system_prompt("celeste", scripts)


def test_angela_excludes_derek_from_financial_counts_but_retains_co_residence():
    scenario = load_scripts()["angela"]
    expected = scenario["expected_state"]

    assert expected["household_composition"] == {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    assert expected["income"]["household_size"] == 1
    assert expected["income"]["monthly_amount"] == 2400
    assert "You live with your boyfriend Derek." in scenario["system_prompt"]


def test_raymond_scenario_supplies_consistent_household_income_and_net_assets():
    scenario = load_scripts()["raymond"]
    prompt = build_caller_system_prompt(
        "raymond", {"raymond": scenario}, text_mode=True
    )
    expected = scenario["expected_state"]

    assert "No other adults live in your household." in prompt
    assert "Patricia does not live with you." in prompt
    assert "Both children are under 18" in prompt
    assert "Neither child receives income or benefits." in prompt
    assert "not your primary transportation" in prompt
    assert "net value after the remaining loan is $12,000" in prompt
    assert "You do not receive Medicaid, SSI, or TANF." in prompt
    assert "You have no other names to add to your legal file." in prompt
    assert expected["household_composition"] == {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    assert expected["income"]["household_size"] == 3
    assert expected["income"]["monthly_amount"] == 2400
    assert expected["assets"]["total_value"] == 16200


def test_scenario_phone_number_uses_expected_scenario_phone():
    scripts = load_scripts()

    assert _scenario_phone_number(scripts["angela"], "0000000000") == "(434) 555-0643"
    assert _scenario_phone_number({}, "0000000000") == "0000000000"


def test_text_client_builds_all_llm_service_in_all_llm_mode(monkeypatch):
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("CONVERSATIONAL_LLM_MODE", "all_llm")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "test-gemma-model")

    from intake_bot.bot import AllLLMService

    llm = _build_text_bot_llm()
    assert isinstance(llm, AllLLMService)
    assert not hasattr(llm, "_deterministic_function_requests")


def test_stub_case_type_classifier_accepts_any_description():
    classifier = StubCaseTypeClassifier("32 Divorce/Sep./Annul.")
    response = asyncio.run(
        classifier.classify(problem_description="This is not really a legal issue.")
    )

    assert response.is_eligible is True
    assert response.legal_problem_code == "32 Divorce/Sep./Annul."
    assert response.follow_up_questions == []
    assert classifier.calls == 1


def test_stubbed_case_type_is_removed_from_scored_state():
    state = {"case_type": {"is_eligible": True}, "phone": {"is_valid": True}}

    assert _scored_state(state, stub_case_type=True) == {"phone": {"is_valid": True}}
    assert _scored_state(state, stub_case_type=False) == state


def test_text_client_builds_phone_llm_from_provider(monkeypatch):
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "phonellm")
    monkeypatch.setenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("OMLX_MODEL", "test-phone-model")

    llm = _build_text_bot_llm()

    from intake_bot.bot import PhoneLLMService

    assert isinstance(llm, PhoneLLMService)
    assert llm._settings.model == "test-phone-model"


def test_text_client_overrides_phone_llm_model(monkeypatch):
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "phonellm")
    monkeypatch.setenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("OMLX_MODEL", "env-phone-model")

    llm = _build_text_bot_llm("cli-phone-model")

    assert llm._settings.model == "cli-phone-model"


def test_text_client_parser_accepts_interactive_mode():
    args = build_parser().parse_args(["--interactive"])

    assert args.interactive is True
    assert args.script is None
    assert args.all is False


@pytest.mark.asyncio
async def test_fixture_caller_refuses_unexpected_questions_instead_of_feeding_facts():
    caller = FixtureCaller(
        [{"expect": "income|benefits", "reply": "I earn $1,200 monthly."}]
    )
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply(("What is your date of birth?",))
    assert (
        await caller.reply(("What income or benefits do you receive?",))
        == "I earn $1,200 monthly."
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        await caller.reply(("Any more income?",))


@pytest.mark.asyncio
async def test_fixture_caller_can_skip_an_optional_clarification_but_not_invent_an_answer():
    caller = FixtureCaller(
        [
            {"expect": "how much", "reply": "I don't know.", "optional": True},
            {"expect": "other income", "reply": "No, nothing else."},
        ]
    )
    assert await caller.reply(("Any other income?",)) == "No, nothing else."


@pytest.mark.asyncio
async def test_fixture_completion_rejects_unconsumed_required_replies_but_allows_optional_tail():
    caller = FixtureCaller(
        [
            {"expect": "income", "reply": "My only income is $900 monthly."},
            {"expect": "correct", "reply": "Yes."},
            {"expect": "extra", "reply": "Nothing else.", "optional": True},
        ]
    )
    await caller.reply(("What income do you receive?",))
    with pytest.raises(RuntimeError, match="required.*2"):
        caller.assert_complete()
    await caller.reply(("Is that correct?",))
    caller.assert_complete()


@pytest.mark.asyncio
async def test_caller_only_dv_household_fixture_does_not_require_redundant_confirmation():
    fixture = load_scripts(CLIENT_PYTHON_DIR / "intake_checkpoints.yml")[
        "household_co_resident_dv_exclusion"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(
        ("How many adults or children are in your financial household?",)
    )
    await caller.reply(
        ("Excluding Aldous, only you count. Is that financial household correct?",)
    )
    caller.assert_complete()


@pytest.mark.asyncio
async def test_unknown_amount_fixture_accepts_source_list_completeness_question():
    fixture = load_scripts(CLIENT_PYTHON_DIR / "intake_checkpoints.yml")[
        "income_unknown_amount"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(("Do you receive any income or benefits?",))
    assert (
        await caller.reply(("Is that all the income you receive?",))
        == "No, nothing else."
    )


@pytest.mark.asyncio
async def test_edge_fixture_summary_does_not_consume_optional_amount_clarification():
    fixture = load_scripts(CLIENT_PYTHON_DIR / "income_edge_checkpoints.yml")[
        "two_unknown_sources_one_resolved"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(("What income do you receive?",))
    reply = await caller.reply(
        (
            "You have employment and child support, but the amounts for both are unknown. Is this correct?",
        )
    )
    assert reply == fixture["steps"][2]["reply"]


@pytest.mark.asyncio
async def test_spanish_income_fixture_accepts_feminine_other_source_question():
    fixture = load_scripts(CLIENT_PYTHON_DIR / "intake_checkpoints.yml")[
        "income_spanish"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(("¿Cuáles son sus ingresos o beneficios?",))
    assert (
        await caller.reply(("¿Tiene alguna otra fuente de ingresos o beneficios?",))
        == "No recibo otros ingresos ni beneficios."
    )


@pytest.mark.asyncio
async def test_spanish_household_summary_is_not_an_optional_child_income_question():
    fixture = load_scripts(CLIENT_PYTHON_DIR / "intake_checkpoints.yml")[
        "spanish_multi_source_household"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(("¿Cuáles son sus ingresos o beneficios?",))
    summary = "Usted recibe 1,200 dólares de su trabajo y 350 de manutención. Michael recibe 400. Sophie y Emma no reciben ingresos ni beneficios.\n\n¿Es correcta esta información?"
    assert await caller.reply((summary,)) == "Sí, es correcto."


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Sophie", "Emma"])
async def test_spanish_child_income_optional_question_still_accepts_actual_questions(
    name,
):
    fixture = load_scripts(CLIENT_PYTHON_DIR / "intake_checkpoints.yml")[
        "spanish_multi_source_household"
    ]
    caller = FixtureCaller(fixture["steps"])
    await caller.reply(("¿Cuáles son sus ingresos o beneficios?",))
    assert (
        await caller.reply((f"¿Qué ingresos o beneficios recibe {name}?",))
        == f"{name} no recibe ingresos ni beneficios."
    )


def test_cli_resolves_custom_scripts_from_invocation_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--all", "--scripts-file", "caller.yml"])
    assert args.scripts_file == tmp_path / "caller.yml"


class FakeAzureResponse:
    class Choice:
        class Message:
            content = "My reply"

        message = Message()

    choices: ClassVar[list] = [Choice()]


class FakeChatCompletions:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeAzureResponse()


class FakeAzureClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": FakeChatCompletions()})()


class EchoThenValidCompletions:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []
        self._responses = iter(["What is your name?", "Taylor Campbell"])

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        content = next(self._responses)
        message = type("Message", (), {"content": content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice]})()


class EchoThenValidClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": EchoThenValidCompletions()})()


@pytest.mark.asyncio
async def test_azure_caller_retries_when_model_echoes_bot_prompt():
    client = EchoThenValidClient()
    caller = AzureCaller(
        client=client,
        model="gpt-4.1-mini",
        system_prompt="Scenario facts",
    )

    reply = await caller.reply(("What is your name?",))

    assert reply == "Taylor Campbell"
    assert len(client.chat.completions.calls) == 2


class QuestionThenValidCompletions:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []
        self._responses = iter(
            ["Now, please provide your date of birth.", "I have no income."]
        )

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        content = next(self._responses)
        message = type("Message", (), {"content": content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice]})()


class QuestionThenValidClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": QuestionThenValidCompletions()})()


@pytest.mark.asyncio
async def test_azure_caller_retries_when_model_returns_bot_prompt():
    client = QuestionThenValidClient()
    caller = AzureCaller(
        client=client,
        model="gpt-4.1-mini",
        system_prompt="Scenario facts",
    )

    reply = await caller.reply(("What income do you have?",))

    assert reply == "I have no income."
    assert len(client.chat.completions.calls) == 2


@pytest.mark.asyncio
async def test_azure_caller_preserves_scenario_conversation_history():
    client = FakeAzureClient()
    caller = AzureCaller(
        client=client,
        model="gpt-4.1-mini",
        system_prompt="Scenario facts",
    )

    reply = await caller.reply(("What is your name?",))

    assert reply == "My reply"
    request = client.chat.completions.calls[0]
    assert request["model"] == "gpt-4.1-mini"
    assert request["messages"] == [
        {"role": "system", "content": "Scenario facts"},
        {"role": "assistant", "content": "What is your name?"},
    ]


@dataclass
class FakeTurnResult:
    assistant_text: tuple[str, ...]
    state: dict[str, Any]


class FakeTextSession:
    def __init__(self, **kwargs):
        self.finished = False
        self._turns = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    async def start(self):
        return FakeTurnResult(("What is your name?",), {})

    async def send_user_turn(self, text):
        self._turns += 1
        self.finished = True
        return FakeTurnResult(("Thank you. Goodbye.",), {"name": text})


class FakeCaller:
    async def reply(self, assistant_text):
        return "Taylor"


@pytest.mark.asyncio
async def test_run_interactive_session_sends_manual_responses():
    prompts: list[str] = []
    outputs: list[str] = []

    async def input_reader(prompt: str) -> str:
        prompts.append(prompt)
        return "Taylor"

    result = await run_interactive_session(
        bot_llm=object(),
        call_id="interactive-1",
        caller_phone_number="8665345243",
        input_reader=input_reader,
        output_writer=outputs.append,
        session_factory=FakeTextSession,
    )

    assert prompts == ["You: "]
    assert outputs == ["Bot: What is your name?", "Bot: Thank you. Goodbye."]
    assert result.turn_count == 1
    assert result.state == {"name": "Taylor"}


@pytest.mark.asyncio
async def test_failed_text_scenario_preserves_partial_state_and_caller_failure():
    class FailingCaller:
        async def reply(self, assistant_text):
            raise RuntimeError("The caller model did not produce a caller reply")

    events = []
    with pytest.raises(TextScenarioError) as caught:
        await run_text_scenario(
            "scenario",
            bot_llm=object(),
            caller=FailingCaller(),
            call_id="partial-1",
            caller_phone_number="8665345243",
            session_factory=FakeTextSession,
            event_sink=events.append,
        )

    assert caught.value.stage == "caller"
    assert caught.value.partial_result.assistant_transcript == ("What is your name?",)
    assert caught.value.partial_result.state == {}
    assert events[0]["event"] == "bot_turn"
    assert events[-1]["event"] == "failure"
    assert events[-1]["stage"] == "caller"


@pytest.mark.asyncio
async def test_failed_bot_turn_preserves_already_emitted_partial_transcript():
    class PartialSession(FakeTextSession):
        assistant_transcript = ("What is your name?", "Let me confirm that")

        async def send_user_turn(self, text):
            raise TimeoutError("Model stream stopped")

    with pytest.raises(TextScenarioError) as caught:
        await run_text_scenario(
            "partial",
            bot_llm=object(),
            caller=FakeCaller(),
            call_id="partial-stream",
            caller_phone_number="8665345243",
            session_factory=PartialSession,
        )
    assert caught.value.stage == "bot"
    assert caught.value.partial_result.assistant_transcript == (
        "What is your name?",
        "Let me confirm that",
    )


@pytest.mark.asyncio
async def test_run_text_scenario_returns_final_state():
    result = await run_text_scenario(
        "scenario",
        bot_llm=object(),
        caller=FakeCaller(),
        call_id="text-1",
        caller_phone_number="8665345243",
        session_factory=FakeTextSession,
        max_turns=3,
    )

    assert isinstance(result, TextScenarioResult)
    assert result.call_id == "text-1"
    assert result.turn_count == 1
    assert result.state == {"name": "Taylor"}
    assert result.assistant_transcript == ("What is your name?", "Thank you. Goodbye.")
