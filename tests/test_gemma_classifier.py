import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI

from intake_bot.services.gemma_classifier import (
    ClarificationExchange,
    GemmaCaseClassifier,
    Matched,
    NeedsClarification,
    NoLegalIssue,
    OpenAIClassifierChat,
    Unavailable,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"choice":"Criminal Defense"}', Matched("00 Criminal Defense")),
        ('{"choice":"Government Employment"}', Matched("00 Government Employment")),
        ('{"choice":"Other Consumer/Finance"}', Matched("09 Other Consumer/Finance")),
        ('{"choice":"needs_clarification"}', NeedsClarification()),
        ('{"choice":"no_legal_issue"}', NoLegalIssue()),
        *[
            (reply, Unavailable("invalid_response"))
            for reply in (
                '{"choice":"00 Criminal Defense"}',
                '{"choice":"criminal defense"}',
                '{"choice":" Criminal Defense"}',
                '{"choice":"Criminal Defense", "question":"?"}',
                '{"choice":"Criminal Defense", "choice":"Criminal Defense"}',
                '[{"choice":"Criminal Defense"}]',
                '```json\n{"choice":"Criminal Defense"}\n```',
                '{"choice":"Criminal Defense"',
                '{"choice":null}',
            )
        ],
    ],
)
async def test_classifier_strictly_maps_the_label_contract(reply, expected):
    classifier = GemmaCaseClassifier(AsyncMock(return_value=reply))
    result = await classifier.classify("I need some legal help.", "English")
    assert result == expected
    if isinstance(result, Matched):
        assert result.in_scope is (
            result.legal_problem_code == "09 Other Consumer/Finance"
        )
    else:
        assert not hasattr(result, "legal_problem_code")


@pytest.mark.asyncio
async def test_taxonomy_drift_fails_closed_without_inference():
    chat = AsyncMock()
    classifier = GemmaCaseClassifier(
        chat, taxonomy={"Criminal Defense": "00 Criminal Defense"}
    )
    assert await classifier.classify(
        "I need some legal help.", "English"
    ) == Unavailable("taxonomy_mismatch")
    chat.assert_not_called()


@pytest.mark.asyncio
async def test_classifier_reuses_prompt_and_appends_the_exact_exchange():
    chat = AsyncMock(
        side_effect=[
            '{"choice":"needs_clarification"}',
            '{"question":"¿Quién es su empleador?"}',
            '{"choice":"Government Employment"}',
        ]
    )
    classifier = GemmaCaseClassifier(chat)
    issue, answer = "Tengo un problema en mi trabajo.", "  Trabajo para el condado. "
    assert isinstance(await classifier.classify(issue, "Spanish"), NeedsClarification)
    question = await classifier.clarification_question(issue, "Spanish")
    assert question == "¿Quién es su empleador?"
    assert await classifier.classify(
        issue, "Spanish", ClarificationExchange(question, answer)
    ) == Matched("00 Government Employment")
    first, ask, follow = [call.args for call in chat.await_args_list]
    assert first[0] == follow[0] != ask[0]
    assert first[1] == ask[1]
    assert json.loads(follow[1]) == {
        **json.loads(first[1]),
        "follow_up_question": question,
        "caller_answer": answer,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    ['{"question":"One? Two?"}', '{"question":"First.\nSecond?"}', TimeoutError()],
)
async def test_unusable_question_has_a_fixed_language_correct_fallback(reply):
    chat = AsyncMock(side_effect=[reply])
    question = await GemmaCaseClassifier(chat).clarification_question(
        "Necesito ayuda.", "Spanish"
    )
    assert question == "¿Qué necesita resolver con ayuda legal?"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "finish", "expected"),
    [
        ("google.gemma-4-26b-a4b", "stop", Matched("09 Other Consumer/Finance")),
        ("another-model", "stop", Unavailable("model_mismatch")),
        ("google.gemma-4-26b-a4b", "length", Unavailable("invalid_response")),
    ],
)
async def test_chat_wire_contract(model, finish, expected):
    requests = []

    def reply(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "synthetic",
                "created": 0,
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish,
                        "message": {
                            "role": "assistant",
                            "content": '{"choice":"Other Consumer/Finance"}',
                        },
                    }
                ],
            },
        )

    async with AsyncOpenAI(
        base_url="https://classifier.example/openai/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ) as client:
        classifier = GemmaCaseClassifier(
            OpenAIClassifierChat(client, "google.gemma-4-26b-a4b")
        )
        assert await classifier.classify("A finance dispute", "English") == expected
    (request,) = requests
    assert request.url.path == "/openai/v1/chat/completions"
    body = json.loads(request.content)
    assert body["model"] == "google.gemma-4-26b-a4b"
    assert body["response_format"] == {"type": "json_object"}
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert json.loads(body["messages"][1]["content"]) == {
        "language": "en",
        "description": "A finance dispute",
    }
    assert not {"tools", "store", "chat_template_kwargs"}.intersection(body)


@pytest.mark.asyncio
async def test_deadline_includes_waiting_for_classifier_capacity():
    def unexpected_request(_request):
        pytest.fail("a queued, expired classification must not call the endpoint")

    async with AsyncOpenAI(
        base_url="https://classifier.example/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(unexpected_request)
        ),
    ) as client:
        classifier = GemmaCaseClassifier(
            OpenAIClassifierChat(
                client,
                "google.gemma-4-26b-a4b",
                capacity=asyncio.Semaphore(0),
                deadline=0.01,
            )
        )
        assert await classifier.classify("A finance dispute", "English") == Unavailable(
            "timeout"
        )


@pytest.mark.asyncio
async def test_development_classifier_uses_effective_override_and_never_retries(
    monkeypatch,
):
    from intake_bot import bot

    monkeypatch.setenv("INTAKE_CASE_CLASSIFIER", "gemma4-dev")
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "not-the-effective-model")
    monkeypatch.setenv(
        "OPENAI_COMPATIBLE_BASE_URL", "https://classifier.example/openai/v1"
    )
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_COMPATIBLE_DISABLE_THINKING", "false")
    requests, clients = [], []

    def unavailable(request):
        requests.append(request)
        return httpx.Response(503, json={"error": "unavailable"})

    def sdk_client(**kwargs):
        client = AsyncOpenAI(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(unavailable)),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(bot, "AsyncOpenAI", sdk_client)
    llm = bot._build_conversational_llm(model="google.gemma-4-26b-a4b")
    try:
        async with bot.open_development_classifier(llm) as classifier:
            assert await classifier.classify(
                "A finance dispute", "English"
            ) == Unavailable("provider_error")
    finally:
        await llm._client.close()
    (request,) = requests
    assert request.url == "https://classifier.example/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert json.loads(request.content)["model"] == "google.gemma-4-26b-a4b"
    assert clients[0].is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("other-model", "https://classifier.example/v1"),
        ("google.gemma-4-26b-a4b", "https://bedrock-mantle.us-east-2.api.aws/v1"),
    ],
)
async def test_opt_in_rejects_an_incompatible_target(monkeypatch, model, url):
    from intake_bot import bot

    monkeypatch.setenv("INTAKE_CASE_CLASSIFIER", "gemma4-dev")
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", url)
    llm = bot._build_conversational_llm(model=model)
    try:
        with pytest.raises(ValueError, match="Gemma 4"):
            async with bot.open_development_classifier(llm):
                pytest.fail("an incompatible target must fail before opening a client")
    finally:
        await llm._client.close()
