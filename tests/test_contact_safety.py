"""Replay the fixed callers offline and compare the documented paths to the flow."""

import copy
import re
from types import SimpleNamespace

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.contact_safety import phone_safety
from intake_bot.nodes.nodes import skip_mailing_address
from intake_bot.services.legalserver import _build_matter_payload
from scripts import evaluate_all_llm_checkpoints as evaluator
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken

CATALOG = evaluator.load_checkpoints(
    evaluator.ROOT / "client/python/contact_safety_checkpoints.yml"
)
# Model decisions, independent of the fixed caller's expected state. In particular,
# revocation must remove prior answers, not just record a negative SMS decision.
DECISIONS = {
    "safety_no_dv_unrestricted": ["yes", "any", "yes", "no", "no"],
    "safety_dv_limited_spanish": ["limited", "limited", "no", "unknown", "yes"],
    "safety_text_only": ["no", "yes"],
    "safety_unknown_call": ["unknown", "no"],
    "safety_unknown_hours": ["yes", "unknown", "no"],
    "safety_no_contact_spanish": ["no_contact"],
    "safety_revoke_all": ["yes", "any", "yes", "no", "no_contact"],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(CATALOG.keys() | DECISIONS.keys()))
async def test_safety_checkpoint_and_legalserver_permissions(monkeypatch, case):
    fixture = CATALOG[case]
    llm = AllLLMService(api_key="test", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    address = (
        "¿Cuál es su dirección postal?"
        if fixture.get("language") == "Spanish"
        else "What is your mailing address?"
    )
    responses = [
        spoken(address),
        model_call("skip_mailing_address", {"reason": "no_address"}, "address"),
    ]
    steps = fixture["steps"]
    for previous, step, decision in zip(
        steps[:-1], steps[1:], DECISIONS[case], strict=True
    ):
        name = previous["node_after"]
        responses.append(
            model_call(name, {"answer": decision, "caller_quote": step["reply"]}, name)
        )
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(case, fixture, 5)
    assert result["outcome"] == "PASS", result
    payload = _build_matter_payload(result["state"])
    assert payload["mobile_phone_safe"] is (case == "safety_no_dv_unrestricted")
    note = payload["mobile_phone_note"]
    assert "Do not identify as Legal Aid" in note
    assert ("Voicemail allowed." in note) is (case == "safety_no_dv_unrestricted")
    assert ("Texts safe." in note) is (
        case in {"safety_text_only", "safety_dv_limited_spanish"}
    )
    if case == "safety_dv_limited_spanish":
        assert "Solo de dos a cuatro de la tarde." in note
    elif case != "safety_no_dv_unrestricted":
        assert "Do not call." in note


# Translate runtime names to the short IDs used by the README flowchart.
CHART_IDS = {
    "record_safe_call": "safe_call",
    "record_safe_times": "safe_times",
    "record_safe_voicemail": "voicemail",
    "record_safe_identify": "identify",
    "record_safe_sms": "texts",
    "complete_intake": "closing",
}


@pytest.mark.asyncio
async def test_mermaid_safety_edges_match_all_reachable_tool_choices():
    flow = SimpleNamespace(state={})
    _, first = await skip_mailing_address(flow, "declined")
    edges = {("address", "", CHART_IDS[first["name"]])}
    pending = [(first, flow)]
    visited = set()
    while pending:
        node, flow = pending.pop()
        source = CHART_IDS[node["name"]]
        if source in visited or source == "closing":
            continue
        visited.add(source)
        (tool,) = node["functions"]
        for answer in tool.properties["answer"]["enum"]:
            branch = copy.deepcopy(flow)
            _, following = await tool.handler(
                {"answer": answer, "caller_quote": "test"}, branch
            )
            label = ""
            if answer == "no_contact" and source != "texts":
                label = "No contact at all"
            elif source == "safe_call":
                label = (
                    "No or unsure"
                    if answer in ("no", "unknown")
                    else "Yes or limited times"
                )
            elif source == "safe_times":
                label = (
                    "None or unsure"
                    if answer in ("no", "unknown")
                    else "Any or specific times"
                )
            edges.add((source, label, CHART_IDS[following["name"]]))
            pending.append((following, branch))

    diagram = (
        (evaluator.ROOT / "README.md")
        .read_text()
        .split("```mermaid", 1)[1]
        .split("```", 1)[0]
    )
    documented = set()
    for sources, label, target in re.findall(
        r"^\s*(\w+(?: & \w+)*) -->\s*(?:\|([^|]+)\|\s*)?(\w+)", diagram, re.MULTILINE
    ):
        for source in sources.split(" & "):
            if source in {"address", *visited}:
                documented.add((source, label, target))
    assert documented == edges


@pytest.mark.asyncio
async def test_interruption_or_revocation_at_each_safety_question_blocks_contact():
    flow = SimpleNamespace(state={})
    _, node = await skip_mailing_address(flow, "no_address")
    for answer in ("yes", "any", "yes", "yes", "yes"):
        # A disconnect before the next reply must not turn partial permission into a callback.
        safe, note = phone_safety(flow.state.get("contact_safety", {}))
        assert not safe and "Do not call, leave voicemail or text" in note
        (tool,) = node["functions"]
        revoked = copy.deepcopy(flow)
        _, end = await tool.handler(
            {"answer": "no_contact", "caller_quote": "No contact."}, revoked
        )
        assert end["name"] == "complete_intake"
        assert revoked.state["contact_safety"] == {"call": "no", "sms": "no"}
        _, node = await tool.handler({"answer": answer, "caller_quote": answer}, flow)
    assert node["name"] == "complete_intake"
    safe, note = phone_safety(flow.state["contact_safety"])
    assert safe and "May identify as Legal Aid" in note and "Texts safe." in note
