"""App-owned case-type interview backed by GemmaCaseClassifier."""

from typing import Literal, cast

from pipecat.flows import (
    NO_RESPONSE,
    ContextStrategy,
    ContextStrategyConfig,
    FlowManager,
    NodeConfig,
)
from pipecat.flows.types import FlowsFunctionSchema

from intake_bot.models.intake_flow_result import (
    CaseTypeResult,
    CaseTypeReviewResult,
    Status,
)
from intake_bot.services.gemma_classifier import (
    ClarificationExchange,
    GemmaCaseClassifier,
    Matched,
    NeedsClarification,
    NoLegalIssue,
    Unavailable,
    reconfirmation_question,
)
from intake_bot.utils.node_prompts import NodePrompts

ISSUE_NODE = "record_case_type"
CLARIFICATION_NODE = "clarify_case_type"
ISSUE_TOOL = "record_case_type"
ANSWER_TOOL = "record_case_type_clarification"
CORRECTION_TOOL = "correct_case_type"
TASK_MARKER = "[Instructions]\nCase-type interview: "
CASE_TOOL_NODES = {
    ISSUE_TOOL: {ISSUE_NODE},
    ANSWER_TOOL: {CLARIFICATION_NODE},
    CORRECTION_TOOL: {CLARIFICATION_NODE, "record_adverse_parties"},
}
_DRAFT = "_case_type_draft"


def unclassified_issue_for_review(state: dict, node: str | None, answer: str) -> str:
    """Preserve unfinished classification without re-saving a recorded issue."""
    if node not in {ISSUE_NODE, CLARIFICATION_NODE}:
        return ""
    if state.get("case_type", {}).get("case_description"):
        return ""  # The ordinary submission already preserves this description.
    draft = state.get(_DRAFT, {})
    if node == CLARIFICATION_NODE:
        issue = draft.get("issue", "")
        if issue and answer:
            return f"{issue}\nCaller’s final clarification reply: {answer}"
        return issue or answer
    return answer or draft.get("issue", "")


def _tool(name, description, handler, *, issue=False) -> FlowsFunctionSchema:
    return FlowsFunctionSchema(
        name=name,
        description=description,
        properties={
            "case_description": {
                "type": "string",
                "description": "Optional verbatim excerpt of the caller's latest legal problem. Never summarize or add facts.",
            }
        }
        if issue
        else {},
        required=[],
        handler=handler,
        # Finishing the bounded request preserves intake state across interjections.
        # A newer issue supersedes any stale reply before it can commit.
        cancel_on_interruption=False,
    )


def issue_prompt(language: str) -> str:
    return NodePrompts().get_spoken_prompt("record_case_type_question", language)


def initial_node(base: NodeConfig, language: str) -> NodeConfig:
    return _question_node(
        base,
        ISSUE_NODE,
        issue_prompt(language),
        "After the caller describes the legal issue, call record_case_type. The application uses the caller's own words. Do not look up a category, recite this prompt, or ask a classification follow-up yourself.",
        [
            _tool(
                ISSUE_TOOL,
                "Record the newly described legal issue.",
                _record_issue,
                issue=True,
            )
        ],
    )


def with_correction_tool(node: NodeConfig) -> NodeConfig:
    messages = [dict(item) for item in node["task_messages"]]
    messages[-1]["content"] += (
        " If the caller explicitly replaces the original legal issue with a different issue, "
        "call correct_case_type instead of recording an adverse party. "
        "Do not use it to record new facts about the same issue."
    )
    return {
        **node,
        "task_messages": messages,
        "functions": [*node["functions"], _correction_tool()],
    }


def _correction_tool() -> FlowsFunctionSchema:
    return _tool(
        CORRECTION_TOOL,
        "Use only when the caller explicitly replaces the legal issue with a different one. Do not use for a new detail about the same issue.",
        _record_issue,
        issue=True,
    )


def _clarification_node(draft: dict) -> NodeConfig:
    version = draft["version"]

    async def answer(args: dict, flow: FlowManager):
        current = flow.state.get(_DRAFT)
        if current is None or current["version"] != version:
            return {"status": "ignored"}, NO_RESPONSE
        return await _record_answer(args, flow, current)

    return _question_node(
        {},
        CLARIFICATION_NODE,
        draft["question"],
        "The application has asked the one allowed case-type question. When the caller answers, call record_case_type_clarification, even if they don't know or decline. Call correct_case_type instead only if the caller explicitly replaces the legal issue with a different one. Never repeat the question or ask another one yourself. Do not infer a category or give an eligibility decision.",
        [
            _tool(
                ANSWER_TOOL,
                "Record the caller's answer or refusal to the case-type question.",
                answer,
            ),
            _correction_tool(),
        ],
        draft=draft,
    )


def _question_node(
    base, name, question, instructions, functions, *, draft=None
) -> NodeConfig:
    async def speak(action: dict, flow: FlowManager) -> None:
        from intake_bot.nodes.nodes import _speak_dynamic_prompt

        if draft is not None:
            if (
                flow.state.get(_DRAFT) is not draft
                or draft["phase"] != "question_ready"
            ):
                return
            draft["phase"] = "awaiting_answer"
        await _speak_dynamic_prompt(action, flow)

    action = {
        "type": "function",
        "handler": speak,
        "text_builder": lambda _flow: question,
    }
    return cast(
        NodeConfig,
        {
            **base,
            "name": name,
            "task_messages": [{"role": "user", "content": TASK_MARKER + instructions}],
            "context_strategy": ContextStrategyConfig(strategy=ContextStrategy.RESET),
            "functions": functions,
            "pre_actions": [action],
            "post_context_actions": [action],
            "respond_immediately": False,
        },
    )


async def _record_issue(args: dict, flow: FlowManager):
    text = args["caller_text"]
    excerpt = args.get("case_description")
    issue = (
        excerpt
        if isinstance(excerpt, str) and excerpt.strip() and excerpt in text
        else text
    )
    previous = flow.state.get(_DRAFT)
    if previous is not None and previous["issue"] == issue:
        return {"status": "ignored"}, NO_RESPONSE
    # The draft object's identity is the version token. Replace it rather than
    # mutating an older issue; no reply to an older request can commit.
    draft = {
        "issue": issue,
        "phase": "classifying",
        "version": previous["version"] + 1 if previous else 1,
    }
    flow.state[_DRAFT] = draft
    flow.state.pop("case_type", None)
    flow.state.pop("_llm_parties", None)
    flow.state.pop("_llm_active_section", None)
    return await _decide(flow, draft)


async def _record_answer(args: dict, flow: FlowManager, draft: dict):
    if flow.state.get(_DRAFT) is not draft or draft["phase"] != "awaiting_answer":
        return {"status": "ignored"}, NO_RESPONSE
    draft["phase"] = "classifying_answer"  # Claim the budget before awaiting.
    exchange = ClarificationExchange(draft["question"], args["caller_text"])
    draft["answer"] = exchange.answer
    return await _decide(flow, draft, exchange)


async def _decide(
    flow: FlowManager, draft: dict, exchange: ClarificationExchange | None = None
):
    from intake_bot.nodes.nodes import _node_dependencies, node_record_adverse_parties

    validator = _node_dependencies(flow).validator
    issue = draft["issue"]
    language = flow.state.get("language", {}).get("language", "English")
    result = await validator.check_case_type(issue, language, exchange=exchange)
    if flow.state.get(_DRAFT) is not draft:
        return {"status": "ignored"}, NO_RESPONSE
    if exchange is None and isinstance(result, (NeedsClarification, NoLegalIssue)):
        if isinstance(result, NeedsClarification):
            classifier = validator.classifier
            assert isinstance(classifier, GemmaCaseClassifier)
            question = await classifier.clarification_question(issue, language)
        else:
            question = reconfirmation_question(language)
        if flow.state.get(_DRAFT) is not draft:
            return {"status": "ignored"}, NO_RESPONSE
        draft.update(phase="question_ready", question=question)
        return {"status": "clarification_required"}, _clarification_node(draft)

    saved: CaseTypeResult | CaseTypeReviewResult
    if isinstance(result, Matched) and result.in_scope:
        saved = CaseTypeResult(
            status=Status.SUCCESS,
            is_eligible=True,
            legal_problem_code=result.legal_problem_code,
            case_description=issue,
        )
    else:
        reason: Literal[
            "potential_exclusion",
            "still_unclear",
            "no_legal_issue",
            "classifier_unavailable",
        ]
        if isinstance(result, Matched):
            reason = "potential_exclusion"
        elif isinstance(result, NeedsClarification):
            reason = "still_unclear"
        elif isinstance(result, NoLegalIssue):
            reason = "no_legal_issue"
        else:
            reason = "classifier_unavailable"
        saved = CaseTypeReviewResult(
            status=Status.SUCCESS,
            case_description=issue,
            review_reason=reason,
            classifier_failure=result.reason
            if isinstance(result, Unavailable)
            else None,
            clarification_question=exchange.question if exchange else None,
            clarification_answer=exchange.answer if exchange else None,
        )
    draft["phase"] = "recorded"
    flow.state["case_type"] = saved.model_dump(
        exclude={"status", "error"}, mode="json", exclude_none=True
    )
    if isinstance(saved, CaseTypeReviewResult):
        flow.state["case_type"]["is_eligible"] = None
    return {"status": "success"}, node_record_adverse_parties()
