import argparse

import pytest

from scripts.benchmark_phone_llm import (
    benchmark_cases,
    parse_variant,
    validate_tool_calls,
)


def test_parse_variant_requires_name_url_and_model():
    assert parse_variant("six-bit|http://127.0.0.1:8000/v1|phone-model").model == (
        "phone-model"
    )
    with pytest.raises(argparse.ArgumentTypeError):
        parse_variant("missing-parts")


def test_benchmark_cases_cover_bounded_tool_choices():
    assert [case.name for case in benchmark_cases()] == [
        "language",
        "phone_type",
        "boolean",
        "income_receivers",
        "income_no_one",
        "income_packet",
        "income_ss_clarification",
        "assets_presence",
        "income_correction",
    ]


def test_validate_tool_calls_checks_expected_name_and_arguments():
    case = benchmark_cases()[0]
    valid, message = validate_tool_calls(
        [
            {
                "name": "record_language",
                "arguments": '{"language":"English"}',
            }
        ],
        case,
    )
    assert valid is True
    assert message == "ok"

    valid, message = validate_tool_calls([], case)
    assert valid is False
    assert "expected one tool call" in message
