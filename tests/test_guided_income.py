from intake_bot.guided_income import (
    INTERVIEW_STATE_KEY,
    add_entry,
    advance_recipient,
    apply_correction,
    clear_interview,
    current_recipient_id,
    has_any_positive_income,
    load_interview,
    mark_no_income,
    remaining_member_ids,
    start_interview,
    to_income_listing,
)


def _started() -> tuple[dict, dict]:
    state: dict = {}
    interview = start_interview(state, ["person-2", "person-3", "person-4"])
    return state, interview


def test_interview_starts_with_recipients_in_order():
    state, interview = _started()

    assert state[INTERVIEW_STATE_KEY] is interview
    assert load_interview(state) is interview
    assert current_recipient_id(interview) == "person-2"

    advance_recipient(interview)
    assert current_recipient_id(interview) == "person-3"

    advance_recipient(interview)
    advance_recipient(interview)
    assert current_recipient_id(interview) is None


def test_add_entry_replaces_same_category_for_same_person():
    _, interview = _started()

    add_entry(interview, "person-2", "Employment", 1200, "Monthly")
    add_entry(interview, "person-2", "employment", 1300, "Monthly")
    add_entry(interview, "person-2", "Child Support", 350, "Monthly")

    assert interview["entries"] == [
        {
            "person_id": "person-2",
            "category": "Employment",
            "amount": 1300,
            "period": "Monthly",
        },
        {
            "person_id": "person-2",
            "category": "Child Support",
            "amount": 350,
            "period": "Monthly",
        },
    ]


def test_mark_no_income_clears_entries_for_that_person():
    _, interview = _started()
    add_entry(interview, "person-3", "Employment", 400, "Monthly")

    mark_no_income(interview, "person-3")

    assert interview["entries"] == []
    assert interview["no_income_ids"] == ["person-3"]

    add_entry(interview, "person-3", "Employment", 500, "Monthly")
    assert interview["no_income_ids"] == []


def test_remaining_member_ids_excludes_recipients_and_no_income():
    _, interview = _started()
    mark_no_income(interview, "person-4")

    assert remaining_member_ids(
        interview, ["person-1", "person-2", "person-3", "person-4"]
    ) == [
        "person-1",
    ]


def test_has_any_positive_income_ignores_zero_entries():
    _, interview = _started()
    add_entry(interview, "person-2", "Employment", 0, "Monthly")

    assert has_any_positive_income(interview) is False

    add_entry(interview, "person-2", "Employment", 1200, "Monthly")
    assert has_any_positive_income(interview) is True


def test_to_income_listing_adapts_entries_and_no_income():
    _, interview = _started()
    add_entry(interview, "person-2", "Employment", 1200, "Monthly")
    add_entry(interview, "person-2", "Child Support", 350, "Monthly")
    add_entry(interview, "person-3", "Employment", 400, "Monthly")
    mark_no_income(interview, "person-4")

    listing = to_income_listing(
        interview,
        {
            "person-2": "Victoria Lynn Rodriguez",
            "person-3": "Michael",
            "person-4": "Sophie",
        },
    )

    assert listing == {
        "Victoria Lynn Rodriguez": {
            "Employment": {"amount": 1200, "period": "Monthly"},
            "Child Support": {"amount": 350, "period": "Monthly"},
        },
        "Michael": {"Employment": {"amount": 400, "period": "Monthly"}},
        "Sophie": {"No Household Income": {"amount": 0, "period": "Monthly"}},
    }


def test_apply_correction_updates_amount_period_and_removes():
    _, interview = _started()
    add_entry(interview, "person-2", "Employment", 1200, "Monthly")

    assert apply_correction(
        interview, "person-2", "Employment", amount=1100, period="Weekly"
    )
    assert interview["entries"][0]["amount"] == 1100
    assert interview["entries"][0]["period"] == "Weekly"

    assert apply_correction(interview, "person-2", "Employment", remove=True)
    assert interview["entries"] == []
    assert apply_correction(interview, "person-2", "Employment", remove=True) is False


def test_apply_correction_adds_missing_entry():
    _, interview = _started()

    assert apply_correction(
        interview, "person-2", "Child Support", amount=350, period="Monthly"
    )
    assert interview["entries"] == [
        {
            "person_id": "person-2",
            "category": "Child Support",
            "amount": 350,
            "period": "Monthly",
        }
    ]


def test_clear_interview_removes_draft_only():
    state, _ = _started()
    state["income"] = {"listing": {"Maria": {"Employment": {"amount": 1000}}}}

    clear_interview(state)

    assert INTERVIEW_STATE_KEY not in state
    assert "income" in state


def test_summary_sentences_use_second_person_for_caller():
    from intake_bot.guided_income import format_summary, summary_sentences

    _, interview = _started()
    add_entry(interview, "person-2", "Employment", 1200, "Monthly")
    add_entry(interview, "person-3", "Child Support", 350, "Monthly")
    mark_no_income(interview, "person-4")

    sentences = summary_sentences(
        interview,
        {"person-2": "Victoria Rodriguez", "person-3": "Michael", "person-4": "Sophie"},
        caller_id="person-2",
    )

    assert sentences == [
        "you receive $1,200 a month from Employment",
        "Michael receives $350 a month from Child Support",
        "no income for Sophie",
    ]
    assert format_summary(sentences) == (
        "you receive $1,200 a month from Employment, "
        "Michael receives $350 a month from Child Support and no income for Sophie"
    )


def test_summary_sentences_phrase_unknown_amounts():
    from intake_bot.guided_income import format_summary, summary_sentences

    _, interview = _started()
    add_entry(interview, "person-2", "Income Not Provided", 0, "Monthly")
    mark_no_income(interview, "person-3")

    sentences = summary_sentences(
        interview,
        {"person-2": "Victoria", "person-3": "Michael"},
        caller_id="person-2",
    )

    assert sentences == [
        "you receive income but did not provide the amount",
        "no income for Michael",
    ]
    assert format_summary(sentences) == (
        "you receive income but did not provide the amount and no income for Michael"
    )


def test_has_any_reported_income_includes_unknown_amounts():
    from intake_bot.guided_income import (
        has_any_positive_income,
        has_any_reported_income,
    )

    _, interview = _started()
    add_entry(interview, "person-2", "Income Not Provided", 0, "Monthly")

    assert has_any_reported_income(interview) is True
    assert has_any_positive_income(interview) is False
