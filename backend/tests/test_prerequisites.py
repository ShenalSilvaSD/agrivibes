import pytest

from agrivibe.agents.orchestrator.prerequisites import missing_prerequisite

FIELD_ID = "SL-PADDY-MINNERIYA"


@pytest.mark.parametrize(
    ("field_id", "problem", "expected"),
    [
        pytest.param(None, None, "field", id="both-missing"),
        pytest.param(None, "Leaf blast", "field", id="field-missing"),
        pytest.param(FIELD_ID, None, "problem", id="spray-question-with-no-underlying-problem"),
        pytest.param(FIELD_ID, "Leaf blast", None, id="both-known"),
        pytest.param("", "Leaf blast", "field", id="empty-field"),
        pytest.param(FIELD_ID, "  ", "problem", id="blank-problem"),
    ],
)
def test_missing_farm_decision_detail(field_id, problem, expected):
    assert missing_prerequisite("farm_decision", field_id, problem) == expected


@pytest.mark.parametrize(("field_id", "problem"), [(None, None), (FIELD_ID, "Leaf blast")])
def test_knowledge_requires_no_details(field_id, problem):
    assert missing_prerequisite("knowledge", field_id, problem) is None


@pytest.mark.parametrize(
    ("field_id", "problem", "expected"),
    [
        pytest.param(None, None, "field", id="both-missing"),
        pytest.param(None, "Leaf blast", "field", id="field-missing"),
        pytest.param(FIELD_ID, None, None, id="field-only"),
        pytest.param(FIELD_ID, "Leaf blast", None, id="both-known"),
    ],
)
def test_field_state_requires_only_the_field(field_id, problem, expected):
    assert missing_prerequisite("field_state", field_id, problem) == expected


def test_price_lookup_requires_no_details():
    assert missing_prerequisite("price_lookup", None, None) is None


@pytest.mark.parametrize(
    ("field_id", "problem", "expected"),
    [
        pytest.param(None, None, "field", id="both-missing"),
        pytest.param(" ", "sell or wait", "field", id="blank-field"),
        pytest.param(FIELD_ID, None, None, id="field-only"),
    ],
)
def test_sell_or_wait_requires_only_the_field(field_id, problem, expected):
    assert missing_prerequisite("sell_or_wait", field_id, problem) == expected
