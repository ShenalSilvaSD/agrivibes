from typing import Literal

QuestionKind = Literal["knowledge", "field_state", "farm_decision", "price_lookup", "sell_or_wait"]
MissingDetail = Literal["field", "problem"]


def missing_prerequisite(
    question_kind: QuestionKind, field_id: str | None, problem: str | None
) -> MissingDetail | None:
    """Return the first missing detail for the given question kind.

    Inputs are the known field ID and underlying problem, as in Requirements.
    A question like "Should I spray?" supplies an action, so its problem is None.
    """
    if question_kind in ("knowledge", "price_lookup"):
        return None
    if field_id is None or not field_id.strip():
        return "field"
    if question_kind == "farm_decision" and (problem is None or not problem.strip()):
        return "problem"
    return None
