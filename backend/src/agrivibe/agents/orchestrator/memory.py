"""Central memory: what the orchestrator and the specialists share, and for how long.

- Context (`FarmerContext`): who is asking. The app passes it with every run. Agents read it
  and never change it.
- State (`AgriVibeState`): one conversation, saved per farmer and thread by the checkpointer.
  `messages` belong to the orchestrator alone. `requirements` and `findings` are the shared
  workflow state: specialist tools read the requirements and write their findings.
- Store: what outlives a conversation. Each farmer's field, under ("farmers", user_id).
"""

import json
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, TypedDict, cast

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langgraph.channels import UntrackedValue
from langgraph.runtime import Runtime

from agrivibe.agents.orchestrator.prerequisites import MissingDetail, QuestionKind


def checkpoint_thread_id(user_id: str, thread_id: str) -> str:
    """Combine the farmer and public thread ID into one unambiguous checkpoint key."""
    return json.dumps([user_id, thread_id])


@dataclass
class FarmerContext:
    """Who is asking. Passed with every run."""

    user_id: str


class SavedFarm(TypedDict):
    """The field and crop stored for one farmer."""

    field_id: str
    crop: str


class Requirements(SavedFarm):
    """What the orchestrator gathered from the farmer before calling a specialist."""

    problem: str
    timeframe: str


class FarmQuestion(TypedDict):
    """The guarded request and its confirmed details."""

    original_message: str
    question_kind: QuestionKind
    field_id: str | None
    problem: str | None


class PendingClarification(FarmQuestion):
    """The question Ask First is waiting for the farmer to answer."""

    requested_detail: MissingDetail
    question_count: int
    field_from_saved: NotRequired[bool]


class Finding(TypedDict):
    """One specialist's report: a summary to read, and the data it is based on."""

    summary: str
    data: dict[str, Any]  # FieldSat's reply, or FieldOracle's found and citations; empty if it failed


def merge_findings(current: dict[str, Finding], update: dict[str, Finding]) -> dict[str, Finding]:
    """Combines the findings that specialists write.

    Specialists called in parallel finish in the same step, each under its own key, so
    their updates are merged instead of one replacing the other. An empty update clears
    the findings: the service sends one with every new message, so the evidence gathered
    for one question never leaks into the next.
    """
    if not update:
        return {}
    return current | update


class AgriVibeState(AgentState):
    """The orchestrator's state: its messages, plus the shared workflow state."""

    requirements: NotRequired[Requirements]
    findings: Annotated[dict[str, Finding], merge_findings]
    pending_clarification: NotRequired[PendingClarification | None]
    resolved_question: NotRequired[Annotated[str, UntrackedValue]]


def get_saved_farm(runtime: Runtime[FarmerContext]) -> SavedFarm | None:
    """Read the field stored by save_requirements for the current farmer."""
    store = runtime.store
    saved = store.get(("farmers", runtime.context.user_id), "farm") if store is not None else None
    return cast(SavedFarm, saved.value) if saved is not None else None


@dynamic_prompt
def remember_the_farm(request: ModelRequest[FarmerContext]) -> str:
    """Adds the farmer's saved field, from the store, to the orchestrator's system prompt.

    This runs before every model call, so a new conversation already knows the field the
    farmer talked about last time.
    """
    prompt = request.system_prompt or ""
    farm = get_saved_farm(request.runtime)
    if farm is None:
        return prompt
    return prompt + f"\n\nThis farmer's saved field is {farm['field_id']} ({farm['crop']}). Use it when they do not name a field."
