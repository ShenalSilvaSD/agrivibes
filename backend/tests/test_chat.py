import asyncio
import json
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.advisory.prompts import SYSTEM_PROMPT as ADVISORY_PROMPT
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.memory import checkpoint_thread_id
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.guardrails import REFUSAL, advisory_guardrails, orchestrator_guardrails, specialist_guardrails
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.conftest import upload
from tests.fakes import (
    POOR_SATELLITE,
    ScriptedChatModel,
    ScriptedOrchestratorModel,
    load_fake_fieldsat,
    question_details,
)

MINNERIYA = "SL-PADDY-MINNERIYA"
REQUIREMENTS = {"field_id": MINNERIYA, "crop": "paddy", "problem": "is the field stressed", "timeframe": "now"}

def calls(*tool_calls):
    """One model turn that calls one or more tools. Several calls run in parallel."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"{name}-{i}"} for i, (name, args) in enumerate(tool_calls)],
    )


def use_orchestrator(vector_store, settings=None, moderate=None, *, questions=None, **replies):
    """Builds the real agents, each with a scripted model, and puts them behind POST /chat.

    Pass `settings` to add the guardrails those settings ask for (Lesson 3), and `moderate`
    to stand in for the moderation model.

    Returns the orchestrator and the scripted models by name, so a test can read what
    each model was sent.
    """
    names = ["weather", "farm_context", "knowledge", "advisory"]
    models = {name: ScriptedChatModel(replies=list(replies.get(name, []))) for name in names}
    models["ask_first"] = ScriptedChatModel(replies=questions if questions is not None else [question_details()])
    models["orchestrator"] = ScriptedOrchestratorModel(
        replies=list(replies.get("orchestrator", [])), question_model=models["ask_first"],
    )
    fieldsat = asyncio.run(load_fake_fieldsat())
    specialist_guards = specialist_guardrails(settings) if settings else []
    agent = build_orchestrator(
        models["orchestrator"],
        fieldsat,
        build_weather_agent(models["weather"], fieldsat, specialist_guards),
        build_farm_context_agent(models["farm_context"], fieldsat, specialist_guards),
        build_fieldoracle_agent(models["knowledge"], vector_store),
        build_advisory_agent(models["advisory"], advisory_guardrails(settings) if settings else []),
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
        guardrails=orchestrator_guardrails(settings, moderate) if settings else [],
    )
    service = ChatService(agent)
    app.dependency_overrides[get_chat_service] = lambda: service
    return agent, models


def chat(client, message, user_id="farmer-001", thread_id=None):
    return client.post("/chat", json={"message": message, "user_id": user_id, "thread_id": thread_id}).json()


def chat_state(agent, reply):
    key = checkpoint_thread_id(reply["user_id"], reply["thread_id"])
    return agent.get_state({"configurable": {"thread_id": key}}).values


FIELD_STATE = {
    "questions": [question_details("field_state", "Minneriya")],
    "orchestrator": [
        calls(("save_requirements", REQUIREMENTS)),
        calls(("ask_farm_context_agent", {"task": "NDVI trend over 14 days"}),
              ("ask_weather_agent", {"task": "Rain last week and next 48 hours"})),
        AIMessage(content="Your field got less green in the last two weeks, and more heavy rain is coming."),
    ],
    "farm_context": [
        calls(("get_satellite_analysis", {"field_id": MINNERIYA, "comparison_days": 14})),
        AIMessage(content="NDVI fell 15.2% in 14 days."),
    ],
    "weather": [
        calls(("get_weather_context", {"field_id": MINNERIYA})),
        AIMessage(content="46 mm of rain expected in 48 hours."),
    ],
}


def test_field_state_question_calls_two_specialists_in_parallel(client, vector_store):
    _, models = use_orchestrator(vector_store, **FIELD_STATE)

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["tools_called"] == ["save_requirements", "ask_farm_context_agent", "ask_weather_agent"]
    assert body["status"] == "answered"
    assert body["answer"].startswith("Your field got less green")
    assert models["ask_first"].calls == 1


def test_knowledge_question_returns_fieldoracle_citations(client, vector_store):
    upload(client, "fertiliser_subsidy_circular_2026.pdf", "policy")
    first = next(iter(vector_store.store))
    use_orchestrator(
        vector_store,
        questions=[question_details("knowledge")],
        orchestrator=[
            calls(("ask_knowledge_agent", {"question": "When do fertiliser subsidy claims close?"})),
            AIMessage(content=f"Claims close on 15 November 2026. [{first}]"),
        ],
        knowledge=[
            calls(("search_knowledge", {"query": "subsidy claim deadline", "category": "policy"})),
            calls(("CitedAnswer", {"found": True, "sentences": [
                {"sentence": "Claims close on 15 November 2026.", "citations": [first]},
            ]})),
        ],
    )

    body = chat(client, "When do subsidy claims close?")

    assert body["status"] == "answered"
    assert body["tools_called"] == ["ask_knowledge_agent"]
    assert body["findings"] == {
        "knowledge": {
            "summary": f"Claims close on 15 November 2026. [{first}]",
            "data": {"found": True, "citations": [first]},
        }
    }


def test_a_failing_specialist_does_not_end_the_chat(client, vector_store):
    use_orchestrator(
        vector_store,
        questions=[question_details("field_state", "Minneriya")],
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain last week"})),
            AIMessage(content="The weather data is unavailable right now."),
        ],
        weather=[],  # the scripted model has no replies, so the Weather Agent raises
    )

    body = chat(client, "Has it rained on my Minneriya field?")

    assert body["answer"] == "The weather data is unavailable right now."
    assert body["findings"]["weather"]["summary"].startswith("This agent failed")
    assert body["findings"]["weather"]["data"] == {}


def test_follow_up_keeps_the_conversation(client, vector_store):
    agent, _ = use_orchestrator(
        vector_store,
        questions=[question_details(), question_details()],
        orchestrator=[
            calls(("list_fields", {})),
            AIMessage(content="Minneriya Paddy Fields is the one I know."),
            AIMessage(content="Thanks, I will use SL-PADDY-MINNERIYA."),
        ],
    )

    first = chat(client, "Which fields do I have?")
    second = chat(client, "Minneriya", thread_id=first["thread_id"])

    assert first["tools_called"] == ["list_fields"]
    assert second["tools_called"] == []
    messages = chat_state(agent, first)["messages"]
    assert [m.text for m in messages if m.type == "human"] == ["Which fields do I have?", "Minneriya"]


@pytest.mark.parametrize(
    ("message", "details", "question"),
    [
        ("Should I spray?", question_details("farm_decision"), "Which field is this about?"),
        ("Should I spray for leaf blast?", question_details("farm_decision", "Minneriya", "leaf blast"),
         "Which field is this about?"),
        ("Should I spray on my Minneriya field?", question_details("farm_decision", "Minneriya", "leaf blast"),
         "What problem are you seeing in the field?"),
        ("Has it rained?", question_details("field_state"), "Which field is this about?"),
        ("Should I sell my harvest now or wait?", question_details("sell_or_wait"), "Which field is this about?"),
    ],
)
def test_ask_first_returns_one_question_before_any_tool(client, vector_store, message, details, question):
    _, models = use_orchestrator(
        vector_store,
        questions=[details],
        orchestrator=[
            calls(("ask_weather_agent", {"task": "Rain last week"})),
        ],
    )

    response = client.post("/chat", json={"message": message, "user_id": "farmer-ask-first-new"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_clarification"
    assert body["answer"] == question
    assert UUID(body["thread_id"]).version == 4
    assert body["tools_called"] == []
    assert body["findings"] == {}
    assert models["ask_first"].calls == 1
    assert all(model.calls == 0 for name, model in models.items() if name != "ask_first")


def test_pending_clarification_is_checkpointed_for_one_farmer_and_thread(client, vector_store):
    agent, _ = use_orchestrator(
        vector_store,
        questions=[question_details("farm_decision"), question_details(), question_details()],
        orchestrator=[AIMessage(content="Hello!"), AIMessage(content="Hello!")],
    )

    first = chat(client, "Should I spray?")
    fresh = chat(client, "Hello")
    other_farmer = chat(client, "Hello", user_id="farmer-002", thread_id=first["thread_id"])

    assert first["status"] == "needs_clarification"
    assert "pending_clarification" not in first
    assert chat_state(agent, first)["pending_clarification"] == {
        "original_message": "Should I spray?",
        "question_kind": "farm_decision",
        "field_id": None,
        "problem": None,
        "requested_detail": "field",
        "question_count": 1,
        "field_from_saved": False,
    }
    assert fresh["thread_id"] != first["thread_id"]
    assert "pending_clarification" not in chat_state(agent, fresh)
    assert other_farmer["thread_id"] == first["thread_id"]
    assert "pending_clarification" not in chat_state(agent, other_farmer)


def test_pending_clarification_saves_guarded_message_and_known_field(client, vector_store):
    agent, _ = use_orchestrator(
        vector_store,
        settings=Settings(_env_file=None, guardrails=True),
        questions=[question_details("farm_decision", MINNERIYA, "leaf blast")],
    )

    reply = chat(client, f"Should I spray {MINNERIYA}? My number is 077 123 4567.")

    assert chat_state(agent, reply)["pending_clarification"] == {
        "original_message": f"Should I spray {MINNERIYA}? My number is [REDACTED_PHONE].",
        "question_kind": "farm_decision",
        "field_id": MINNERIYA,
        "problem": None,
        "requested_detail": "problem",
        "question_count": 1,
        "field_from_saved": False,
    }


def test_unclear_clarification_keeps_the_known_problem_and_counts_the_repeat(client, vector_store):
    agent, models = use_orchestrator(
        vector_store,
        settings=Settings(_env_file=None, guardrails=True),
        questions=[question_details("farm_decision", problem="leaf blast"), question_details(problem="brown spots")],
    )

    first = chat(client, "Should I spray for leaf blast?")
    second = chat(client, "I see brown spots. My number is 077 123 4567.", thread_id=first["thread_id"])

    assert second["status"] == "needs_clarification"
    assert second["answer"] == "Which field is this about?"
    assert second["tools_called"] == []
    pending = chat_state(agent, second)["pending_clarification"]
    assert pending["problem"] == "leaf blast"
    assert pending["question_count"] == 2
    assert models["orchestrator"].calls == 0
    assert models["ask_first"].received[-1][-1].text == "I see brown spots. My number is [REDACTED_PHONE]."


@pytest.mark.parametrize(
    ("last_reply", "last_details", "answer"),
    [
        pytest.param(
            "I'm still not sure", question_details(),
            "The field is still unknown, so I cannot give field-specific advice.", id="field-still-missing",
        ),
        pytest.param(
            "Minneriya", question_details(field_id="Minneriya"),
            "The problem is still unknown, so I cannot give advice on what action to take.",
            id="field-resolved-on-last-reply",
        ),
    ],
)
def test_incomplete_reply_after_two_clarifications_ends_the_sequence(
    client, vector_store, last_reply, last_details, answer,
):
    agent, models = use_orchestrator(
        vector_store,
        questions=[
            question_details("farm_decision"), question_details(), last_details, question_details("field_state"),
        ],
    )

    first = chat(client, "Should I spray?")
    thread_id = first["thread_id"]
    second = chat(client, "I don't know", thread_id=thread_id)
    assert first["status"] == second["status"] == "needs_clarification"
    assert chat_state(agent, second)["pending_clarification"]["question_count"] == 2

    response = client.post("/chat", json={"message": last_reply, "user_id": "farmer-001", "thread_id": thread_id})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == answer
    assert body["thread_id"] == thread_id
    assert body["tools_called"] == []
    assert body["findings"] == {}
    assert chat_state(agent, body).get("pending_clarification") is None
    assert all(model.calls == 0 for name, model in models.items() if name != "ask_first")

    later = chat(client, "Is my field stressed?", thread_id=thread_id)
    assert later["status"] == "needs_clarification"
    pending = chat_state(agent, later)["pending_clarification"]
    assert pending["original_message"] == "Is my field stressed?"
    assert pending["question_count"] == 1


def test_flagged_clarification_reply_preserves_the_pending_request(client, vector_store):
    async def flag_reply(message: str) -> bool:
        return message == "Blocked reply"

    agent, models = use_orchestrator(
        vector_store,
        settings=Settings(_env_file=None, guardrails=True),
        moderate=flag_reply,
        questions=[question_details("farm_decision")],
    )

    first = chat(client, "Should I spray?")
    original_pending = chat_state(agent, first)["pending_clarification"]
    second = chat(client, "Blocked reply", thread_id=first["thread_id"])

    assert second["answer"] == REFUSAL
    assert second["guardrails"] == ["input_flagged"]
    assert second["tools_called"] == []
    assert chat_state(agent, second)["pending_clarification"] == original_pending
    assert models["ask_first"].calls == 1


# Central memory


def test_specialists_read_the_requirements_and_write_findings(client, vector_store):
    _, models = use_orchestrator(vector_store, **FIELD_STATE)

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["requirements"] == REQUIREMENTS
    # Each finding is the specialist's summary, plus FieldSat's reply as data.
    assert body["findings"]["weather"]["summary"] == "46 mm of rain expected in 48 hours."
    assert body["findings"]["weather"]["data"]["rainfall_last_7_days_mm"] == 112.0
    assert body["findings"]["farm_context"]["summary"] == "NDVI fell 15.2% in 14 days."
    assert body["findings"]["farm_context"]["data"]["field_id"] == MINNERIYA
    # The Weather Agent saw the saved requirements above the task, not the farmer's chat.
    task = models["weather"].received[0][-1].text
    assert task.startswith(f"Field: {MINNERIYA} (paddy)")
    assert task.endswith("Rain last week and next 48 hours")


def test_a_new_message_clears_findings_but_keeps_requirements(client, vector_store):
    replies = dict(FIELD_STATE)
    replies["questions"] = FIELD_STATE["questions"] + [question_details("knowledge")]
    replies["orchestrator"] = FIELD_STATE["orchestrator"] + [
        calls(("ask_knowledge_agent", {"question": "When is the first top dressing due?"})),
        AIMessage(content="The knowledge base does not say."),
    ]
    replies["knowledge"] = [
        calls(("search_knowledge", {"query": "first top dressing"})),
        calls(("CitedAnswer", {"found": False, "sentences": []})),
    ]
    use_orchestrator(vector_store, **replies)

    first = chat(client, "Is my Minneriya field stressed?")
    second = chat(client, "When is the first top dressing due?", thread_id=first["thread_id"])

    assert second["findings"] == {
        "knowledge": {"summary": "The knowledge base does not cover this.", "data": {"found": False, "citations": []}}
    }
    assert second["requirements"] == REQUIREMENTS


def test_top_dressing_uses_the_saved_field_in_a_new_thread(client, vector_store):
    replies = dict(FIELD_STATE)
    replies["questions"] = FIELD_STATE["questions"] + [question_details("knowledge"), question_details()]
    replies["orchestrator"] = FIELD_STATE["orchestrator"] + [
        calls(("ask_knowledge_agent", {"question": f"When is the first top dressing due on {MINNERIYA}?"})),
        AIMessage(content="I don't have a top dressing date for your Minneriya field."),
        AIMessage(content="Hello."),
    ]
    replies["knowledge"] = [calls(("CitedAnswer", {"found": False, "sentences": []}))]
    _, models = use_orchestrator(vector_store, **replies)

    first = chat(client, "Is my Minneriya field stressed?")
    top_dressing = chat(client, "When is the first top dressing due?")
    chat(client, "Hi", user_id="farmer-002")

    assert first["requirements"]["field_id"] == MINNERIYA
    assert top_dressing["thread_id"] != first["thread_id"]
    assert top_dressing["status"] == "answered"
    assert top_dressing["answer"] == "I don't have a top dressing date for your Minneriya field."
    assert top_dressing["tools_called"] == ["ask_knowledge_agent"]
    router_prompt, router_request = models["orchestrator"].received[-3]
    assert f"This farmer's saved field is {MINNERIYA} (paddy)" in router_prompt.text
    assert f'"field_id": "{MINNERIYA}"' in router_request.text
    assert MINNERIYA in models["knowledge"].received[0][-1].text
    assert "This farmer's saved field" not in models["orchestrator"].received[-1][0].text


def test_saved_field_only_fills_the_current_farmers_missing_field(client, vector_store):
    different_field = "SL-PADDY-POOR"
    replies = dict(FIELD_STATE)
    replies["questions"] = FIELD_STATE["questions"] + [
        question_details("farm_decision"),
        question_details("farm_decision"),
        question_details("farm_decision", different_field),
        question_details(field_id=different_field, problem="leaf blast"),
    ]
    replies["orchestrator"] = FIELD_STATE["orchestrator"] + [AIMessage(content="I have the field and problem.")]
    agent, models = use_orchestrator(vector_store, **replies)

    chat(client, "Is my Minneriya field stressed?")
    saved = chat(client, "Should I spray?")
    other = chat(client, "Should I spray?", user_id="farmer-002")
    explicit = chat(client, f"Should I spray {different_field}?")

    assert saved["status"] == other["status"] == explicit["status"] == "needs_clarification"
    assert saved["answer"] == explicit["answer"] == "What problem are you seeing in the field?"
    assert other["answer"] == "Which field is this about?"
    assert saved["tools_called"] == other["tools_called"] == explicit["tools_called"] == []
    assert chat_state(agent, saved)["pending_clarification"]["field_id"] == MINNERIYA
    assert chat_state(agent, other)["pending_clarification"]["field_id"] is None
    assert chat_state(agent, explicit)["pending_clarification"]["field_id"] == different_field

    continued = chat(client, f"Leaf blast on {different_field}.", thread_id=saved["thread_id"])

    assert continued["status"] == "answered"
    assert continued["thread_id"] == saved["thread_id"]
    assert f'"field_id": "{different_field}"' in models["orchestrator"].received[-1][-1].text


# The Advisory Agent


@pytest.mark.parametrize("clarified", [False, True], ids=["direct", "same-thread-clarifications"])
def test_a_decision_ends_with_the_advisory_agent(client, vector_store, clarified):
    upload(client, "paddy_cultivation_guide.pdf", "cultivation_guide")
    passage = next(iter(vector_store.store))
    problem = "Leaf blast" if clarified else "leaf blast"
    timeframe = "now" if clarified else "this week"
    decision = f"Should the farmer spray fungicide {timeframe}?"
    questions = [question_details("farm_decision", "Minneriya", problem)]
    if clarified:
        questions = [
            question_details("farm_decision"),
            question_details(field_id="Minneriya"),
            question_details(problem=problem),
        ]
    agent, models = use_orchestrator(
        vector_store,
        questions=questions,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "problem": problem, "timeframe": timeframe})),
            calls(("ask_farm_context_agent", {"task": "NDVI trend over 14 days"}),
                  ("ask_weather_agent", {"task": "Rain last week and next 48 hours"}),
                  ("ask_knowledge_agent", {"question": "When should paddy be sprayed?"})),
            calls(("ask_advisory_agent", {"decision": decision})),
        ],
        farm_context=FIELD_STATE["farm_context"],
        weather=FIELD_STATE["weather"],
        knowledge=[
            calls(("search_knowledge", {"query": "spraying paddy rain"})),
            calls(("CitedAnswer", {"found": True, "sentences": [
                {"sentence": "Do not spray before rain.", "citations": [passage]},
            ]})),
        ],
        advisory=[AIMessage(content=f"Wait. Heavy rain is expected (weather) and spray washes off [{passage}].")],
    )

    if clarified:
        first = chat(client, "Should I spray?")
        assert chat_state(agent, first)["pending_clarification"]["question_count"] == 1
        second = chat(client, "Minneriya", thread_id=first["thread_id"])
        for response in (first, second):
            assert response["status"] == "needs_clarification"
            assert response["thread_id"] == first["thread_id"]
            assert response["tools_called"] == []
            assert response["findings"] == {}
        assert first["answer"] == "Which field is this about?"
        assert second["answer"] == "What problem are you seeing in the field?"
        pending = chat_state(agent, second)["pending_clarification"]
        assert pending["field_id"] == "Minneriya"
        assert pending["requested_detail"] == "problem"
        assert pending["question_count"] == 2
        assert all(model.calls == 0 for name, model in models.items() if name != "ask_first")

        body = chat(client, "Leaf blast", thread_id=first["thread_id"])

        assert body["thread_id"] == first["thread_id"]
        assert models["ask_first"].calls == 3
        for received, asked, reply in zip(
            models["ask_first"].received[1:], (first, second), ("Minneriya", "Leaf blast"), strict=True,
        ):
            assert [message.text for message in received[1:]] == ["Should I spray?", asked["answer"], reply]
        routing_message = models["orchestrator"].received[0][-1].text
        assert '"original_message": "Should I spray?"' in routing_message
        assert '"field_id": "Minneriya"' in routing_message
        assert '"problem": "Leaf blast"' in routing_message
        state = chat_state(agent, body)
        assert state.get("pending_clarification") is None
        assert "resolved_question" not in state
        assert [m.text for m in state["messages"] if m.type == "human"] == ["Should I spray?", "Minneriya", "Leaf blast"]
    else:
        body = chat(client, "Should I spray my Minneriya field for leaf blast this week?")

    assert body["status"] == "answered"
    assert body["requirements"]["field_id"] == MINNERIYA
    assert body["requirements"]["problem"] == problem
    assert body["tools_called"] == [
        "save_requirements", "ask_farm_context_agent", "ask_weather_agent", "ask_knowledge_agent", "ask_advisory_agent",
    ]
    # return_direct: the Advisory Agent's answer is the reply, with no extra orchestrator turn.
    assert body["answer"] == f"Wait. Heavy rain is expected (weather) and spray washes off [{passage}]."
    assert models["orchestrator"].calls == 3
    # The Advisory Agent was sent the decision and all three findings from central memory.
    sent = models["advisory"].received[0][-1].text
    assert f"Decision to make: {decision}" in sent
    assert f"Field: {MINNERIYA} (paddy)" in sent
    assert f"Farmer's problem: {problem}" in sent
    # Each finding arrives as its summary, then its data as JSON.
    assert "farm_context:\nNDVI fell 15.2% in 14 days.\nData: {" in sent
    assert '"ndvi_change_percentage": -15.2' in sent
    assert "weather:\n46 mm of rain expected in 48 hours.\nData: {" in sent
    assert '"heavy_rain_expected": true' in sent
    assert f"knowledge:\nDo not spray before rain. [{passage}]" in sent


def test_advisory_receives_poor_satellite_evidence_and_field_inspection_guidance(client, vector_store):
    field_id = POOR_SATELLITE["field_id"]
    decision = f"Should I spray fungicide on {field_id} this week for leaf blast?"
    requirements = {"field_id": field_id, "crop": "paddy", "problem": "leaf blast", "timeframe": "this week"}
    _, models = use_orchestrator(
        vector_store,
        questions=[question_details("farm_decision", field_id, "leaf blast")],
        orchestrator=[
            calls(("save_requirements", requirements)),
            calls(("ask_farm_context_agent", {"task": "Check satellite data quality."})),
            calls(("ask_advisory_agent", {"decision": decision})),
        ],
        farm_context=[
            calls(("get_satellite_analysis", {"field_id": field_id, "comparison_days": 14})),
            AIMessage(content="Satellite report received."),
        ],
        advisory=[AIMessage(content="Wait.")],
    )

    chat(client, decision)

    system, task = models["advisory"].received[0]
    assert system.text == ADVISORY_PROMPT
    assert "If satellite evidence is poor or unreliable, explain the limitation" in system.text
    assert "inspect the crop in the field before acting" in system.text
    assert "Never diagnose a pest or a disease from satellite or weather numbers" in system.text
    data = next(line.removeprefix("Data: ") for line in task.text.splitlines() if line.startswith("Data: "))
    assert json.loads(data) == POOR_SATELLITE
