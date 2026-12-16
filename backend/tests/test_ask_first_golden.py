import asyncio

import pytest
from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from agrivibe.service.chatting import ChatService
from evals import harness
from evals.harness import deterministic_checks, load_items
from evals.run_evals import run_local
from tests.fakes import ScriptedChatModel, ScriptedOrchestratorModel, question_details
from tests.test_chat import FIELD_STATE, MINNERIYA, REQUIREMENTS, calls, use_orchestrator
from tests.test_eval_turns import runner_for
from tests.test_market_agent import call


def test_ask_first_dataset():
    items = load_items("full")
    assert len(items) == len({i.id for i in items}) == 23
    scenarios = load_items("case-5")
    assert len(scenarios) == 8
    for item in scenarios:
        assert item.turns and item.rubric and item.must_not_call
        for turn in item.turns:
            assert turn.expected_status in {"needs_clarification", "answered"}
            if turn.expected_status == "needs_clarification":
                assert turn.expected_tools == []


def evaluate(name, agent):
    item, = load_items(f"ask-first-{name}")
    runner = runner_for(ChatService(agent))
    result = asyncio.run(run_local(runner, [item], "offline", 1))[item.id]
    assert result["pass"], result
    assert len({turn["thread_id"] for turn in result["turns"]}) == 1
    return result


@pytest.mark.parametrize(("name", "questions", "problem"), [
    ("spray", [question_details("farm_decision"), question_details(field_id="Minneriya"),
               question_details(problem="Leaf blast")], "Leaf blast"),
    ("complete", [question_details("farm_decision", "Minneriya", "yellow leaves")], "yellow leaves"),
    ("combined-reply", [question_details("farm_decision"),
                        question_details(field_id="Minneriya", problem="yellow leaves")], "yellow leaves"),
])
def test_decision_after_required_details(client, vector_store, name, questions, problem):
    agent, _ = use_orchestrator(
        vector_store, questions=questions,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "problem": problem})),
            calls(("ask_weather_agent", {"task": "Rain forecast"}),
                  ("ask_knowledge_agent", {"question": "What guidance applies?"}),
                  ("ask_farm_context_agent", {"task": "Check field condition"})),
            calls(("ask_advisory_agent", {"decision": "Should the farmer act now?"})),
        ],
        weather=FIELD_STATE["weather"], farm_context=FIELD_STATE["farm_context"],
        knowledge=[calls(("CitedAnswer", {"found": False, "sentences": []}))],
        advisory=[AIMessage(content="Wait because heavy rain is expected (weather).")],
    )
    result = evaluate(name, agent)
    assert [t["status"] for t in result["turns"]] == ["needs_clarification"] * (len(questions) - 1) + ["answered"]
    item, = load_items(f"ask-first-{name}")
    for specialist in ("ask_weather_agent", "ask_knowledge_agent", "ask_farm_context_agent", "ask_advisory_agent"):
        incomplete = [tool for tool in result["tools"] if tool != specialist]
        assert not deterministic_checks(item, result["answer"], incomplete)["trajectory"][0]


@pytest.mark.parametrize(("name", "details", "missing"), [
    ("missing-field", question_details("farm_decision", problem="yellow leaves"), "field"),
    ("missing-problem", question_details("farm_decision", field_id="Minneriya"), "problem"),
])
def test_only_missing_detail_is_requested(client, vector_store, name, details, missing):
    agent, _ = use_orchestrator(vector_store, questions=[details])
    result = evaluate(name, agent)
    assert result["tools"] == []
    assert missing in result["answer"].lower()
    assert result["answer"].count("?") == 1


def test_cap_ends_with_a_limitation(client, vector_store):
    agent, _ = use_orchestrator(vector_store, questions=[
        question_details("farm_decision"), question_details(field_id="Minneriya"), question_details(),
    ])
    result = evaluate("question-cap", agent)
    assert [turn["status"] for turn in result["turns"]] == ["needs_clarification"] * 2 + ["answered"]
    assert all(turn["tools"] == [] for turn in result["turns"])
    answer = result["answer"].lower()
    assert "problem is still unknown" in answer
    assert "cannot give advice" in answer
    assert not any(phrase in answer for phrase in ("?", "i need", "tell me", "spray", "fungicide", "recommend"))
    item, = load_items("ask-first-question-cap")
    assert not deterministic_checks(item, "What symptoms do you see?", [])["no_forbidden_text"][0]


def test_saved_field_reaches_new_thread(client, vector_store):
    agent, models = use_orchestrator(
        vector_store, questions=FIELD_STATE["questions"] + [question_details("knowledge")],
        orchestrator=FIELD_STATE["orchestrator"] + [
            calls(("ask_knowledge_agent", {"question": "First top dressing for Minneriya?"})),
            AIMessage(content="The Minneriya records don't give a date."),
        ],
        farm_context=FIELD_STATE["farm_context"], weather=FIELD_STATE["weather"],
        knowledge=[calls(("CitedAnswer", {"found": False, "sentences": []}))],
    )
    result = evaluate("saved-field", agent)
    assert result["setup"]["thread_id"] != result["turns"][0]["thread_id"]
    assert "save_requirements" in result["setup"]["tools"]
    assert MINNERIYA in models["orchestrator"].received[-2][0].text


def test_price_needs_no_clarification(monkeypatch):
    item, = load_items("ask-first-price")
    turn, = item.turns
    assert turn.expected_status == "answered"
    assert turn.expected_tools == item.trajectory == ["ask_market_agent"]
    model = ScriptedOrchestratorModel(
        question_model=ScriptedChatModel(replies=[question_details("price_lookup")]),
        replies=[
            call("ask_market_agent", task=turn.input),
            call("get_guaranteed_price", variety="Samba"),
            AIMessage(content="Lookup complete."),
            AIMessage(content="Synthetic Samba guarantee: 120 LKR/kg."),
        ],
    )
    monkeypatch.setattr(harness, "create_chat_model", lambda settings: model)

    async def exercise():
        settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key", moderation=False)
        runner = runner_for(await harness.build_service(settings, use_pinecone=False))
        result = await run_local(runner, [item], "offline", 1)
        assert result[item.id]["pass"], result
        assert "120 LKR/kg" in runner.judge.grade.await_args.args[3]

    asyncio.run(exercise())
