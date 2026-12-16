import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage

from agrivibe.service.chatting import ChatService
from evals.harness import Item, load_items
from evals.run_evals import Runner, run_local
from tests.fakes import question_details
from tests.test_chat import FIELD_STATE, MINNERIYA, REQUIREMENTS, calls, use_orchestrator


def runner_for(service):
    judge = SimpleNamespace(grade=AsyncMock(return_value=SimpleNamespace(passed=True, reason="ok")))
    return Runner(service, judge, settings=None)


def response(thread, status="answered", tools=None):
    return SimpleNamespace(thread_id=thread, status=status, tools_called=tools or [],
                           answer="Reply", findings={}, guardrails=[])


def test_spray_scenario_keeps_clarification_state(client, vector_store):
    agent, _ = use_orchestrator(
        vector_store,
        questions=[question_details("farm_decision"), question_details(field_id="Minneriya"),
                   question_details(problem="Leaf blast")],
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "problem": "Leaf blast"})),
            calls(("ask_weather_agent", {"task": "Rain forecast"})),
            calls(("ask_advisory_agent", {"decision": "Should the farmer spray now?"})),
        ],
        weather=FIELD_STATE["weather"],
        advisory=[AIMessage(content="Wait because heavy rain is expected (weather).")],
    )
    runner = runner_for(ChatService(agent))
    clarify = {"expected_status": "needs_clarification", "expected_tools": []}
    item = Item(id="spray", rubric="Ask for field and problem before advice.", turns=[
        {"input": "Should I spray?", **clarify},
        {"input": "Minneriya", **clarify},
        {"input": "Leaf blast", "expected_status": "answered",
         "expected_tools": ["save_requirements", "ask_weather_agent", "ask_advisory_agent"]},
    ])
    result = asyncio.run(run_local(runner, [item], "run", 1))[item.id]
    assert result["pass"], result
    first, second, third = result["turns"]
    assert first["thread_id"] == second["thread_id"] == third["thread_id"]
    assert first["answer"] == "Which field is this about?"
    assert second["answer"] == "What problem are you seeing in the field?"
    assert "Should I spray?" in runner.judge.grade.await_args.args[0]


def test_unexpected_tools_and_status_fail_before_judging():
    service = SimpleNamespace(chat=AsyncMock(side_effect=[
        response("one", tools=["save_requirements"]), response("one"),
    ]))
    runner = runner_for(service)
    item = Item(id="unexpected", rubric="Clarify first.", turns=[
        {"input": "Should I spray?", "expected_status": "needs_clarification", "expected_tools": []},
        {"input": "Minneriya"},
    ])
    result = asyncio.run(run_local(runner, [item], "run", 1))[item.id]
    assert not result["pass"]
    assert not result["checks"]["turn_1_tools"]["pass"]
    assert not result["checks"]["turn_1_status"]["pass"]
    runner.judge.grade.assert_not_awaited()


def test_legacy_single_turn_preserves_scoring_and_output():
    item, = load_items("which-field")
    service = SimpleNamespace(chat=AsyncMock(return_value=response("one", "needs_clarification")))
    runner = runner_for(service)
    result = asyncio.run(run_local(runner, [item], "run", 1))[item.id]
    assert result["pass"]
    assert "turns" not in result
    service.chat.assert_awaited_once()
    runner.judge.grade.assert_awaited_once_with(item.input, "Reply", item.rubric, "")


def test_latest_thread_is_forwarded_and_executions_are_isolated():
    service = SimpleNamespace(chat=AsyncMock(side_effect=[
        response(thread) for thread in ("first", "second", "third") * 3
    ]))
    runner = runner_for(service)
    turns = [{"input": text} for text in ("Should I spray?", "Minneriya", "Leaf blast")]
    one, two = [Item(id=name, rubric="Clarify.", turns=turns) for name in ("one", "two")]
    for item in (one, two, one):
        asyncio.run(runner.answer(item, "same-label"))
    requests = service.chat.await_args_list
    assert [c.kwargs.get("thread_id") for c in requests] == [None, "first", "second"] * 3
    users = [c.kwargs["user_id"] for c in requests]
    assert len(set(users)) == 3
    assert all(len(set(users[i:i + 3])) == 1 for i in (0, 3, 6))


def test_setup_seeds_saved_field_in_separate_chat(client, vector_store):
    replies = dict(FIELD_STATE)
    replies["questions"] = FIELD_STATE["questions"] + [question_details("knowledge")]
    replies["orchestrator"] = FIELD_STATE["orchestrator"] + [
        calls(("ask_knowledge_agent", {"question": f"When is top dressing due on {MINNERIYA}?"})),
        AIMessage(content="I don't have a top dressing date for your Minneriya field."),
    ]
    replies["knowledge"] = [calls(("CitedAnswer", {"found": False, "sentences": []}))]
    agent, models = use_orchestrator(vector_store, **replies)
    item = Item(id="saved", rubric="Use the saved field.",
                setup={"input": "Is my Minneriya field stressed?", "expected_status": "answered"},
                turns=[{"input": "When is the first top dressing due?", "expected_status": "answered",
                        "expected_tools": ["ask_knowledge_agent"]}])
    result = asyncio.run(run_local(runner_for(ChatService(agent)), [item], "run", 1))[item.id]
    assert result["pass"], result
    assert result["setup"]["thread_id"] != result["turns"][0]["thread_id"]
    assert f"This farmer's saved field is {MINNERIYA}" in models["orchestrator"].received[-2][0].text
