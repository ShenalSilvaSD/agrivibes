import asyncio

import pytest
from fastmcp import Client
from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from evals import harness
from evals.run_evals import Runner
from tests.fakes import ScriptedChatModel, ScriptedOrchestratorModel, question_details
from tests.test_market_agent import call


def test_case_one_golden_items_parse_and_only_server_down_disables_market():
    items = harness.load_items("full")
    assert len({item.id for item in items}) == len(items)
    market = harness.load_items("case-1")
    assert {item.id for item in market} == {
        "market-nadu-week", "market-sell-minneriya", "market-top-dressing", "market-server-down",
        "market-samba-week", "market-guaranteed-price", "market-sell-samba", "market-missing-week",
    }
    assert [item.id for item in items if not item.market_available] == ["market-server-down"]
    assert all(item.trajectory and item.must_not_call and item.rubric for item in market)


@pytest.mark.parametrize("item_id", ["market-sell-minneriya", "market-sell-samba"])
def test_sell_requires_both_specialists_before_advisory(item_id):
    item, = harness.load_items(item_id)
    market, weather, advisory = "ask_market_agent", "ask_weather_agent", "ask_advisory_agent"

    def passes(*tools):
        checks = harness.deterministic_checks(item, "", ["save_requirements", *tools])
        return all(ok for ok, _ in checks.values())

    assert passes(market, weather, advisory)
    assert passes(weather, market, advisory)
    assert not passes(market, advisory)
    assert not passes(weather, advisory)
    assert not passes(market, weather)
    assert not passes(weather, advisory, market, advisory)


def test_market_outage_followed_by_healthy_samba_lookup(monkeypatch):
    outage, = harness.load_items("market-server-down")
    healthy, = harness.load_items("market-samba-week")
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key", moderation=False)

    def model(item, *steps):
        return ScriptedOrchestratorModel(
            question_model=ScriptedChatModel(replies=[question_details("price_lookup")]),
            replies=[call("ask_market_agent", task=item.input), *steps, AIMessage(content="See market evidence.")],
        )

    models = iter([
        model(healthy, call("get_market_price", variety="Samba", week_start="2026-11-30"),
              AIMessage(content="Lookup complete.")),
        model(outage),
    ])
    monkeypatch.setattr(harness, "create_chat_model", lambda settings: next(models))

    async def exercise():
        service = await harness.build_service(settings, use_pinecone=False)
        runner = Runner(service, judge=None, settings=settings)
        down = await runner.answer(outage, "same-run")
        up = await runner.answer(healthy, "same-run")
        assert down["tools"] == up["tools"] == ["ask_market_agent"]
        assert "Market price information is unavailable." in down["evidence"]
        assert "Data: {}" in down["evidence"]
        assert "Samba for the week starting 2026-11-30: 136 LKR/kg" in up["evidence"]

    asyncio.run(exercise())


def test_guaranteed_price_and_missing_week_with_service_available():
    async def exercise():
        async with Client(harness.fake_market()) as client:
            price = await client.call_tool("get_guaranteed_price", {"variety": "Nadu"})
            missing = await client.call_tool("get_market_price", {"variety": "Nadu", "week_start": "2026-10-26"})
            assert price.structured_content["guaranteed_price"] == 110
            assert missing.structured_content["status"] == "unavailable"
            assert "market_price" not in missing.structured_content

    asyncio.run(exercise())
