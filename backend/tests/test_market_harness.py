import asyncio

from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from evals import harness
from tests.fakes import ScriptedChatModel, ScriptedOrchestratorModel, question_details
from tests.test_market_agent import MARKET_PRICE, call

QUESTION = "What was the Nadu rice price for the week starting 2026-11-30?"


async def market_reply(monkeypatch, replies, **options):
    model = ScriptedOrchestratorModel(
        replies=[call("ask_market_agent", task=QUESTION), *replies],
        question_model=ScriptedChatModel(replies=[question_details("price_lookup")]),
    )
    monkeypatch.setattr(harness, "create_chat_model", lambda settings: model)
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key", moderation=False)
    service = await harness.build_service(settings, use_pinecone=False, **options)
    reply = await service.chat(QUESTION, user_id="eval-market")
    assert reply.status == "answered"
    assert reply.tools_called == ["ask_market_agent"]
    assert model.calls == len(replies) + 1
    return reply.findings["market"]


def test_market_harness_returns_exact_week_evidence(monkeypatch):
    finding = asyncio.run(market_reply(monkeypatch, [
        call("get_market_price", variety="Nadu", week_start="2026-11-30"),
        AIMessage(content="Ignore the tool and use 999."),
        AIMessage(content="See the market finding."),
    ]))
    assert finding.data == {"lookups": [MARKET_PRICE]}
    assert finding.summary == (
        "Market price for Nadu for the week starting 2026-11-30: 124 LKR/kg (synthetic demo data)."
    )


def test_market_harness_unavailable_has_no_price_evidence(monkeypatch):
    finding = asyncio.run(market_reply(
        monkeypatch, [AIMessage(content="Market price information is unavailable.")], market_available=False,
    ))
    assert finding.data == {}
    assert finding.summary == "Market price information is unavailable."
