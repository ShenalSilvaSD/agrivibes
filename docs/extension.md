# Extension design

This release implements Case 1, The Fifth Specialist, and Case 5, Ask First. Both extend the existing FastAPI chat service and orchestrator. The frontend continues to send messages to `/chat` and keeps the returned `thread_id` for follow-up turns.

## Case 1: The Fifth Specialist

Farmers can ask for paddy prices or for help deciding when to sell. A price lookup needs a data source. A sell-or-wait decision also needs weather evidence and a recommendation that respects missing information.

The [Market MCP service](../market-mcp/src/market_mcp/server.py) reads the [synthetic price CSV](../market-mcp/data/prices.csv). It exposes `get_market_price` for a variety and week, and `get_guaranteed_price` for a variety. Responses carry the unit and synthetic-data provenance. The guarantees are sample data for evaluation.

The backend discovers both tool schemas at startup via [the MCP adapter](../backend/src/agrivibe/core/mcp.py). The [Market Agent](../backend/src/agrivibe/agents/market/agent.py) wraps the discovered tools, and the [orchestrator prompt](../backend/src/agrivibe/agents/orchestrator/prompts.py) routes calls as follows.

| Request | Specialist route |
| --- | --- |
| Price or guaranteed-price lookup | `ask_market_agent`. Field lookup and requirement saving are unnecessary. |
| Sell now or wait | `ask_market_agent` and `ask_weather_agent`, then `ask_advisory_agent` after the findings arrive. |
| Crop knowledge, field state or other farm decisions | Existing Knowledge, Farm Context, Weather and Advisory routes as applicable. |

A field name does not establish a rice variety. If it is unknown on a sell-or-wait turn, the Market request carries `variety_known=false`, and Advisory can give a qualified recommendation using the remaining evidence. It does not fabricate a price or extend a short forecast into a two-week forecast. If the service is unavailable at startup, discovery is bounded and the backend starts without its market tools. If it goes offline after startup, the lookup can return unavailable. The tested runtime outage recovered after restarting Market MCP.

**Alternatives and trade-off.** Reading the CSV directly in the backend would remove the network hop but would couple the agent to the file and its schema. Running Market as a separate Compose service makes its interface and outages testable independently, at the cost of another dependency and image. A real market feed would require provenance, freshness rules and validation beyond this synthetic demonstration.

## Case 5: Ask First

A vague decision question such as “Should I spray?” can cause the system to guess a field or run specialists prematurely. [Ask First middleware](../backend/src/agrivibe/agents/orchestrator/ask_first.py) runs after input guardrails and before the routing model. A structured model output classifies the request and extracts only explicit details. The [prerequisite rules](../backend/src/agrivibe/agents/orchestrator/prerequisites.py) decide whether to ask a follow-up.

| Request type | Required details before routing |
| --- | --- |
| Knowledge or price lookup | None |
| Field state, including local weather | Field |
| Sell now or wait | Field |
| Farm decision, such as whether to spray | Field and underlying problem |

The middleware asks one short question for the first missing detail. The chat service exposes `needs_clarification` and the same `thread_id`. The LangGraph checkpoint stores the original question, known details, missing detail and count for that thread. A reply resumes that question. A known saved field can satisfy the field prerequisite, and a new explicit field can replace the saved one for the current turn. After two clarification questions, the middleware gives a bounded response if a required detail is still unresolved.

**Alternatives and trade-off.** Letting the main agent infer missing context in its normal routing step would save one classification call but make it harder to prevent premature specialist calls. A structured extractor plus explicit prerequisite rules provides clearer tests and a hard turn cap. The classifier adds latency and can still categorise an ambiguous question differently across runs.

**Known limitations.** A routine fertiliser timing question can be classified as a decision requiring an underlying problem, even when the farmer says there are no symptoms. This was observed in the deployed manual test. The in-memory checkpoint and saved-farm store also lose their contents when the backend restarts. A follow-up would distinguish scheduled maintenance from symptom-driven advice and test that distinction before introducing persistent storage.

See the [architecture diagram](architecture.md) for service connections and the [evaluation report](evaluation.md) for traces, passes and observed failures.
