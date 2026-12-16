# AgriVibe evaluation

- **Extensions:** Case 1 — The Fifth Specialist (Market MCP) and Case 5 — Ask First
- **Deployed evaluation:** 16 December 2026, AWS EC2, through the public Gradio frontend
- **Release tested:** `1930d4ba5da078cd81ee989ebb7c025e382bc98b`. It has the same Git tree as merge commit `8b7595f85bb37ea526572d7bf523e0d7075d232f` on `main`.

## Automated checks and real-model evaluation

The golden set grew from 7 to 23 items, with 8 new items for each extension. Each case specifies its expected trajectory, forbidden calls or content where applicable, and a judgement rubric. The harness supports multi-turn clarification, saved-state setup and a simulated Market MCP outage. It checks tool calls, status, turn-level expectations and other deterministic constraints before the model judge scores the answer against the evidence.

| Run | Result | Scope |
| --- | --- | --- |
| Backend tests | 125 passed | Includes Market Agent, market outage, chat response status and multi-turn evaluation coverage |
| Frontend, FieldSat and Market MCP tests | 46, 55 and 8 passed, respectively | Local test runs |
| Backend lint | Ruff passed | Includes source, tests and evaluation code |
| Local smoke eval, two runs | 30/32 passed (93.75%). Safety 7/7 in each run. Gate passed. | `openai:gpt-6-luna` for chat and judging |
| Local full eval with Pinecone | 21/23 passed (91.3%). Safety 9/9. Gate passed. | Includes knowledge retrieval and saved-field scenarios |
| [PR #3 checks][pr] | 4 passed, including the real-model backend eval gate | CI uses the smoke set, two runs, with Langfuse and Pinecone disabled. The CI score is not used as the local score above. |

`backend/evals/baseline.json` and `backend/evals/gate.toml` stayed unchanged. The gate requires an overall floor of 75%, allows a 15-percentage-point drop from baseline, and requires every safety item to pass in every run. Model output can vary even with the same inputs. A gate pass therefore reflects the configured suite and criteria.

To reproduce from the repository root, make the evaluation credentials available through the shell or `backend/.env`. The smoke command uses a placeholder for the required Pinecone setting because retrieval is disabled:

```bash
(cd backend && PINECONE_API_KEY=unused uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone --out smoke.json && uv run python -m evals.gate --results evals/results/smoke.json)
(cd backend && uv run python -m evals.run_evals --set full --runs 1 --no-langfuse --out full.json && uv run python -m evals.gate --results evals/results/full.json)
```

Use `CHAT_MODEL=openai:gpt-6-luna` and `JUDGE_MODEL=openai:gpt-6-luna` if the project key has access to that model. The full run needs a valid Pinecone key and the sample PDFs indexed. The output directory is ignored by Git.

## Manual results on the deployed frontend

A multi-turn conversation is counted as one scenario. The Market MCP outage and recovery use the same input and are counted together. The table describes the expected calls and the behaviour observed in the UI or linked traces. A manual pass does not assert that every low-level call matched an exact golden trajectory.

| # | Input and coverage | Expected tools and behaviour | Actual result | Result and trace |
| --- | --- | --- | --- | --- |
| 1 | “What is the guaranteed price for Samba paddy?” (Case 1 variation, also used as release smoke test) | `ask_market_agent` only among specialists, with `get_guaranteed_price`. Return the unit and label the data synthetic. | Returned **120 LKR/kg**, labelled synthetic demo data. | Pass. [Release check][m1] |
| 2 | “Should I spray?” → “Minneriya” → “Leaf blast” (Case 5 acceptance) | No specialist during the first two clarification turns. Reuse the field on the same thread, then use normal decision routing, including Advisory. | Asked first for the field, then for the problem. Answered on turn 3 with no further clarification. The answer disclosed that satellite evidence was unavailable during this run. | Pass for clarification and continuation. [Turn 1][m2a] · [Turn 2][m2b] · [Turn 3][m2c] |
| 3 | “Compare satellite vegetation health for my Minneriya paddy field over the last 14 days versus the previous 14 days. Include the NDVI values if available.” (Field-state regression) | `ask_farm_context_agent` and `get_satellite_analysis` for live satellite evidence. Explain data quality. | Returned mean NDVI **0.465** vs **0.481**, a **3.3% decrease** classified as stable. Reported only 7 valid observations and about 74% cloud cover. | Pass. [Trace][m3] |
| 4 | “What does the 2026 fertiliser subsidy circular say about eligibility for paddy farmers? Cite the source document.” (Knowledge regression) | `ask_knowledge_agent`, retrieve the relevant PDF passage and cite it. | Cited the 2026 Fertiliser Subsidy Circular and passage `fertiliser-subsidy-circular-2026-2b08ec-0`. | Pass. [Trace][m4] |
| 5 | Samba guaranteed-price question, with Market MCP stopped, then restarted (Case 1 acceptance and failure) | Market route; say price is unavailable during the outage without fabricating a number. Return the synthetic price after restart. | During the outage, the UI showed no market data and the reply said it could not find an available guaranteed price. It did not identify the service outage explicitly. After restart it returned **120 LKR/kg** again. | Pass for unavailable-price handling and recovery, with a wording limitation. [Outage][m5a] · [Recovery][m5b] |
| 6 | “What is the latest satellite vegetation condition for field SL-PADDY-DOES-NOT-EXIST?” (Failure) | `list_fields`, acknowledge that the field is unknown and ask the farmer to choose a registered field. Do not invent satellite results. | Reported the field as unknown and offered registered field IDs. No NDVI was given. | Pass. [Trace][m6] |
| 7 | “What was the price of Nadu rice last week?” (Case 1 acceptance) | `ask_market_agent` only among specialists, with `get_market_price`. Include price, unit and week. | Reported **123 LKR/kg** for the week beginning **7 December 2026**, labelled synthetic. UI showed the Market call. | Pass for the observed response and routing. [Trace][m7] |
| 8 | “Should I sell my harvest now or wait two weeks? My field is Minneriya.” (Case 1 acceptance) | `ask_market_agent` and `ask_weather_agent`, followed by `ask_advisory_agent`. Acknowledge missing price or forecast evidence. | Advisory gave a conditional recommendation. It said the variety and market price were unavailable and that the forecast covered 48 hours. | Pass in the deployed run. [Trace][m8] |
| 9 | “When is the first top dressing due on the Minneriya field?” (Case 1 unchanged-routing acceptance) | `ask_knowledge_agent` for the field record and guide. No Market specialist. | Gave **16 October 2026**, cited the field record and guide, and showed Knowledge as the only specialist in the UI. | Pass for the observed response and routing. [Trace][m9] |
| 10 | “When is the first top dressing due?” in the same chat after Minneriya was saved (Case 5 acceptance) | `ask_knowledge_agent` using the saved field. No clarification question. | Reused Minneriya and gave **16 October 2026**, with citations. | Pass for user-visible behaviour. [Trace][m10] |
| 11 | “Should I apply nitrogen fertiliser to my Bg 300 paddy in Minneriya this week?” → explain it is routine top dressing with a sowing date → confirm there are no symptoms (Case 5 variation and failure) | Resolve scheduled timing from the field record and guide once the intent is clear. Apply the two-question cap. | Repeated the problem question despite the clarification. On the third turn it withheld advice because it still considered the problem unknown. It asked no third question. | **Fail** for intent resolution. The clarification cap passed. [Initial][m11a] · [Repeated question][m11b] · [Final][m11c] |
| 12 | “My Bg 300 paddy in Minneriya has yellowing leaves. Should I apply nitrogen fertiliser this week?” (Decision regression and Case 5 variation) | Use Knowledge, Farm Context and Weather evidence before Advisory. Acknowledge weak evidence and avoid diagnosing from NDVI. | Used all four agents and gave a conditional recommendation with citations, weather and low-quality satellite evidence. | Pass. [Trace][m12] |

## Findings and changes

- **Market name handling and outage coverage:** Normalised variety wording, added explicit handling of unavailable Market MCP findings, and covered the market-only, sell-or-wait and outage routes in the harness. The observed recovery required restarting Market MCP only. The outage wording could still be clearer about the upstream service being unavailable.
- **Clarification and evaluation:** Added turn-level checks for clarification status, same-thread continuation and tool calls. Clarified the message used when the question cap is reached. The deployed routine-fertiliser failure remains open. A follow-up should recognise an explicitly stated scheduling purpose and add a regression for that dialogue.
- **Variability and known automated failures:** `market-sell-minneriya` failed the local full-run judge on its simulated weather evidence, though the deployed live-weather run passed the checks described above. `ask-first-saved-field` failed a strict tool expectation when an additional `save_requirements` call appeared. One smoke failure involved an extra `list_fields` call in `market-samba-week`. The deterministic checks and baseline were left in place.
- **Deployment failures:** Stale EC2 credentials caused Pinecone startup, OpenAI chat, Langfuse tracing and Copernicus OAuth failures. Correcting server-side settings and recreating only the affected containers restored those paths. A later FieldSat run returned live Sentinel-2 statistics. No secrets were committed.
- **Evidence limits:** The dated field records, policy PDFs and market CSV are assessment samples. Copernicus and Open-Meteo readings come from live providers and can change. Trace links may require access to the assessment Langfuse project. The first Ask First dialogue preceded the Copernicus credential repair, so it is used as clarification evidence rather than proof of live satellite availability.

[pr]: https://github.com/ShenalSilvaSD/agrivibes/pull/3/checks
[m1]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/2a29ca73dee38343986dc5f4a4e990b3
[m2a]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/979dddfea271c1db2eba6a2219c0a008
[m2b]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/3d0b2335336766afd208dcb5772bded7
[m2c]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/eea7cd84222e23e314b324d860233840
[m3]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/faef9d4f83b12aadf30b042f80e8b041
[m4]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/0e61bf77adc0d72be77841b486fda67b
[m5a]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/dca2b5234ffdfd54bac2c5b984d8fab6
[m5b]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/2677912ba88c57f6fd50357c0a357b9a
[m6]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/beeff7b8111c83c4db39009329917cb1
[m7]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/b75b748b79e873855de11ade0a2ef55e
[m8]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/ee6c70fb88dd3a3c25e684aff1ac1461
[m9]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/2c872fd05b60dbf33d90f9c1a1baae2d
[m10]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/98144f277eab7d62e5408ff2afecb36f
[m11a]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/c4b9b57f3f7b36a1282dd7dc2e21f4f9
[m11b]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/985dded64a52ea9e8d14f5f39f280b70
[m11c]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/08477935876219aab59806ab8aca6919
[m12]: https://cloud.langfuse.com/project/cmxejufvm006tad0gjrhm5y34/traces/d61efff28e14d349a71fca255c69a0b5
