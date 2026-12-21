# AgriVibe

A multi-agent advisory application for paddy farming. This fork adds the **Market MCP specialist** (Case 1) and **Ask First** clarification flow (Case 5).

## Requirements

- Docker Engine or Docker Desktop with the Compose plugin.
- Python 3.12 and [uv](https://docs.astral.sh/uv/) for local development and tests.
- OpenAI API credentials with access to the selected model, a Pinecone project API key, and Copernicus Data Space OAuth client credentials.
- A Langfuse project and its key pair for trace capture.

## Run locally

From the repository root, create a local `.env` from the template on first setup:

```bash
cp .env.example .env
```

In PowerShell, use `Copy-Item .env.example .env` on first setup instead. Fill in the values privately before starting Compose.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Backend LLM and embeddings access |
| `PINECONE_API_KEY` | Pinecone index access for PDF retrieval |
| `PINECONE_INDEX` | Index name, defaults to `fieldoracle` |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | OAuth client for live Sentinel-2 statistics |
| `CHAT_MODEL` | Backend chat model. The assessed deployment used `openai:gpt-6-luna`. |
| `JUDGE_MODEL` | Model for the evaluation runner. The assessment used `openai:gpt-6-luna`. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Enable tracing with a matching project key pair |
| `LANGFUSE_BASE_URL` | Optional Langfuse endpoint override. The default is the EU endpoint. |
| `LANGFUSE_ENVIRONMENT` | Trace label. Set `development` locally and `production` on EC2. |
| `FRONTEND_PORT` | Host binding for Gradio. Use `127.0.0.1:7860` for laptop-only access. |
| `MODERATION` | Enables the OpenAI moderation call when `true`. The default is `true`. |

Compose sets `MARKET_MCP_URL=http://market-mcp:8002/mcp` and `FIELDSAT_URL=http://fieldsat:8001/mcp` for the backend, and points Gradio to `http://backend:8000`. If running components separately, use the service-specific instructions in the [backend](backend/README.md), [frontend](frontend/README.md) and [FieldSat](fieldsat/README.md) directories and set the backend's MCP endpoints to the appropriate addresses.

```bash
docker compose up -d --build --wait
docker compose ps
```

Open [http://localhost:7860/](http://localhost:7860/). The default demo greeting is “Hello, Nimal”. Try “What is the guaranteed price for Samba paddy?” or start a new chat with “Should I spray?” and reply “Minneriya”, then “Leaf blast” in the same chat.

## Tests and evaluation

Run from the repository root:

```bash
uv run --directory backend --locked pytest -q
uv run --directory frontend --locked pytest -q
uv run --directory fieldsat --locked pytest -q
uv run --directory market-mcp --locked pytest -q
```

The test suites use fakes. Real-model evaluation needs an OpenAI key, and the full retrieval run also needs Pinecone and indexed PDFs. See the [evaluation report](docs/evaluation.md) for commands, the gate results, deployed scenarios and known failures.

## Project documentation

- [Extension design and trade-offs](docs/extension.md)
- [Architecture diagram](docs/architecture.md)
- [EC2 deployment and operations](docs/deployment.md)
- [Evaluation results and trace evidence](docs/evaluation.md)
- [Demo video](docs/demo-video.md)
