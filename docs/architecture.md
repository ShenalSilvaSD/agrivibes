# AgriVibe architecture

```mermaid
flowchart TD
    User["Farmer or assessor"]
    subgraph EC2["AWS EC2 · Docker Compose"]
        direction TB
        UI["Gradio frontend · public TCP 7860"]
        API["FastAPI backend · internal TCP 8000"]
        Router["Input guardrails → Ask First → orchestrator"]
        Memory["Thread checkpoint and saved field"]
        MCP["Market MCP · internal TCP 8002"]
        FS["FieldSat MCP · internal TCP 8001"]
        CSV["Synthetic paddy price CSV"]
        UI -->|"POST /chat"| API
        API --> Router
        Router <-->|"read and save confirmed details"| Memory
        Router -->|"Market Agent"| MCP
        Router -->|"Farm Context and Weather Agents"| FS
        MCP --> CSV
    end
    User -->|"browser"| UI
    Router -->|"classification and agent calls"| OpenAI["OpenAI"]
    Router -->|"Knowledge Agent retrieval"| Pinecone["Pinecone"]
    Router -->|"traces"| Langfuse["Langfuse"]
    FS -->|"Sentinel-2 statistics and weather"| Providers["Copernicus and Open-Meteo"]
```

- Only Gradio publishes an application port on the EC2 host. The security group allows the frontend on port 7860 and limits administrative SSH to the operator's public IP.
- The frontend reuses the thread ID while the conversation continues. Ask First can answer with a clarification before the orchestrator dispatches any specialist.
- For a sell-or-wait decision, Advisory consumes the Market and Weather findings after those calls. An unavailable finding is kept as missing evidence so Advisory can explain the limit.
- PDFs are indexed in Pinecone. The built-in market CSV lives inside the Market MCP image. FieldSat fetches live data. These sources have different provenance and can fail independently.
- The LangGraph checkpoint and saved-farm store are in memory. See the [deployment guide](deployment.md) for operational steps.
