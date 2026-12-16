# Deploy AgriVibe on EC2

The assessment deployment uses Ubuntu on a single EC2 instance in `us-east-1`. Docker Compose runs Gradio, FastAPI, FieldSat and Market MCP. The public endpoint at assessment time was [http://54.86.65.135:7860/](http://54.86.65.135:7860/). The instance has an auto-assigned public IPv4 address, which can change after an EC2 stop/start. Keep the submitted instance running until the viva is complete.

## 1. Prepare the server

- Launch an Ubuntu EC2 instance with a public IPv4 address and outbound HTTPS, then install Docker Engine and the Compose plugin from Docker's Ubuntu installation guide. The assessed instance was a `t3.small`. [Docker installation guide](https://docs.docker.com/engine/install/ubuntu/)
- In the security group, allow inbound TCP `7860` for the public frontend and TCP `22` from your current public IPv4 address as a `/32` for administration. Container ports `8000`, `8001` and `8002` are used inside Compose. The temporary AWS Console SSH prefix-list rule used during diagnosis was removed.
- Use an authorised SSH method. The assessed deployment used EC2 Instance Connect to send an ephemeral public key, followed immediately by direct SSH from the allowed IP. Verify the instance host-key fingerprint on first connection. [AWS EC2 connection prerequisites](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/connection-prereqs-general.html)

## 2. Check out the release and configure its environment

On the Ubuntu server:

```bash
cd "$HOME"
git clone --branch main https://github.com/ShenalSilvaSD/agrivibes.git
cd agrivibes
git rev-parse HEAD
(umask 077; cp -n .env.example .env)
nano .env
```

Fill the settings described in the [README](../README.md). Enter working credentials for OpenAI, Pinecone, Copernicus and the Langfuse project. Set `CHAT_MODEL` to a model allowed by the OpenAI project. The assessed release used `openai:gpt-6-luna`. On the server use `FRONTEND_PORT=7860`, `LANGFUSE_ENVIRONMENT=production`, and the intended Langfuse region if overriding the default EU endpoint. Keep the server `.env` in the checkout with restricted permissions and outside Git and the images.

Start the services with the checked-in Compose file. Using a parallelism of one limits competing builds on the small instance.

```bash
sudo docker compose config --quiet
sudo docker compose --parallel 1 build
sudo docker compose up -d --no-build --wait --wait-timeout 180
sudo docker compose ps -a
```

The images run their services without auto-reload. The frontend uses a 180-second backend timeout. For any future reverse proxy or load balancer, configure a timeout of at least 180 seconds as well.

## 3. Index the sample knowledge PDFs

If the target Pinecone project lacks the sample PDFs, use the backend's internal `POST /documents` endpoint from inside its container. Run this from the repository root on EC2. It reads the PDF on the host and sends it over stdin, so the backend can stay private.

```bash
index_pdf() {
  sudo docker compose exec -T backend python -c '
import sys
import httpx

filename, category = sys.argv[1:]
response = httpx.post(
    "http://127.0.0.1:8000/documents",
    data={"category": category},
    files={"file": (filename, sys.stdin.buffer.read(), "application/pdf")},
    timeout=120,
)
response.raise_for_status()
print(filename, response.status_code)
' "$1" "$2" < "backend/samples/$1"
}

index_pdf paddy_cultivation_guide.pdf cultivation_guide &&
index_pdf fertiliser_subsidy_circular_2026.pdf policy &&
index_pdf minneriya_field_records_2026.pdf farm_record
```

Each successful upload returns HTTP 201. The PDFs are sample materials supplied with the project. Compare known content and a citation in the frontend before using the index for the assessment.

## 4. Verify the public and internal paths

1. Confirm that all four services are running and that Compose publishes only frontend port `7860` on the host.
2. Open the frontend from another network or the assessment laptop. Ask for the guaranteed price of Samba paddy. The response should report the synthetic figure of `120 LKR/kg`.
3. In a new chat, send “Should I spray?”, “Minneriya”, then “Leaf blast” in order within that chat. Check the two questions and the subsequent decision response.
4. Ask for the Minneriya NDVI comparison and a subsidy circular citation. A running or healthy FieldSat container proves that the process is available. The NDVI response verifies the live provider path.
5. Open Langfuse and confirm that the new request has a `production` trace. See the [evaluation report](evaluation.md) for deployed examples and limitations.

## 5. Updates and troubleshooting

For a release update, record the currently deployed commit and the SHA or rollback tags of the active images first. Fetch the reviewed branch or `main`, use a clean checkout or worktree for the chosen commit, and build the release images before replacing containers. When using a separate worktree, use the same Compose project name `agrivibes` and link its `.env` to the protected server file. The assessment build used `1930d4b`, which has the same Git tree as the merge on `main` at `8b7595f`.

| Symptom | Check and recovery |
| --- | --- |
| Compose cannot parse `.env` | Correct the named line and run `docker compose config --quiet` before recreating services. |
| Backend unhealthy after startup | Check backend logs for Pinecone authentication and index access. Recreate the backend after updating credentials. |
| Frontend online but chat returns HTTP 500 | Check backend logs for OpenAI auth or model-access errors. Use the allowed model configured for the project. |
| Langfuse returns 401 or traces are missing | Verify the public and secret key pair, project region and environment label. Generate a fresh trace after backend recreation. |
| FieldSat reports unavailable satellite data | Check FieldSat provider status. A Copernicus OAuth 401 requires a valid client ID and secret from the same client. After recreating FieldSat, retest the actual NDVI path. |
| Market lookup unavailable | Check the `market-mcp` container and its logs. If it was available at backend startup, a runtime restart can restore subsequent requests. If discovery was unavailable at startup, bring up Market MCP first and recreate the backend to rediscover the tools. |

For backend environment changes, run `sudo docker compose up -d --no-deps --force-recreate --no-build --wait backend` from the active release directory. For Copernicus changes, apply the same command to `fieldsat`. Re-run the affected smoke test. To roll back, restore the recorded release configuration and images, then verify the same public and internal paths.

## Cost controls and teardown

The assessment account has a verified `AgriVibe-Monthly` AWS cost budget of **USD 10**. It alerts on actual cost over **85%** and **100%**, and forecasted cost over **100%**. The primary email recipient was verified. AWS budget alerts notify the operator. There is no automatic shutdown action on these alerts.

The OpenAI key was supplied and managed by the institute. The spending cap amount and enforcement were not visible to the project operator, so neither is claimed as verified. The locally configured per-turn model and tool limits are separate controls.

After the viva is complete, retain the GitHub history, evaluation evidence and any necessary backups. Then terminate the project EC2 instance and confirm that any project-owned EBS volumes or snapshots left behind are still needed. Check any retained public IP allocations and review the billing dashboard for residual resources. [AWS instance termination and storage behaviour](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/how-ec2-instance-termination-works.html)
