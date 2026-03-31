# LangChain AI Agent

This project provides a production-oriented LangChain AI agent system built on Ollama with:

- ChatPromptTemplate based system, RAG, and log-analysis prompts
- FAISS vector search with document loading, chunking, local embeddings, and top_k=3 retrieval
- LangChain chains built as prompt | model | output_parser
- Async tools: search_knowledge_base, analyze_log, and check_dependencies
- FastAPI endpoints: /chat and /analyze_log
- Structured JSON parsing for log analysis
- Docker, Docker Compose, and Railway deployment support
- Startup readiness checks and optional model warmup for production-style boot behavior

## Local Docker Compose

```bash
docker compose up --build
```

## Railway Deployment

This repository now includes a Railway-specific single-service deployment path:

- [railway.toml](/e:/study-space/intersting-apps/stardew-chat-bot/railway.toml)
- [railway/Dockerfile](/e:/study-space/intersting-apps/stardew-chat-bot/railway/Dockerfile)
- [railway/start.sh](/e:/study-space/intersting-apps/stardew-chat-bot/railway/start.sh)

How it works on Railway:

- one Railway service runs both Ollama and FastAPI in the same container
- one attached volume stores Ollama models and the FAISS index
- the app listens on Railway's injected `PORT`
- `/health` is used as the Railway healthcheck endpoint

Recommended Railway variables:

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=qwen2.5:7b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
REQUEST_TIMEOUT_SECONDS=120
WARMUP_ENABLED=false
OLLAMA_PULL_STRATEGY=missing
FAISS_INDEX_DIR=/data/faiss
OLLAMA_MODELS=/data/ollama
RAILWAY_VOLUME_MOUNT_PATH=/data
```

Recommended Railway volume mount path:

```text
/data
```

Notes:

- Railway only allows a single volume per service, so this layout stores both Ollama models and FAISS data under the same mount path.
- The first deployment can be slow because the startup script pulls the configured Ollama models when they are missing from the attached volume.
- `OLLAMA_PULL_STRATEGY=missing` skips repeated pulls on later restarts; set it to `always` if you want every boot to refresh model availability explicitly.
- Free/trial Railway volumes are small, so larger Ollama models may exceed the available storage.

## Deploy With Railway CLI

1. Login once:

```bash
railway login
```

2. Link or create a project in this folder:

```bash
railway link
```

3. Create one service, attach a volume mounted at `/data`, and add the Railway variables shown above.

4. Deploy:

```bash
railway up
```

## Local Run Without Railway

1. Start Ollama and make sure the required models are available.
2. Pull models locally:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

3. Install dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
