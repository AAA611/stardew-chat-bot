#!/bin/sh
set -eu

APP_PORT="${PORT:-8000}"
OLLAMA_BIND_HOST="${OLLAMA_BIND_HOST:-127.0.0.1:11434}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
CHAT_MODEL="${OLLAMA_CHAT_MODEL:-qwen2.5:7b}"
EMBED_MODEL="${OLLAMA_EMBEDDING_MODEL:-nomic-embed-text}"
VOLUME_ROOT="${RAILWAY_VOLUME_MOUNT_PATH:-/data}"
PULL_STRATEGY="${OLLAMA_PULL_STRATEGY:-missing}"

export OLLAMA_HOST="$OLLAMA_BIND_HOST"
export OLLAMA_BASE_URL
export OLLAMA_MODELS="${OLLAMA_MODELS:-$VOLUME_ROOT/ollama}"
export FAISS_INDEX_DIR="${FAISS_INDEX_DIR:-$VOLUME_ROOT/faiss}"

mkdir -p "$OLLAMA_MODELS" "$FAISS_INDEX_DIR"

has_model() {
  ollama list | awk 'NR>1 {print $1}' | grep -Fx "$1" >/dev/null 2>&1
}

ensure_model() {
  model_name="$1"

  if [ "$PULL_STRATEGY" = "always" ] || ! has_model "$model_name"; then
    echo "Pulling Ollama model: $model_name"
    ollama pull "$model_name"
    return
  fi

  echo "Ollama model already present: $model_name"
}

cleanup() {
  if [ -n "${OLLAMA_PID:-}" ] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

ollama serve >/tmp/ollama.log 2>&1 &
OLLAMA_PID=$!

echo "Waiting for Ollama on $OLLAMA_BASE_URL"
until curl -fsS "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; do
  sleep 2
done

echo "Ensuring Ollama models are available"
ensure_model "$CHAT_MODEL"
ensure_model "$EMBED_MODEL"

echo "Starting FastAPI on port $APP_PORT"
exec uvicorn app.main:app --host 0.0.0.0 --port "$APP_PORT"
