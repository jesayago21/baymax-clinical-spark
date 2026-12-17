#!/usr/bin/env bash
# Arranca Qdrant, la base clínica, el backend (:8000) y la interfaz (:8501).
# Antes hay que tener los modelos en marcha: ./infra/scripts/03_start_llm_stack.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077  # .env, la base de datos y los registros solo para tu usuario (OWASP LLM02)
mkdir -p logs data

[[ -f .env ]] || { cp .env.example .env; echo "[app] Creado .env a partir de .env.example"; }
if grep -q '^SESSION_HMAC_SECRET=replace-with' .env; then
  secret="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  sed -i "s/^SESSION_HMAC_SECRET=.*/SESSION_HMAC_SECRET=$secret/" .env
  echo "[app] Generada una clave de sesión nueva en .env"
fi
# El umbral antiguo rechazaba el 42 % de las preguntas válidas con el reranker nuevo
if grep -q '^RAG_MIN_RERANK_SCORE=0.45' .env; then
  cp .env .env.anterior.local
  sed -i 's/^RAG_MIN_RERANK_SCORE=0.45.*/RAG_MIN_RERANK_SCORE=0.02/' .env
  echo "[app] Corregido RAG_MIN_RERANK_SCORE 0.45 -> 0.02 (copia del original en .env.anterior.local)"
fi
set -a; . ./.env; set +a
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

docker compose up -d
for _ in $(seq 1 30); do curl -sf "${QDRANT_URL:-http://127.0.0.1:6333}/healthz" >/dev/null && break; sleep 1; done

[[ -f "${CLINICA_DB_PATH:-./data/clinica.db}" ]] || uv run --no-sync python -m apps.mcp_servers.clinica_db.seed_data

# El corpus se vuelve a indexar solo si cambió
stamp="$(cat knowledge_base/manifest.json apps/backend/rag/ingest.py knowledge_base/clinical_guidelines/*.md | sha256sum | cut -c1-16)"
if [[ "$(cat data/.ingest_stamp 2>/dev/null || true)" != "$stamp" ]]; then
  echo "[app] El corpus cambió: indexando (1-2 min)..."
  uv run --no-sync python -m apps.backend.rag.ingest
  echo "$stamp" > data/.ingest_stamp
fi

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
start() { # sesión log puerto comando...
  local session="$1" log="$2" port="$3" wait_s=1; shift 3
  # Al reiniciar, el servidor anterior tarda unos segundos en soltar el puerto
  tmux has-session -t "$session" 2>/dev/null && wait_s=30
  tmux kill-session -t "$session" 2>/dev/null || true
  for _ in $(seq 1 "$wait_s"); do sleep 1; port_busy "$port" || break; done
  if port_busy "$port"; then
    echo "[ERROR] El puerto $port ya lo usa otro programa. Míralo con: ss -ltnp | grep :$port"
    exit 1
  fi
  tmux new-session -d -s "$session" "umask 077; $(printf '%q ' "$@") 2>&1 | tee $(printf '%q' "$log")"
}
# Un servidor tmux ya abierto conserva su entorno viejo: las variables se pasan en cada comando
vars=(env "PATH=$PATH" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false)
while IFS='=' read -r key _; do vars+=("$key=${!key}"); done < <(grep -E '^[A-Z_]+=' .env)
[[ -n "${EMBEDDING_MODEL_PATH:-}" ]] && vars+=("EMBEDDING_MODEL_PATH=$EMBEDDING_MODEL_PATH")
[[ -n "${RERANKER_MODEL_PATH:-}" ]] && vars+=("RERANKER_MODEL_PATH=$RERANKER_MODEL_PATH")

start baymax-api logs/backend.log 8000 "${vars[@]}" uv run --no-sync uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000
echo "[app] Esperando al backend (carga los modelos del RAG)..."
for _ in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && break; sleep 2; done
curl -sf http://127.0.0.1:8000/health | python3 -m json.tool || { tail -n 20 logs/backend.log; exit 1; }
start baymax-ui logs/frontend.log 8501 "${vars[@]}" uv run --no-sync streamlit run apps/frontend/app.py \
  --server.port 8501 --server.address "${UI_ADDRESS:-127.0.0.1}" --server.headless true
if [[ "${VISION_MODE:-mock}" != live ]] && curl -sf "${VLM_BASE_URL:-http://127.0.0.1:8081/v1}/models" >/dev/null 2>&1; then
  echo "[app] AVISO: el modelo de visión está encendido, pero las imágenes siguen simuladas. Para leerlas de verdad:"
  echo "      sed -i 's/^VISION_MODE=.*/VISION_MODE=live/' .env && ./infra/scripts/04_start_app.sh"
fi
echo "[app] Interfaz: http://localhost:8501"
echo "      Para abrirla desde otro equipo de la red: UI_ADDRESS=0.0.0.0 ./infra/scripts/04_start_app.sh"
