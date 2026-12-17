#!/usr/bin/env bash
# Arranca los modelos con llama.cpp: lenguaje + LoRA (:8080) y visión Qwen3-VL (:8081).
#
#   ./infra/scripts/03_start_llm_stack.sh          # los dos
#   ./infra/scripts/03_start_llm_stack.sh llm      # solo el de lenguaje (lo usa 05_swap_lora.sh)
#   LORA_ADAPTER=none ./infra/scripts/03_start_llm_stack.sh llm    # modelo base, sin LoRA
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs

WHAT="${1:-all}"
LLM_MODEL="${LLM_MODEL:-$HOME/models/llm/Qwen3-4B-Instruct-2507-Q8_0.gguf}"
LORA_ADAPTER="${LORA_ADAPTER:-$HOME/models/llm/baymax-lora.gguf}"
LLM_PORT="${LLM_PORT:-8080}"
# Sirve cualquier Qwen3-VL descargado (4B u 8B); si hay varios, el mayor
VLM_MODEL="${VLM_MODEL:-$(ls "$HOME"/models/vlm/Qwen3-VL-*.gguf 2>/dev/null | grep -vi mmproj | tail -n 1 || true)}"
VLM_MMPROJ="${VLM_MMPROJ:-$(ls "$HOME"/models/vlm/*mmproj*.gguf 2>/dev/null | head -n 1 || true)}"

wait_health() { # nombre puerto log sesión
  for _ in $(seq 1 90); do
    tmux has-session -t "$4" 2>/dev/null || { echo "[ERROR] $1 se cerró al arrancar. Últimas líneas de $3:"; tail -n 15 "$3" || true; return 1; }
    if curl -sf "http://127.0.0.1:$2/health" >/dev/null 2>&1; then echo "[infra] $1 listo en :$2"; return 0; fi
    sleep 1
  done
  echo "[ERROR] $1 no respondió en :$2 tras 90 s. Últimas líneas de $3:"; tail -n 15 "$3" || true
  return 1
}

# Un servidor tmux ya abierto conserva su PATH viejo y podría no encontrar llama-server
tmux_env=(env "PATH=$PATH")
[[ -n "${LD_LIBRARY_PATH:-}" ]] && tmux_env+=("LD_LIBRARY_PATH=$LD_LIBRARY_PATH")

start() { # sesión log comando...
  local session="$1" log="$2"; shift 2
  tmux kill-session -t "$session" 2>/dev/null || true
  sleep 1
  tmux new-session -d -s "$session" "$(printf '%q ' "${tmux_env[@]}" "$@") 2>&1 | tee $(printf '%q' "$log")"
}

if [[ "$WHAT" == all || "$WHAT" == llm ]]; then
  [[ -f "$LLM_MODEL" ]] || { echo "[ERROR] No está el modelo $LLM_MODEL"; exit 1; }
  cmd=(llama-server -m "$LLM_MODEL" --alias baymax-4b --host 127.0.0.1 --port "$LLM_PORT"
       -ngl 99 -c 16384 --jinja -fa on --cache-type-k q8_0 --cache-type-v q8_0)
  if [[ "$LORA_ADAPTER" != none && -f "$LORA_ADAPTER" ]]; then
    cmd+=(--lora "$LORA_ADAPTER")
    echo "[infra] LoRA: $LORA_ADAPTER"
  else
    echo "[infra] AVISO: sin LoRA (no existe $LORA_ADAPTER); se sirve el modelo base."
  fi
  start llm-baymax logs/llama_llm.log "${cmd[@]}"
  wait_health "Modelo de lenguaje" "$LLM_PORT" logs/llama_llm.log llm-baymax
fi

if [[ "$WHAT" == all || "$WHAT" == vlm ]]; then
  if [[ -f "$VLM_MODEL" && -f "$VLM_MMPROJ" ]]; then
    start vlm-qwen logs/llama_vlm.log llama-server -m "$VLM_MODEL" --mmproj "$VLM_MMPROJ" \
      --alias qwen3-vl-8b --host 127.0.0.1 --port 8081 -ngl 99 -c 16384 -fa on
    wait_health "Modelo de visión" 8081 logs/llama_vlm.log vlm-qwen
  else
    echo "[infra] AVISO: falta el modelo de visión o su mmproj en ~/models/vlm. Usa VISION_MODE=mock en .env mientras tanto."
  fi
fi
