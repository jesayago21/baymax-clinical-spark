#!/usr/bin/env bash
# Arranca los modelos con llama.cpp: lenguaje + LoRA (:8080) y visión Qwen3-VL (:8081).
#
#   ./infra/scripts/03_start_llm_stack.sh          # los dos
#   ./infra/scripts/03_start_llm_stack.sh llm      # solo el de lenguaje (lo usa 05_swap_lora.sh)
#   LORA_ADAPTER=none ./infra/scripts/03_start_llm_stack.sh llm    # modelo base, sin LoRA
#   LORA_SCALE=0.7 en .env: el LoRA a esa intensidad (1 = completo). La mide eval_lora.py --scales
#   ./infra/scripts/03_start_llm_stack.sh base     # además, el modelo base en :8082 para OpenCode con las herramientas MCP
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs

WHAT="${1:-all}"
LLM_MODEL="${LLM_MODEL:-$HOME/models/llm/Qwen3-4B-Instruct-2507-Q8_0.gguf}"
LORA_ADAPTER="${LORA_ADAPTER:-$HOME/models/llm/baymax-lora.gguf}"
LLM_PORT="${LLM_PORT:-8080}"
if [[ -z "${LORA_SCALE:-}" && -f .env ]]; then LORA_SCALE="$(sed -n 's/^LORA_SCALE=//p' .env | tr -d '\r ' | tail -n 1)"; fi
LORA_SCALE="${LORA_SCALE:-1}"
[[ "$LORA_SCALE" =~ ^(0?\.[0-9]+|1(\.0*)?)$ && ! "$LORA_SCALE" =~ ^0?\.0*$ ]] \
  || { echo "[ERROR] LORA_SCALE=$LORA_SCALE: debe ser un número mayor que 0 y hasta 1, por ejemplo 0.7"; exit 1; }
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

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

start() { # sesión log puerto comando...
  local session="$1" log="$2" port="$3" wait_s=1; shift 3
  # Al reiniciar (por ejemplo, 05_swap_lora.sh), el servidor anterior tarda unos segundos en soltar el puerto
  tmux has-session -t "$session" 2>/dev/null && wait_s=30
  tmux kill-session -t "$session" 2>/dev/null || true
  for _ in $(seq 1 "$wait_s"); do sleep 1; port_busy "$port" || break; done
  # Si otro programa (por ejemplo, el llama-server de una práctica) ya usa el puerto, la comprobación de
  # arranque le preguntaría a él y Baymax hablaría con otro modelo sin que nadie lo note
  if port_busy "$port"; then
    echo "[ERROR] El puerto $port ya lo usa otro programa. Míralo con: ss -ltnp | grep :$port"
    echo "        Ciérralo, o usa otro puerto (LLM_PORT=8090 y LLM_BASE_URL en .env)."
    exit 1
  fi
  # umask 077: los registros solo los puede leer tu usuario (OWASP LLM02)
  tmux new-session -d -s "$session" "umask 077; $(printf '%q ' "${tmux_env[@]}" "$@") 2>&1 | tee $(printf '%q' "$log")"
}

if [[ "$WHAT" == all || "$WHAT" == llm ]]; then
  [[ -f "$LLM_MODEL" ]] || { echo "[ERROR] No está el modelo $LLM_MODEL"; exit 1; }
  cmd=(llama-server -m "$LLM_MODEL" --alias baymax-4b --host 127.0.0.1 --port "$LLM_PORT"
       -ngl 99 -c 16384 --jinja -fa on --cache-type-k q8_0 --cache-type-v q8_0)
  lora_on=no
  if [[ "$LORA_ADAPTER" != none && -f "$LORA_ADAPTER" ]]; then
    cmd+=(--lora "$LORA_ADAPTER")
    lora_on=yes
    echo "[infra] LoRA: $LORA_ADAPTER"
  else
    echo "[infra] AVISO: sin LoRA (no existe $LORA_ADAPTER); se sirve el modelo base."
  fi
  start llm-baymax logs/llama_llm.log "$LLM_PORT" "${cmd[@]}"
  wait_health "Modelo de lenguaje" "$LLM_PORT" logs/llama_llm.log llm-baymax
  # La intensidad se fija con la misma llamada que usa eval_lora.py, que funciona en cualquier versión de llama.cpp
  if [[ "$lora_on" == yes && ! "$LORA_SCALE" =~ ^1(\.0*)?$ ]]; then
    curl -sf "http://127.0.0.1:$LLM_PORT/lora-adapters" -H 'Content-Type: application/json' \
      -d "[{\"id\": 0, \"scale\": $LORA_SCALE}]" >/dev/null \
      || { echo "[ERROR] No se pudo poner el LoRA a la intensidad $LORA_SCALE"; exit 1; }
    echo "[infra] LoRA a intensidad $LORA_SCALE (LORA_SCALE en .env; 1 = completo)"
  fi
fi

if [[ "$WHAT" == all || "$WHAT" == vlm ]]; then
  if [[ -f "$VLM_MODEL" && -f "$VLM_MMPROJ" ]]; then
    start vlm-qwen logs/llama_vlm.log 8081 llama-server -m "$VLM_MODEL" --mmproj "$VLM_MMPROJ" \
      --alias qwen3-vl-8b --host 127.0.0.1 --port 8081 -ngl 99 -c 16384 -fa on
    wait_health "Modelo de visión" 8081 logs/llama_vlm.log vlm-qwen
  else
    echo "[infra] AVISO: falta el modelo de visión o su mmproj en ~/models/vlm. Usa VISION_MODE=mock en .env mientras tanto."
  fi
fi

# El modelo base, sin LoRA, para OpenCode con las herramientas MCP (opencode.json). El LoRA de Baymax no
# se entrenó con llamadas a herramientas y un ajuste así puede quitar esa capacidad: ese trabajo es del base.
if [[ "$WHAT" == base ]]; then
  [[ -f "$LLM_MODEL" ]] || { echo "[ERROR] No está el modelo $LLM_MODEL"; exit 1; }
  start llm-base logs/llama_base.log 8082 llama-server -m "$LLM_MODEL" --alias qwen3-4b-base --host 127.0.0.1 --port 8082 \
    -ngl 99 -c 32768 --jinja -fa on
  wait_health "Modelo base para OpenCode" 8082 logs/llama_base.log llm-base
fi
