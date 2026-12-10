#!/usr/bin/env bash
# Arranca LLM Baymax (:8080, opcionalmente con --lora) y VLM Qwen3-VL (:8081) en el DGX Spark.
set -euo pipefail

mkdir -p logs

LLM_MODEL="${LLM_MODEL:-$HOME/models/llm/Qwen3-4B-Instruct-2507-Q8_0.gguf}"
LORA_ADAPTER="${LORA_ADAPTER:-}"
VLM_MODEL="${VLM_MODEL:-$HOME/models/vlm/Qwen3-VL-8B-Instruct-Q8_0.gguf}"
VLM_MMPROJ="${VLM_MMPROJ:-$HOME/models/vlm/mmproj-F16.gguf}"

LORA_ARGS=""
if [[ -n "$LORA_ADAPTER" && -f "$LORA_ADAPTER" ]]; then
  LORA_ARGS="--lora $LORA_ADAPTER --lora-scaled 1.0"
  echo "[infra] Adaptador LoRA detectado: $LORA_ADAPTER"
fi

echo "[1/2] Lanzando LLM principal Baymax en :8080 ..."
tmux kill-session -t llm-baymax 2>/dev/null || true
tmux new-session -d -s llm-baymax \
  "llama-server -m '$LLM_MODEL' $LORA_ARGS --alias baymax-4b --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --jinja -fa on --cache-type-k q8_0 --cache-type-v q8_0 2>&1 | tee logs/llama_llm.log"

if [[ -f "$VLM_MODEL" && -f "$VLM_MMPROJ" ]]; then
  echo "[2/2] Lanzando VLM Multimodal Qwen3-VL en :8081 ..."
  tmux kill-session -t vlm-qwen 2>/dev/null || true
  tmux new-session -d -s vlm-qwen \
    "llama-server -m '$VLM_MODEL' --mmproj '$VLM_MMPROJ' --alias qwen3-vl-8b --host 127.0.0.1 --port 8081 -ngl 99 -c 16384 -fa on 2>&1 | tee logs/llama_vlm.log"
else
  echo "[2/2] VLM aún no descargado en $VLM_MODEL -> usa VISION_MODE=mock en .env mientras termina."
fi

echo "Verifica salud en 8 segundos:"
echo "  curl -s http://127.0.0.1:8080/health && echo ''"
echo "  curl -s http://127.0.0.1:8081/health && echo ''"
