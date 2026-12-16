#!/usr/bin/env bash
# Convierte el adaptador entrenado a GGUF. Usa la imagen de entrenamiento, que ya tiene todo instalado.
# Normalmente no hace falta llamarlo a mano: lo hace infra/scripts/05_swap_lora.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/spark-tools/llama.cpp}"
BASE_HF_DIR="${BASE_HF_DIR:-$HOME/models/hf-base/Qwen3-4B-Instruct-2507}"
ADAPTER_DIR="${ADAPTER_DIR:-training/outputs/baymax-lora/final_adapter}"
OUT_GGUF="${OUT_GGUF:-$HOME/models/llm/baymax-lora.gguf}"
IMAGE="${TRAIN_IMAGE:-baymax-train:26.10}"

[[ -f "$ADAPTER_DIR/adapter_model.safetensors" ]] || { echo "[ERROR] No hay adaptador en $ADAPTER_DIR. ¿Terminó el entrenamiento?"; exit 1; }
[[ -f "$LLAMA_CPP_DIR/convert_lora_to_gguf.py" ]] || { echo "[ERROR] No está llama.cpp en $LLAMA_CPP_DIR (variable LLAMA_CPP_DIR)"; exit 1; }
mkdir -p "$(dirname "$OUT_GGUF")"

docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$(realpath "$LLAMA_CPP_DIR"):/llama:ro" -v "$(realpath "$BASE_HF_DIR"):/base:ro" \
  -v "$(realpath "$ADAPTER_DIR"):/adapter:ro" -v "$(realpath "$(dirname "$OUT_GGUF")"):/out" \
  "$IMAGE" python /llama/convert_lora_to_gguf.py /adapter --base /base --outtype f16 --outfile "/out/$(basename "$OUT_GGUF")"

ls -lh "$OUT_GGUF"
