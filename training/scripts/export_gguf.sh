#!/usr/bin/env bash
# Convierte el adaptador LoRA entrenado a formato GGUF para cargarlo con `--lora` en llama-server.
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/spark-tools/llama.cpp}"
BASE_HF_DIR="${BASE_HF_DIR:-$HOME/models/hf-base/Qwen3-4B-Instruct-2507}"
ADAPTER_DIR="${ADAPTER_DIR:-./training/outputs/baymax-qwen3-4b-lora/final_adapter}"
OUT_GGUF="${OUT_GGUF:-$HOME/models/llm/baymax-soap-lora-f16.gguf}"

if [[ ! -d "$ADAPTER_DIR" ]]; then
  echo "[ERROR] No se encontró el adaptador entrenado en: $ADAPTER_DIR"
  exit 1
fi

echo "[export_gguf] Convirtiendo adaptador LoRA a GGUF..."
python3 "$LLAMA_CPP_DIR/convert_lora_to_gguf.py" \
  "$ADAPTER_DIR" \
  --base "$BASE_HF_DIR" \
  --outtype f16 \
  --outfile "$OUT_GGUF"

ls -lh "$OUT_GGUF"
echo "[export_gguf] OK — Listo para servir con:"
echo "  LORA_ADAPTER=\"$OUT_GGUF\" ./infra/scripts/03_start_llm_stack.sh"
