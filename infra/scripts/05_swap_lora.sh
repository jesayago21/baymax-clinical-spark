#!/usr/bin/env bash
# Pone en uso el LoRA recién entrenado, con un solo comando y vuelta atrás automática.
#
#   ./infra/scripts/05_swap_lora.sh              # convierte, guarda el anterior, reinicia y comprueba
#   ./infra/scripts/05_swap_lora.sh --rollback   # vuelve al anterior
# La interfaz y el backend no se tocan: solo se reinicia llama-server (unos segundos).
set -euo pipefail
cd "$(dirname "$0")/../.."

ADAPTER_DIR="${ADAPTER_DIR:-training/outputs/baymax-lora/final_adapter}"
CURRENT="${LORA_ADAPTER:-$HOME/models/llm/baymax-lora.gguf}"
PREVIOUS="${CURRENT%.gguf}.anterior.gguf"
URL="http://127.0.0.1:${LLM_PORT:-8080}"

works() { # ¿el servidor responde, con este adaptador activo?
  curl -sf "$URL/lora-adapters" | python3 -c '
import json, os, sys
active = [os.path.basename(a["path"]) for a in json.load(sys.stdin) if a["scale"] > 0]
sys.exit(0 if sys.argv[1] in active else "El adaptador no está activo: " + str(active))' "$(basename "$CURRENT")" || return 1
  curl -sf --max-time 60 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hola, dime tu nombre"}],"max_tokens":60,"temperature":0}' | python3 -c '
import json, sys
text = json.load(sys.stdin)["choices"][0]["message"]["content"].strip()
print("[swap] Respuesta de prueba:", text)
sys.exit(0 if len(text) > 5 else "Respuesta vacía")'
}

restart() { LORA_ADAPTER="$CURRENT" ./infra/scripts/03_start_llm_stack.sh llm; }

if [[ "${1:-}" == --rollback ]]; then
  [[ -f "$PREVIOUS" ]] || { echo "[ERROR] No hay un adaptador anterior en $PREVIOUS"; exit 1; }
  mv "$CURRENT" "$CURRENT.tmp"; mv "$PREVIOUS" "$CURRENT"; mv "$CURRENT.tmp" "$PREVIOUS"
  restart && works && echo "[swap] Restaurado el adaptador anterior."
  exit
fi

OUT_GGUF="$CURRENT.nuevo" ADAPTER_DIR="$ADAPTER_DIR" ./training/scripts/export_gguf.sh
had_previous=no
if [[ -f "$CURRENT" ]]; then cp -f "$CURRENT" "$PREVIOUS"; had_previous=yes; fi
mv "$CURRENT.nuevo" "$CURRENT"

if restart && works; then
  echo "[swap] Listo: el sistema ya usa el modelo nuevo."
  echo "       Mídelo:  uv run --no-sync python training/scripts/eval_lora.py"
  [[ "$had_previous" == yes ]] && echo "       Si no te convence:  ./infra/scripts/05_swap_lora.sh --rollback"
  exit 0
fi
echo "[swap] El modelo nuevo no funcionó."
mv "$CURRENT" "${CURRENT%.gguf}.fallido.gguf"
back="el modelo base"
if [[ "$had_previous" == yes ]]; then cp -f "$PREVIOUS" "$CURRENT"; back="el adaptador anterior"; fi
restart && echo "[swap] Se restauró $back. El que falló quedó en ${CURRENT%.gguf}.fallido.gguf"
exit 1
