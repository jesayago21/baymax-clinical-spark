#!/usr/bin/env bash
# Entrena el LoRA en el DGX Spark dentro del contenedor de NVIDIA.
#
#   ./training/scripts/train_on_spark.sh --check        # 1. ¿la GPU rinde bien? (30 s)
#   ./training/scripts/train_on_spark.sh --speed-test   # 2. ¿cuánto va a tardar? (2-3 min)
#   ./training/scripts/train_on_spark.sh                # 3. entrenar
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
BASE="${BASE_MODEL_DIR:-$MODELS_DIR/hf-base/Qwen3-4B-Instruct-2507}"
IMAGE="${TRAIN_IMAGE:-baymax-train:26.10}"

[[ -f "$BASE/config.json" ]] || { echo "[ERROR] No está el modelo base en $BASE"; exit 1; }
case "$BASE" in
  "$MODELS_DIR"/*) ;;
  *) echo "[ERROR] El modelo base debe estar dentro de $MODELS_DIR"; exit 1 ;;
esac

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "[train] Construyendo la imagen $IMAGE (solo la primera vez, necesita internet)..."
  docker build -f training/Dockerfile -t "$IMAGE" .
fi

mkdir -p training/outputs logs
# Si un entrenamiento anterior corrió como root, el contenedor (con tu usuario) no podría guardar nada
if [[ ! -w training/outputs || -n "$(find training/outputs logs -maxdepth 2 ! -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
  echo "[ERROR] training/outputs o logs tienen archivos de otro usuario (probablemente root, de un entrenamiento anterior)."
  echo "        Arréglalo con: sudo chown -R \"\$USER\": training/outputs logs"
  exit 1
fi

run() {
  # OMP_NUM_THREADS=1: con más hilos, la CPU se saturaba al cargar los pesos (medido en la práctica del 16 de diciembre)
  docker run --rm --gpus all --ipc=host --network none \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
    -e LORA_EPOCHS -e LORA_LR -e LORA_BATCH -e LORA_ACCUMULATE \
    -e BASE_MODEL_PATH="/models/${BASE#"$MODELS_DIR"/}" \
    -v "$MODELS_DIR:/models:ro" -v "$PWD:/workspace" "$IMAGE" "$@"
}

if [[ " $* " != *" --check "* ]]; then
  run python training/scripts/validate_dataset.py --tokenizer "/models/${BASE#"$MODELS_DIR"/}"
fi
run python training/scripts/train_lora.py "$@" 2>&1 | tee "logs/train_$(date +%Y%m%d_%H%M%S).log"

if [[ " $* " != *" --check "* && " $* " != *" --speed-test "* ]]; then
  echo
  echo "Siguiente paso, ponerlo en uso:  ./infra/scripts/05_swap_lora.sh"
fi
