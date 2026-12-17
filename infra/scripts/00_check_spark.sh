#!/usr/bin/env bash
# Revisa que el Spark tenga todo lo necesario. No instala ni cambia nada: solo mira y dice cómo arreglarlo.
#
#   ./infra/scripts/00_check_spark.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

M="${MODELS_DIR:-$HOME/models}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/spark-tools/llama.cpp}"
IMAGE="${TRAIN_IMAGE:-baymax-train:26.10}"
missing=0 warnings=0

ok()   { echo "  [bien]  $1"; }
fail() { echo "  [FALTA] $1"; echo "          -> $2"; missing=$((missing + 1)); }
warn() { echo "  [aviso] $1"; echo "          -> $2"; warnings=$((warnings + 1)); }
has_file() { [[ -s "$2" ]] && ok "$1" || fail "$1: no está en $2" "$3"; }

echo "Programas"
for tool in docker tmux curl uv python3 llama-server; do
  if command -v "$tool" >/dev/null; then ok "$tool"; else fail "$tool no está instalado o no está en el PATH" "instálalo, o añade su carpeta al PATH en ~/.bashrc"; fi
done
if docker info >/dev/null 2>&1; then
  ok "Docker responde"
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then ok "imagen de entrenamiento lista"
  else warn "la imagen de entrenamiento no está construida" "se construye sola la primera vez que ejecutes train_on_spark.sh (necesita internet)"; fi
  if docker image inspect qdrant/qdrant:latest >/dev/null 2>&1; then ok "imagen de Qdrant lista"
  else warn "la imagen de Qdrant no está descargada" "04_start_app.sh la descarga sola, pero necesita internet esa primera vez: docker pull qdrant/qdrant:latest"; fi
else
  fail "Docker no responde para este usuario" "sudo usermod -aG docker \$USER   y vuelve a entrar en la sesión"
fi

echo "Modelos en $M"
has_file "modelo de lenguaje (GGUF)" "${LLM_MODEL:-$M/llm/Qwen3-4B-Instruct-2507-Q8_0.gguf}" \
  "hf download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q8_0.gguf --local-dir $M/llm"
BASE="${BASE_MODEL_DIR:-$M/hf-base/Qwen3-4B-Instruct-2507}"
has_file "modelo base para entrenar" "$BASE/config.json" "hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir $BASE"
if [[ -s "$BASE/model.safetensors.index.json" ]]; then
  for part in $(grep -o 'model-[0-9of-]*\.safetensors' "$BASE/model.safetensors.index.json" | sort -u); do
    [[ -s "$BASE/$part" ]] || fail "el modelo base está incompleto: falta $part" "repite: hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir $BASE"
  done
fi
for name in bge-m3 bge-reranker-v2-m3; do
  has_file "modelo del RAG $name" "$M/embeddings/$name/config.json" "hf download BAAI/$name --local-dir $M/embeddings/$name"
done
vlm="${VLM_MODEL:-$(ls "$M"/vlm/Qwen3-VL-*.gguf 2>/dev/null | grep -vi mmproj | tail -n 1)}"
mmproj="${VLM_MMPROJ:-$(ls "$M"/vlm/*mmproj*.gguf 2>/dev/null | head -n 1)}"
if [[ -s "$vlm" && -s "$mmproj" ]]; then ok "modelo de visión: $(basename "$vlm")"
else warn "falta el modelo de visión o su mmproj en $M/vlm" "sin él las imágenes se simulan. hf download unsloth/Qwen3-VL-8B-Instruct-GGUF Qwen3-VL-8B-Instruct-Q8_0.gguf mmproj-F16.gguf --local-dir $M/vlm"; fi
# Los repositorios del 4B y del 8B llaman igual a su mmproj: el último descargado pisa al otro
if [[ -z "${VLM_MODEL:-}" ]] && (($(ls "$M"/vlm/Qwen3-VL-*.gguf 2>/dev/null | grep -vic mmproj) > 1)); then
  warn "hay varios modelos de visión en $M/vlm y se usará $(basename "$vlm")" \
    "su mmproj debe ser el del mismo tamaño. Si no arranca, elige el otro: VLM_MODEL=<ruta del .gguf> ./infra/scripts/03_start_llm_stack.sh vlm"
fi

echo "Seguridad"
injection_dir="${INJECTION_MODEL_PATH:-$M/security/deberta-prompt-injection}"
if [[ "${INJECTION_MODEL_PATH:-}" == none ]] || grep -q '^INJECTION_MODEL_PATH=none' .env 2>/dev/null; then
  ok "detector DeBERTa apagado a propósito: se usan las reglas"
elif [[ -s "$injection_dir/config.json" ]]; then
  warn "el detector de inyecciones DeBERTa está descargado y se activará solo" \
    "nunca se probó con consultas en español. Mídelo (1 min):  uv run --no-sync python scripts/check_injection_guard.py"
else
  ok "detector de inyecciones: reglas (el modelo DeBERTa no está descargado)"
fi

echo "Entrenamiento"
has_file "conversor de llama.cpp" "$LLAMA_CPP_DIR/convert_lora_to_gguf.py" "git clone https://github.com/ggml-org/llama.cpp $LLAMA_CPP_DIR   (o indica la ruta con LLAMA_CPP_DIR)"
train_rows="$(cat training/data/baymax_train.jsonl 2>/dev/null | wc -l)"
if ((train_rows >= 200)) && python3 training/scripts/validate_dataset.py >/dev/null 2>&1; then ok "dataset nuevo: $train_rows ejemplos, sin errores"
else fail "no está el dataset nuevo o tiene errores" "git checkout feat/rag-dataset-v2 && git pull, y revisa: python3 training/scripts/validate_dataset.py"; fi
free_gb=$(($(df -Pk . | awk 'NR==2 {print $4}') / 1048576))
if ((free_gb >= 40)); then ok "$free_gb GB libres en el disco"; else warn "solo $free_gb GB libres en el disco" "la imagen de entrenamiento ocupa unos 25-30 GB"; fi

echo "Librerías de la aplicación"
if uv run --no-sync python - <<'PY'
import importlib.metadata as md, sys
need = {"streamlit": (1, 50), "scikit-learn": (1, 5), "pyyaml": (6, 0), "fastapi": (0, 115), "qdrant-client": (1, 13),
        "sentence-transformers": (3, 4), "pillow": (10, 0), "httpx": (0, 28), "python-multipart": (0, 0)}
bad = []
for name, minimum in need.items():
    try:
        have = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in md.version(name).split(".")[:2])
    except md.PackageNotFoundError:
        have = (-1,)
    if have < minimum:
        bad.append(f'"{name}>={".".join(map(str, minimum))}"')
if bad:
    print("  [FALTA] hay librerías que instalar o actualizar\n          -> uv pip install " + " ".join(bad))
sys.exit(bool(bad))
PY
then ok "versiones correctas"; else missing=$((missing + 1)); fi

echo "Permisos y puertos"
# Un contenedor que corrió como root (por ejemplo, el entrenamiento de una práctica) deja carpetas que tu
# usuario no puede escribir, y el entrenamiento fallaría al guardar el adaptador
not_writable=()
for d in training/outputs logs; do
  [[ -e "$d" ]] || continue
  [[ -w "$d" ]] && [[ -z "$(find "$d" -maxdepth 2 ! -user "$(id -u)" -print -quit 2>/dev/null)" ]] || not_writable+=("$d")
done
[[ ! -e data || -w data ]] || not_writable+=(data)  # data/qdrant_storage es de Docker: eso es normal
if ((${#not_writable[@]} == 0)); then ok "carpetas de trabajo con tu usuario"
else fail "hay carpetas de otro usuario (probablemente root): ${not_writable[*]}" "sudo chown -R \"\$USER\": ${not_writable[*]}"; fi
port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
for spec in 8080:llm-baymax:"modelo de lenguaje" 8081:vlm-qwen:"modelo de visión" 8000:baymax-api:"backend" 8501:baymax-ui:"interfaz"; do
  IFS=: read -r port session what <<<"$spec"
  if ! port_busy "$port"; then ok "puerto $port libre ($what)"
  elif tmux has-session -t "$session" 2>/dev/null; then ok "puerto $port: ya lo usa Baymax ($what)"
  else warn "el puerto $port ($what) lo usa otro programa" "míralo con: ss -ltnp | grep :$port   y ciérralo antes de arrancar Baymax"; fi
done

echo "Configuración"
if [[ ! -f .env ]]; then ok ".env: lo creará 04_start_app.sh"
elif grep -q '^VISION_MODE=live' .env; then ok "lectura real de imágenes activada"
elif [[ -s "$vlm" && -s "$mmproj" ]]; then warn "las imágenes están simuladas (VISION_MODE=mock)" "sed -i 's/^VISION_MODE=.*/VISION_MODE=live/' .env"
fi

echo
if ((missing)); then echo "Cosas que faltan: $missing. Arréglalas y repite este comando."; exit 1; fi
echo "Todo listo para empezar. Avisos: $warnings."
