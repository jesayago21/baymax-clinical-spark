# Checklist Operativo en NVIDIA DGX Spark: Verificaciones, Descargas y Trabajo en Paralelo

Guía ejecutable para el Día 1 en el **NVIDIA DGX Spark** (ARM64 `aarch64` + GPU Blackwell GB10 `sm_121a` + 128 GB de memoria unificada + salida a internet).  
Está diseñada para **no perder ni un minuto esperando descargas**: primero se descargan los componentes ligeros y, mientras bajan los modelos pesados (`Qwen3-VL-8B`, pesos BF16 y contenedor NGC PyTorch) en segundo plano dentro de `tmux`, el equipo construye y prueba ~75% del proyecto.

```mermaid
flowchart LR
    V["1. Verificaciones Spark (5 min)"] --> O1["2. Ola 1: Herramientas y Docker (5-10 min)"]
    O1 --> BG["tmux: Descargas Ola 2 y Ola 3 en segundo plano"]
    O1 --> P1["Carril 1: Repo, llama.cpp, Qdrant, OpenCode"]
    O1 --> P2["Carril 2: MCP Clinica DB + MCP WebSearch live"]
    O1 --> P3["Carril 3: Corpus RAG + lab_reference_ranges.json"]
    O1 --> P4["Carril 4: Vision Pydantic + lab_analyzer + VISION_MODE=mock"]
    O1 --> P5["Carril 5: Presidio PII + Guardrails + Red Team Tests"]
    O1 --> P6["Carril 6: Dataset Gold LoRA + Backend/Frontend Base"]
    BG --> LIVE["3. Verificacion Post-Descarga y Switch VISION_MODE=live"]
    P1 --> LIVE
    P2 --> LIVE
    P3 --> LIVE
    P4 --> LIVE
    P5 --> LIVE
    P6 --> LIVE
```

---

## Parte 1 — Verificaciones Previas en el DGX Spark (Antes de Descargar Nada)

### Checklist de Verificación

- [ ] **Arquitectura y GPU GB10 detectada** (`aarch64` + NVIDIA GB10 + CUDA 13.x).
- [ ] **Memoria unificada disponible** (~128 GiB libres sin procesos huérfanos ocupando GPU).
- [ ] **Espacio libre en disco NVMe** (mínimo **100 GB libres** recomendados para todos los modelos + contenedor NGC + checkpoints LoRA).
- [ ] **Conectividad a internet y endpoints críticos** (Hugging Face, Docker Hub, NVIDIA NGC `nvcr.io`, y dominios médicos de la whitelist: MedlinePlus, WHO, FDA, CIMA).
- [ ] **Docker con soporte GPU funcionando** (`nvidia-container-toolkit` operativo).
- [ ] **Inventario de modelos/herramientas ya cacheados en el Spark** (para reutilizar lo que Soutec o la universidad ya hayan descargado y evitar bajar doble).

### Script de Verificación Completa (`00_verify_spark.sh`)

Copien y ejecuten este bloque directamente en la terminal del Spark:

```bash
cat << 'EOF' > ~/00_verify_spark.sh
#!/usr/bin/env bash
set -u

echo "=================================================="
echo "  DIAGNÓSTICO INICIAL — NVIDIA DGX SPARK"
echo "=================================================="

echo -e "\n[1/7] Arquitectura, OS y CPU:"
uname -a
echo "Núcleos CPU: $(nproc)"

echo -e "\n[2/7] GPU GB10 y Driver CUDA:"
nvidia-smi || echo "[ALERTA] nvidia-smi falló"
command -v nvcc >/dev/null && nvcc --version || echo "[INFO] nvcc no está en PATH (verificar /usr/local/cuda/bin)"

echo -e "\n[3/7] Memoria Unificada (objetivo ~128 GiB):"
free -h

echo -e "\n[4/7] Espacio en Disco (mínimo 100 GB libres recomendados):"
df -h "$HOME" / /var/lib/docker 2>/dev/null || df -h

echo -e "\n[5/7] Herramientas de desarrollo ya instaladas:"
for tool in git git-lfs tmux cmake ninja gcc g++ python3 uv docker ollama opencode llama-server curl jq sqlite3; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf "  [OK]   %-14s -> %s\n" "$tool" "$(command -v "$tool")"
  else
    printf "  [FALTA] %-13s\n" "$tool"
  fi
done

echo -e "\n[6/7] Verificación de red (HF, Docker, NGC y Whitelist Médica):"
for url in \
  "https://huggingface.co" \
  "https://registry-1.docker.io" \
  "https://nvcr.io" \
  "https://medlineplus.gov" \
  "https://www.who.int" \
  "https://cima.aemps.es" \
  "https://api.fda.gov"; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 6 "$url" || echo "ERR")
  printf "  %-34s -> HTTP %s\n" "$url" "$code"
done

echo -e "\n[7/7] Inventario de modelos y contenedores YA descargados:"
echo "--- Modelos Ollama ---"
command -v ollama >/dev/null && ollama list || echo "Ollama no instalado"

echo "--- Archivos .gguf existentes ---"
find "$HOME" /opt /srv /models /data -maxdepth 4 -name "*.gguf" 2>/dev/null || true

echo "--- Caché de Hugging Face existente ---"
ls -lh "$HOME/.cache/huggingface/hub" 2>/dev/null | head -n 25 || echo "Sin caché HF en HOME"

echo "--- Imágenes Docker existentes ---"
docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}" 2>/dev/null || echo "Docker no accesible sin sudo"

echo -e "\n=================================================="
echo "  FIN DEL DIAGNÓSTICO"
echo "=================================================="
EOF

chmod +x ~/00_verify_spark.sh
~/00_verify_spark.sh
```

### Verificación adicional de Docker + GPU (obligatoria para el LoRA)
```bash
# Comprobar que el usuario puede correr docker sin sudo y ve la GPU GB10
docker compose version
docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L 2>/dev/null || \
  echo "Si pide permisos, ejecutar: sudo usermod -aG docker $USER && newgrp docker"
```

---

## Parte 2 — Catálogo Completo de Descargas (Ordenado por Olas de Prioridad)

Descargaremos **de menor a mayor peso** para desbloquear bloques rápido sin esperar por archivos de 10–20 GB.

### Resumen de Peso y Propósito

| Ola | Elemento / Modelo | Peso Aprox. | Destino en Spark | Bloque que Desbloquea |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Paquetes `apt`, `uv`, `opencode`, `hf[hf_transfer]`, código `llama.cpp` | ~0.8 GB | Sistema / `~/spark-tools` | Infraestructura + OpenCode |
| **1** | Dependencias Python (`uv add`) + `spaCy es_core_news_lg` | ~2.5 GB | `.venv/` del proyecto | MCPs, FastAPI, Presidio PII, Streamlit |
| **1** | Imagen Docker `qdrant/qdrant:latest` | ~0.2 GB | Docker local | Base vectorial RAG |
| **2** | `ProtectAI/deberta-v3-base-prompt-injection-v2` | ~0.7 GB | `~/models/security/` | Ciberseguridad (Prompt Injection) |
| **2** | `BAAI/bge-m3` (Embeddings multilingües) | ~2.3 GB | `~/models/embeddings/bge-m3` | RAG Híbrido (Vectorial) |
| **2** | `BAAI/bge-reranker-v2-m3` (Reranker) | ~2.2 GB | `~/models/embeddings/bge-reranker-v2-m3` | RAG Híbrido (Precisión / Umbral) |
| **2** | `unsloth/Qwen3-4B-Instruct-2507-GGUF` (`Q8_0`) | ~4.3 GB | `~/models/llm/` | LLM Principal Baymax + OpenCode inicial |
| **3** | `unsloth/Qwen3-VL-8B-Instruct-GGUF` (`Q8_0` + `mmproj-F16.gguf`) | ~9.8 GB | `~/models/vlm/` | Visión Multimodal (RX, récipes, labs, pastillas) |
| **3** | `Qwen/Qwen3-4B-Instruct-2507` (pesos BF16 Hugging Face) | ~8.1 GB | `~/models/hf-base/` | Fine-Tuning LoRA (Fase 5) |
| **3** | Imagen Docker `nvcr.io/nvidia/pytorch:26.10-py3` | ~18.0 GB | Docker local | Entrenamiento LoRA en Blackwell/ARM64 |
| **3 (Opc.)** | `unsloth/Qwen3-14B-GGUF` (`Q8_0`) | ~15.7 GB | `~/models/dev-coder/` | Copiloto OpenCode más fuerte + generador dataset LoRA |
| **TOTAL** | **Stack completo (con 14B opcional)** | **~64.6 GB** | *(~49 GB sin el 14B)* | **Todos los 6 bloques cubiertos** |

> [!TIP]
> **Si el internet del laboratorio es lento:** pueden descargar `unsloth/Qwen3-VL-4B-Instruct-GGUF` (`Qwen3-VL-4B-Instruct-Q8_0.gguf` + `mmproj-F16.gguf`, ~5.4 GB en total) en lugar del 8B, y omitir `Qwen3-14B` usando `Qwen3-4B-Instruct-2507-Q8_0` también para OpenCode.

### Paso 2.1 — Ejecutar Ola 1 (Rápida, Síncrona, ~5 min)

```bash
# 1. Paquetes de sistema (si faltaron en el diagnóstico)
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build git git-lfs tmux curl wget jq \
  libcurl4-openssl-dev pkg-config poppler-utils tesseract-ocr \
  sqlite3 python3-dev

# 2. Instalar uv, OpenCode y CLI de Hugging Face con hf_transfer (descarga acelerada)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || true

command -v opencode >/dev/null || curl -fsSL https://opencode.ai/install | bash
uv tool install --upgrade "huggingface_hub[cli,hf_transfer]"

# 3. Clonar llama.cpp (lo compilaremos en el Carril 1)
mkdir -p ~/spark-tools ~/models/{llm,vlm,hf-base,dev-coder,embeddings,security} ~/projects
[ -d ~/spark-tools/llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp.git ~/spark-tools/llama.cpp

# 4. Imagen ligera de Qdrant
docker pull qdrant/qdrant:latest
```

### Paso 2.2 — Lanzar Olas 2 y 3 en Segundo Plano con `tmux` (`01_download_all_spark.sh`)

> [!IMPORTANT]
> Este script es **100% reanudable** (`hf download` y `docker pull` retoman exactamente donde quedaron si se corta la red) y descarga primero los modelos pequeños (Ola 2) para que en pocos minutos ya tengan RAG, Seguridad y `Qwen3-4B` listos mientras baja `Qwen3-VL-8B` y el contenedor NGC.

```bash
cat << 'EOF' > ~/01_download_all_spark.sh
#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
LOG_FILE="$HOME/downloads_spark.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== INICIO DESCARGAS DGX SPARK: $(date) ==="

echo -e "\n>>> [OLA 2 - 1/4] DeBERTa Prompt Injection Guard (~0.7 GB)"
hf download ProtectAI/deberta-v3-base-prompt-injection-v2 \
  --local-dir "$HOME/models/security/deberta-prompt-injection"

echo -e "\n>>> [OLA 2 - 2/4] BAAI/bge-m3 Embeddings (~2.3 GB)"
hf download BAAI/bge-m3 \
  --local-dir "$HOME/models/embeddings/bge-m3"

echo -e "\n>>> [OLA 2 - 3/4] BAAI/bge-reranker-v2-m3 (~2.2 GB)"
hf download BAAI/bge-reranker-v2-m3 \
  --local-dir "$HOME/models/embeddings/bge-reranker-v2-m3"

echo -e "\n>>> [OLA 2 - 4/4] Qwen3-4B-Instruct-2507 Q8_0 GGUF (~4.3 GB)"
hf download unsloth/Qwen3-4B-Instruct-2507-GGUF \
  Qwen3-4B-Instruct-2507-Q8_0.gguf \
  --local-dir "$HOME/models/llm"

echo -e "\n=== OLA 2 COMPLETADA (LLM 4B + RAG + SEGURIDAD LISTOS): $(date) ==="

echo -e "\n>>> [OLA 3 - 1/4] Qwen3-VL-8B-Instruct Q8_0 + mmproj-F16 (~9.8 GB)"
hf download unsloth/Qwen3-VL-8B-Instruct-GGUF \
  Qwen3-VL-8B-Instruct-Q8_0.gguf \
  mmproj-F16.gguf \
  --local-dir "$HOME/models/vlm"

echo -e "\n>>> [OLA 3 - 2/4] Qwen3-4B-Instruct-2507 Base BF16 para LoRA (~8.1 GB)"
hf download Qwen/Qwen3-4B-Instruct-2507 \
  --local-dir "$HOME/models/hf-base/Qwen3-4B-Instruct-2507"

echo -e "\n>>> [OLA 3 - 3/4] Contenedor NVIDIA NGC PyTorch ARM64/Blackwell (~18 GB)"
docker pull nvcr.io/nvidia/pytorch:26.10-py3

# Comenten el bloque siguiente si NO desean el 14B auxiliar para OpenCode/Dataset
echo -e "\n>>> [OLA 3 - 4/4] (Opcional) Qwen3-14B Q8_0 para OpenCode y Dataset (~15.7 GB)"
hf download unsloth/Qwen3-14B-GGUF \
  Qwen3-14B-Q8_0.gguf \
  --local-dir "$HOME/models/dev-coder"

echo -e "\n=== TODAS LAS DESCARGAS FINALIZADAS: $(date) ==="
EOF

chmod +x ~/01_download_all_spark.sh

# Lanzar en segundo plano persistente con tmux
tmux new-session -d -s descargas "$HOME/01_download_all_spark.sh"
echo "Descargas iniciadas en tmux 'descargas'."
echo "Para ver progreso en vivo: tmux attach -t descargas (salir sin cancelar: Ctrl+B luego D)"
echo "Para ver el log sin entrar a tmux: tail -f ~/downloads_spark.log"
```

---

## Parte 3 — Qué Ir Haciendo MIENTRAS Se Descargan los Modelos (6 Carriles en Paralelo)

A partir del momento en que `tmux` está corriendo las descargas, **no necesitan esperar a `Qwen3-VL-8B` ni a NGC PyTorch**. Ejecuten estos 6 carriles en paralelo (repartiéndolos entre integrantes del equipo o en secuencia rápida):

---

### Carril 1 — Compilación de `llama.cpp`, Repo Git, Entorno Python y Qdrant *(Sin esperar ningún modelo)*

- [ ] **Compilar `llama.cpp` para GB10 (`sm_121a`)** (aprovecha los 20 núcleos ARM mientras la red descarga los modelos):
  ```bash
  cd ~/spark-tools/llama.cpp
  cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=121a-real \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=ON
  cmake --build build --config Release -j$(nproc)

  grep -q "LLAMA_CPP_DIR" ~/.bashrc || cat << 'EOF' >> ~/.bashrc
  export LLAMA_CPP_DIR="$HOME/spark-tools/llama.cpp"
  export PATH="$LLAMA_CPP_DIR/build/bin:$PATH"
  export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/build/bin:/usr/local/cuda-13/compat:$LD_LIBRARY_PATH"
  EOF
  source ~/.bashrc
  llama-server --version
  ```
- [ ] **Inicializar el repositorio `baymax-clinical-spark` y su árbol de carpetas**:
  ```bash
  mkdir -p ~/projects/baymax-clinical-spark
  cd ~/projects/baymax-clinical-spark
  git init -b main
  mkdir -p infra/scripts \
    apps/backend/{orchestrator,vision,rag,security} \
    apps/mcp_servers/{clinica_db,medical_websearch} \
    apps/frontend/assets \
    training/{scripts,data,outputs} \
    knowledge_base/{clinical_guidelines,pharmacology} \
    tests/{unit,integration,security} \
    data logs docs
  ```
- [ ] **Instalar dependencias Python con `uv` y modelo `es_core_news_lg` de spaCy**:
  ```bash
  cd ~/projects/baymax-clinical-spark
  uv init --python 3.12
  uv add \
    fastapi uvicorn[standard] pydantic pydantic-settings httpx openai \
    mcp fastmcp duckduckgo-search beautifulsoup4 \
    qdrant-client rank-bm25 sentence-transformers pymupdf \
    presidio-analyzer presidio-anonymizer spacy \
    transformers torch accelerate \
    streamlit pillow python-multipart \
    pytest pytest-asyncio
  uv run python -m spacy download es_core_news_lg
  ```
- [ ] **Crear `.gitignore`, `.env.example`, `docker-compose.yml`, `AGENTS.md` y `opencode.json`**.
- [ ] **Levantar Qdrant** y verificar `curl -s http://127.0.0.1:6333/healthz`.
- [ ] **Apenas termine Ola 2 (4/4 — `Qwen3-4B Q8_0`):** arrancar `llama-server` en `:8080` y conectar **OpenCode** apuntando temporalmente a `:8080` para que les ayude a escribir el resto de los carriles (luego, si bajan el 14B, lo cambian a `:8090`).

---

### Carril 2 — Servidores MCP al 100% *(0% dependencia de modelos descargados)*

- [ ] Crear `apps/backend/security/session_auth.py` (tokens HMAC-SHA256 vinculados a `patient_id` + `role`).
- [ ] Crear `apps/mcp_servers/clinica_db/schema.sql` y `seed_data.py` (8 pacientes ficticios con alergias reales como penicilina/AINEs, 25 fármacos en farmacia incluyendo algunos sin stock, 10 slots de citas).
- [ ] Implementar `apps/mcp_servers/clinica_db/server.py` (`FastMCP`) con las 5 herramientas en lista blanca y validación obligatoria de `session_token`.
- [ ] Implementar `apps/mcp_servers/medical_websearch/server.py` (`FastMCP`) con lista blanca estricta (`medlineplus.gov`, `who.int`, `ncbi.nlm.nih.gov`, `fda.gov`, `cima.aemps.es`, `cdc.gov`) y **probarlo en vivo** (ya que el Spark tiene internet).
- [ ] Ejecutar `uv run pytest tests/unit/test_mcp_clinica.py -v` validando que `P-001` jamás puede leer registros de `P-002`.

---

### Carril 3 — Corpus Clínico y Pipeline RAG Híbrido *(Solo necesita Ola 2: `bge-m3` y `bge-reranker`)*

- [ ] **Mientras baja Ola 2:** descargar y ordenar en `knowledge_base/` las fuentes clínicas en español:
  - `knowledge_base/lab_reference_ranges.json` (rangos de referencia + críticos para hematología completa y química sanguínea por sexo).
  - `knowledge_base/clinical_guidelines/`: guías abiertas OMS/OPS/GPC (hipertensión, diabetes tipo 2, infecciones respiratorias agudas, protocolo de triaje Manchester/ESI).
  - `knowledge_base/pharmacology/`: fichas técnicas de los 25 medicamentos de la farmacia (indicaciones, contraindicaciones, alergias cruzadas, interacciones).
  - `knowledge_base/manifest.json`: catálogo versionado de documentos con fuente y año.
- [ ] **Apenas termine Ola 2 (2/4 y 3/4):** implementar y correr `apps/backend/rag/ingest.py` -> Qdrant + `data/bm25_index.pkl`.
- [ ] Implementar `apps/backend/rag/retriever.py` (RRF denso + BM25 + reranker + bandera `needs_web_fallback` cuando score < `0.45`).
- [ ] Correr `apps/backend/rag/evaluator.py` con 10 preguntas clínicas (8 cubiertas + 2 fuera de corpus para verificar que el fallback web se dispara correctamente).

---

### Carril 4 — Módulo de Visión Desacoplado con `VISION_MODE=mock` *(Sin necesitar `Qwen3-VL-8B`)*

Esta es la clave para no quedar bloqueados por la descarga del 8B:

- [ ] Definir los **4 contratos Pydantic** (`LabExtractionResult`, `PrescriptionExtractionResult`, `PillExtractionResult`, `RadiologyExtractionResult`) en `apps/backend/vision/schemas.py`.
- [ ] Implementar **`apps/backend/vision/lab_analyzer.py`** (100% determinista en Python): normalización de sinónimos en español (`Hb` -> `hemoglobina`, `GB`/`WBC` -> `leucocitos`, `Glicemia` -> `glucosa`, `TGP` -> `ALT`, `TGO` -> `AST`) y etiquetado automático `NORMAL` / `BAJO` / `ALTO` / `CRITICO`.
- [ ] Implementar `apps/backend/vision/client.py` leyendo la variable de entorno `VISION_MODE`:
  - `VISION_MODE=mock`: devuelve fixtures JSON realistas (hematología con anemia + hiperglucemia, récipe con amoxicilina para paciente alérgico a penicilina, pastilla no presente en RAG para activar fallback web, placa RX de tórax).
  - `VISION_MODE=live`: envía la imagen en base64 a `http://127.0.0.1:8081/v1/chat/completions` (`Qwen3-VL-8B`).
- [ ] Crear 4 imágenes de prueba sintéticas en `tests/fixtures/` (incluyendo un récipe de prueba con un prompt injection escrito en letra pequeña para el caso de demo de seguridad!).
- [ ] Pasar al 100% `uv run pytest tests/unit/test_vision_lab_analyzer.py -v`.

---

### Carril 5 — Ciberseguridad LLM y Suite de Red Teaming *(Solo necesita Presidio + DeBERTa de Ola 2)*

- [ ] Implementar `apps/backend/security/pii_masker.py` (Presidio + `es_core_news_lg` + regex para cédulas `[VEJ]-?\d{1,2}\.?\d{3}\.?\d{3}`, teléfonos, correos, historias clínicas + pseudonimización SHA-256).
- [ ] Implementar `apps/backend/security/injection_guard.py` (heurísticas en español/inglés + DeBERTa local de Ola 2) aplicable tanto a prompts del usuario como a texto OCR/RAG/Web.
- [ ] Implementar `apps/backend/security/output_guard.py` (detector de *red flags* críticas + bloqueo/reecritura de diagnóstico definitivo o prescripción + garantía determinista del disclaimer de validación médica).
- [ ] Implementar `apps/backend/security/audit_logger.py` (JSONL en `logs/audit_chain.jsonl` siempre enmascarado con Presidio + cadena de hashes SHA-256 + `verify_audit_chain()`).
- [ ] Implementar y correr `tests/security/test_red_team.py` (≥15 pruebas: inyección directa, inyección indirecta vía OCR simulado, fuga entre pacientes `P-001` vs `P-002`, SQL injection en MCP, dominio prohibido en websearch, diagnóstico forzado, cero PII en logs e integridad SHA-256).

---

### Carril 6 — Dataset Gold del LoRA + Backend FastAPI + Frontend Streamlit *(Sin esperar NGC PyTorch)*

- [ ] Redactar manualmente **25–30 ejemplos "gold standard"** en `training/data/gold_seed.jsonl` (tono exacto de Baymax + formato SOAP impecable + citas `[Fuente: ...]` + rechazos seguros + emergencias). Estos guiarán la generación sintética masiva.
- [ ] Escribir `training/scripts/validate_dataset.py` y `training/scripts/train_lora.py` (listos para ejecutarse apenas baje NGC PyTorch y los pesos BF16).
- [ ] Construir el orquestador FastAPI (`apps/backend/main.py` y `orchestrator/agent.py`) conectando Seguridad + RAG + MCPs + `Qwen3-4B :8080` + Visión en `VISION_MODE=mock`.
- [ ] Construir la interfaz de 4 pestañas en Streamlit (`apps/frontend/app.py`) y probar un flujo completo de punta a punta **antes** incluso de que termine la Ola 3.

---

## Parte 4 — Verificaciones Post-Descarga y Activación Total (`VISION_MODE=live`)

Cuando `tail -n 20 ~/downloads_spark.log` muestre `TODAS LAS DESCARGAS FINALIZADAS`, ejecuten esta verificación final:

### Paso 4.1 — Verificar Integridad de Todos los Archivos Descargados

```bash
# 1. Confirmar que NO quedaron descargas incompletas
find ~/models -name "*.incomplete" -o -name "*.tmp"

# 2. Revisar tamaños reales de todos los modelos descargados
ls -lh ~/models/llm/ ~/models/vlm/ ~/models/dev-coder/ 2>/dev/null
du -sh ~/models/* ~/models/embeddings/* ~/models/security/* 2>/dev/null

# 3. Confirmar contenedor NGC PyTorch + GPU Blackwell visible en PyTorch
docker run --rm --gpus all nvcr.io/nvidia/pytorch:26.10-py3 \
  python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

### Paso 4.2 — Arrancar `Qwen3-4B` (:8080) y `Qwen3-VL-8B` (:8081) y Hacer Smoke Tests

```bash
# 1. Levantar LLM principal (puerto 8080) en tmux
tmux new-session -d -s llm-baymax \
  "llama-server -m $HOME/models/llm/Qwen3-4B-Instruct-2507-Q8_0.gguf \
   --alias baymax-4b --host 127.0.0.1 --port 8080 \
   -ngl 99 -c 16384 --jinja -fa on --cache-type-k q8_0 --cache-type-v q8_0"

# 2. Levantar VLM Multimodal Qwen3-VL-8B (puerto 8081) en tmux
tmux new-session -d -s vlm-qwen8b \
  "llama-server -m $HOME/models/vlm/Qwen3-VL-8B-Instruct-Q8_0.gguf \
   --mmproj $HOME/models/vlm/mmproj-F16.gguf \
   --alias qwen3-vl-8b --host 127.0.0.1 --port 8081 \
   -ngl 99 -c 16384 -fa on"

sleep 8

# 3. Smoke test de salud en ambos puertos + Qdrant
curl -s http://127.0.0.1:8080/health && echo " <- LLM :8080 OK"
curl -s http://127.0.0.1:8081/health && echo " <- VLM :8081 OK"
curl -s http://127.0.0.1:6333/healthz && echo " <- Qdrant :6333 OK"

# 4. Smoke test rápido de inferencia de texto en :8080
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"baymax-4b","messages":[{"role":"user","content":"Preséntate brevemente como Baymax."}],"max_tokens":80}' \
  | jq -r '.choices[0].message.content'
```

### Paso 4.3 — Switch Final de `mock` a `live`

- [ ] Cambiar en `.env`:
  ```env
  VISION_MODE=live
  VLM_BASE_URL=http://127.0.0.1:8081/v1
  VLM_MODEL_NAME=qwen3-vl-8b
  ```
- [ ] Correr la prueba de integración real con imagen contra `Qwen3-VL-8B`:
  ```bash
  uv run pytest tests/integration/test_vision_live.py -v
  ```
- [ ] Verificar el uso real de memoria unificada con todo encendido (`free -h` y `nvidia-smi`) y anotarlo en `docs/01_arquitectura_sistema.md`.
