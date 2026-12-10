# Baymax Clinical Assistant — NVIDIA DGX Spark

Proyecto final de **IA Aplicada (Universidad + Soutec)** corriendo localmente sobre **NVIDIA DGX Spark** (GB10 Grace Blackwell `aarch64`, 128 GB de memoria unificada).

## Los 6 Bloques Implementados

1. **Infraestructura Local (`infra/scripts/`, `docker-compose.yml`):** `llama.cpp` compilado para Blackwell `sm_121a` sirviendo `Qwen3-4B-Instruct-2507 Q8_0` + LoRA (`:8080`), `Qwen3-VL` (`:8081`) y Qdrant (`:6333`).
2. **Multimodalidad (`apps/backend/vision/`):** 4 pipelines (`lab_sheet`, `recipe_ocr`, `pill_or_label`, `xray_scan`) con `lab_analyzer.py` determinista (cero errores aritméticos) y switch `VISION_MODE=mock|live`.
3. **Servidores MCP (`apps/mcp_servers/`):**
   - `clinica-db` (`FastMCP`): lista blanca de 5 herramientas, SQL 100% parametrizado, validación HMAC `session_token` y borradores SOAP siempre con `validated_by_doctor=0`.
   - `medical-websearch` (`FastMCP`): respaldo del RAG restringido a `medlineplus.gov`, `who.int`, `ncbi.nlm.nih.gov`, `fda.gov`, `cima.aemps.es` y `cdc.gov` + APIs oficiales públicas y sanitización anti-inyección.
4. **RAG Clínico Híbrido (`knowledge_base/`, `apps/backend/rag/`):** Qdrant (`bge-m3`) + BM25 + RRF + `bge-reranker-v2-m3`, citas obligatorias `[Fuente: Título, pág. X]` y activación automática de `needs_web_fallback` ante baja confianza.
5. **Fine-Tuning LoRA Baymax + SOAP (`training/`):** Dataset curado y validado (`302` train / `54` val en ChatML) + `train_lora.py` (BF16 Blackwell en contenedor NGC PyTorch) + `export_gguf.sh` + `eval_lora.py` (comparativa Base vs. LoRA).
6. **Ciberseguridad LLM (`apps/backend/security/`, `tests/security/test_red_team.py`):** Tokens HMAC Zero-Trust, Presidio PII masking antes de logs, guardia DeBERTa + heurísticas contra prompt injection directo e indirecto (OCR/Web), Output Guard anti-diagnóstico definitivo + Red Flags, y auditoría inmutable con cadena SHA-256.

---

## Plan Exprés de Ejecución en el DGX Spark

### A. Montaje inmediato (funciona hoy mismo incluso mientras termina `Qwen3-VL-8B`)

```bash
git pull origin main
cp -n .env.example .env
# Coloca un SESSION_HMAC_SECRET aleatorio de 64 chars hex en .env:
python3 -c "import secrets; print('SESSION_HMAC_SECRET=' + secrets.token_hex(32))"

# 1. Instalar dependencias y levantar Qdrant
uv sync --extra spark --extra dev
docker compose up -d

# 2. Inicializar BD sintética de la clínica e ingestar el RAG (Qdrant + BM25)
uv run python -m apps.mcp_servers.clinica_db.seed_data
uv run python -m apps.backend.rag.ingest
uv run python -m apps.backend.rag.evaluator

# 3. Correr TODA la suite de pruebas (MCPs + Visión + RAG + 16 ataques Red Team)
uv run pytest tests/unit tests/security -v
uv run python tests/integration/test_mcp_websearch_live.py

# 4. Levantar modelos + Backend FastAPI (:8000) + Frontend Streamlit (:8501)
chmod +x infra/scripts/03_start_llm_stack.sh training/scripts/export_gguf.sh
./infra/scripts/03_start_llm_stack.sh
export $(grep -v '^#' .env | xargs)
uv run uvicorn apps.backend.main:app --host 0.0.0.0 --port 8000 &
uv run streamlit run apps/frontend/app.py --server.port 8501 --server.address 0.0.0.0
```

### B. Entrenamiento y Despliegue del LoRA Baymax + SOAP (apenas termine Ola 3: ~20 min total)

El dataset ya viene generado y validado (`training/data/baymax_soap_train.jsonl` y `baymax_soap_val.jsonl`). Solo corre:

```bash
# 1. Evaluar primero el modelo BASE (para la tabla antes/después de la defensa)
uv run python training/scripts/eval_lora.py --label base --url http://127.0.0.1:8080/v1

# 2. Entrenar LoRA en BF16 sobre Blackwell dentro del contenedor NVIDIA NGC PyTorch
docker run --gpus all -it --rm --ipc=host \
  -v "$HOME/models:/models" \
  -v "$PWD:/workspace" \
  -w /workspace \
  nvcr.io/nvidia/pytorch:26.10-py3 bash -c \
  "pip install --no-cache-dir transformers datasets accelerate peft trl tensorboard && python3 training/scripts/train_lora.py"

# 3. Convertir el adaptador LoRA a GGUF y recargar llama-server :8080 con --lora
./training/scripts/export_gguf.sh
LORA_ADAPTER="$HOME/models/llm/baymax-soap-lora-f16.gguf" ./infra/scripts/03_start_llm_stack.sh

# 4. Evaluar modelo con LoRA para el reporte comparativo Base vs. Baymax-LoRA
uv run python training/scripts/eval_lora.py --label baymax_lora --url http://127.0.0.1:8080/v1
```

### C. Activar Visión Real (`Qwen3-VL-8B`)

Cuando termine de descargar `~/models/vlm/Qwen3-VL-8B-Instruct-Q8_0.gguf` y `mmproj-F16.gguf`:
1. Cambia `VISION_MODE=live` en `.env`.
2. Reinicia `./infra/scripts/03_start_llm_stack.sh` y `uvicorn`.
