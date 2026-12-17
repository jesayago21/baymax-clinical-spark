# Baymax Clinical Assistant — NVIDIA DGX Spark

> **¿Vas a entrenar o probar en el Spark?** Sigue [00_PASOS_EN_ORDEN.md](00_PASOS_EN_ORDEN.md): todos los comandos, en orden.

Proyecto final de **IA Aplicada (Universidad + Soutec)** corriendo localmente sobre **NVIDIA DGX Spark** (GB10 Grace Blackwell `aarch64`, 128 GB de memoria unificada).

## Los 6 Bloques Implementados

1. **Infraestructura Local (`infra/scripts/`, `docker-compose.yml`):** `llama.cpp` compilado para Blackwell `sm_121a` sirviendo `Qwen3-4B-Instruct-2507 Q8_0` + LoRA (`:8080`), `Qwen3-VL` (`:8081`) y Qdrant (`:6333`).
2. **Multimodalidad (`apps/backend/vision/`):** 4 pipelines (`lab_sheet`, `recipe_ocr`, `pill_or_label`, `xray_scan`) con `lab_analyzer.py` determinista (cero errores aritméticos) y switch `VISION_MODE=mock|live`.
3. **Servidores MCP (`apps/mcp_servers/`):**
   - `clinica-db` (`FastMCP`): lista blanca de 6 herramientas (perfil, historial, farmacia, **interacciones medicamentosas**, citas y SOAP), SQL 100% parametrizado, validación HMAC `session_token` y borradores SOAP siempre con `validated_by_doctor=0`.
   - `medical-websearch` (`FastMCP`): respaldo del RAG restringido a `medlineplus.gov`, `who.int`, `ncbi.nlm.nih.gov`, `fda.gov`, `cima.aemps.es` y `cdc.gov` + APIs oficiales públicas y sanitización anti-inyección.
4. **RAG Clínico Híbrido (`knowledge_base/`, `apps/backend/rag/`):** 1.267 fragmentos de fichas técnicas, guías y protocolos en Qdrant (`bge-m3`) + BM25 + RRF + `bge-reranker-v2-m3`. Cada fragmento lleva su cita `[Fuente: ...]`; si nada es relevante, el sistema lo dice en lugar de inventar.
5. **Fine-Tuning LoRA Baymax + SOAP (`training/`):** 248 casos (`206` train / `21` val / `21` test), 14 de ellos de intentos de manipulación. El contexto de cada uno sale del mismo RAG, las mismas reglas y el mismo prompt que usa la aplicación; las respuestas están escritas a mano y pendientes de revisión médica. `validate_dataset.py` comprueba que cada cita y cada cifra estén en el contexto. Entrenamiento en BF16 dentro del contenedor NVIDIA y comparación base contra LoRA con `eval_lora.py`.
6. **Ciberseguridad LLM (`apps/backend/security/`, `tests/security/test_red_team.py`):** Tokens HMAC Zero-Trust, Presidio PII masking antes de logs, guardia DeBERTa + heurísticas contra prompt injection directo e indirecto (OCR/Web), Output Guard anti-diagnóstico definitivo + Red Flags, auditoría inmutable con cadena SHA-256, topes de uso y salida sin HTML. Las pruebas de la clase de auditoría (OWASP LLM 2025) están en `tests/security/test_auditoria_clase.py`. OpenCode usa el modelo base con el MCP `clinica-db` (`opencode.json`).

---

## Puesta en marcha en el DGX Spark

La guía paso a paso, con tiempos y solución de problemas, está en [GUIA_SPARK.md](GUIA_SPARK.md). Resumen:

```bash
./infra/scripts/00_check_spark.sh                  # ¿está todo instalado? Solo mira, no cambia nada
./infra/scripts/03_start_llm_stack.sh              # modelos: lenguaje :8080 y visión :8081
./infra/scripts/04_start_app.sh                    # Qdrant, base clínica, backend :8000 e interfaz :8501

./training/scripts/train_on_spark.sh --check       # ¿la GPU rinde bien?
./training/scripts/train_on_spark.sh --speed-test  # ¿cuánto va a tardar?
./training/scripts/train_on_spark.sh               # entrenar

./infra/scripts/05_swap_lora.sh                    # poner en uso el modelo nuevo
uv run --no-sync python training/scripts/eval_lora.py   # comparar base y LoRA
```

Pruebas: `uv run --no-sync pytest tests -q`

### Cómo se usa

1. **Entra.** Elige quién eres (paciente, enfermería, recepción o médico) y un paciente de la lista. No hay contraseña: es una demostración con pacientes inventados.
2. **Pregunta.** Escribe, adjunta una foto o pulsa uno de los ejemplos.
3. **Revisa.** Arriba salen los avisos y la prioridad, que calculan reglas fijas; debajo, la respuesta del modelo con sus fuentes. Después puedes pedir una cita o guardar la nota para el médico.

El personal ve además **Registro de actividad** (quién hizo qué, sin datos personales) y **Estado del sistema**.

### Visión real (`Qwen3-VL`)

Con un Qwen3-VL (4B u 8B) y su `mmproj` en `~/models/vlm`, pon `VISION_MODE=live` en `.env` y repite `03_start_llm_stack.sh` y `04_start_app.sh`. Con `VISION_MODE=mock` la lectura de imágenes devuelve siempre el mismo ejemplo.

### Historial

Todos los cambios, con sus motivos, límites y pendientes, están en [BITACORA_CAMBIOS.md](BITACORA_CAMBIOS.md).
