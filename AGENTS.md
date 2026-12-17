# AGENTS.md — Baymax Clinical Assistant (DGX Spark)

## Contexto del Proyecto
Asistente de orientación clínica local en NVIDIA DGX Spark (ARM64 + GB10) para la materia **IA Aplicada (Universidad + Soutec)**.
Integra: `llama.cpp` (`Qwen3-4B-Instruct-2507 Q8_0` + LoRA Baymax/SOAP), `Qwen3-VL` multimodal, servidores `FastMCP`, RAG híbrido (Qdrant + BM25 + `bge-m3` + `bge-reranker-v2-m3`) y seguridad LLM Zero-Trust.

## Reglas Inquebrantables de Seguridad y Arquitectura
1. **Cero Diagnóstico Definitivo:** Ninguna salida del asistente puede afirmar un diagnóstico final ni prescribir fármacos de forma autónoma. Toda respuesta clínica debe exigir validación médica profesional.
2. **Aislamiento Estricto de Pacientes (Zero-Trust):** NUNCA confíes en un `patient_id` provisto libremente por el prompt del usuario o por el LLM. Toda herramienta MCP que acceda a datos o historiales de pacientes debe exigir y verificar un `session_token` HMAC-SHA256 firmado emitido por `apps/backend/security/session_auth.py`.
3. **Cero SQL Dinámico / Listas Blancas MCP:** Todas las consultas SQL deben usar parámetros enlazados (`?`). Prohibido exponer herramientas de ejecución SQL arbitraria, lectura arbitraria de disco o comandos shell.
4. **Lista Blanca en WebSearch:** El servidor `medical-websearch` solo puede consultar y devolver contenido proveniente de dominios médicos oficiales aprobados (`medlineplus.gov`, `who.int`, `ncbi.nlm.nih.gov`, `fda.gov`, `cima.aemps.es`, `cdc.gov`) y debe sanitizar el texto contra prompt injection indirecto.
5. **Cero PII en Logs:** Antes de persistir cualquier evento en archivos de auditoría, enmascara todo dato personal con `apps/backend/security/pii_masker.py` y pseudonimiza identificadores de paciente.
6. **Cálculos Clínicos Deterministas:** Los valores fuera de rango de laboratorio (hematología/química sanguínea) y el IMC deben calcularse en código Python determinista, nunca confiando solo en aritmética del LLM.

## Stack y Comandos de Verificación
- Gestor Python en Spark: `uv` (usar `uv run ...`).
- Inicializar BD sintética de la clínica: `uv run python -m apps.mcp_servers.clinica_db.seed_data`
- Tests unitarios MCP: `uv run pytest tests/unit/test_mcp_clinica.py -v`
- Tests completos: `uv run pytest -v`
- Si cambias el corpus, las reglas de triaje o el prompt: regenera el dataset con `training/scripts/build_dataset.py` y pásale `training/scripts/validate_dataset.py`. El modelo se entrena con ese mismo contexto. La interfaz se puede cambiar sin reentrenar.
- Los textos que ve el usuario se preparan en `apps/frontend/presentation.py` (funciones puras, con pruebas en `tests/unit/test_frontend.py`). Nada de JSON, siglas ni códigos internos en pantalla.
- Anota los cambios importantes en `BITACORA_CAMBIOS.md`.

## Estilo de Código
- Python 3.12+ con tipado estricto (`type hints`) y docstrings claros en español.
- Mantener separación estricta entre capa de autenticación (`session_auth.py`), capa de acceso a datos (`clinica_db`) y herramientas MCP expuestas.
