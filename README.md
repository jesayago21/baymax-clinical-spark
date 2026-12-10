# Baymax Clinical Assistant — NVIDIA DGX Spark

Proyecto final de **IA Aplicada (Universidad + Soutec)** sobre **NVIDIA DGX Spark** (GB10 Blackwell `aarch64`, 128 GB de memoria unificada).

## Módulos implementados (Carril 2 — Servidores MCP + Aislamiento Zero-Trust)

- **`apps/backend/security/session_auth.py`**: Emisión y verificación de tokens firmados **HMAC-SHA256** vinculados a un `patient_id` y `role` (`patient` / `doctor`), con aislamiento estricto entre pacientes (`ERROR_ISOLATION_VIOLATION`) y seudonimización para logs sin PII.
- **`apps/mcp_servers/clinica_db/`**:
  - `schema.sql` y `seed_data.py`: Base de datos SQLite sintética (8 pacientes con alergias reales como penicilina/AINEs/sulfas, 9 historiales previos validados, 25 fármacos en farmacia con 5 en stock 0 para sugerir alternativas, 12 horarios de citas por prioridad).
  - `service.py` y `server.py` (`FastMCP`): Lista blanca estricta de 5 herramientas (`get_patient_profile`, `get_patient_history`, `check_pharmacy_availability`, `schedule_priority_appointment`, `save_draft_soap_note`). Cero SQL dinámico y borradores SOAP siempre con `validated_by_doctor = 0`.
- **`apps/mcp_servers/medical_websearch/`**:
  - `service.py` y `server.py` (`FastMCP`): Búsqueda médica controlada como respaldo del RAG, restringida estrictamente a `medlineplus.gov`, `who.int`, `ncbi.nlm.nih.gov`, `fda.gov`, `cima.aemps.es` y `cdc.gov`, con limpieza HTML y neutralización de prompt injection indirecto.

## Montaje rápido en el DGX Spark

```bash
# 1. Clonar o actualizar el repositorio en el Spark
git pull origin main

# 2. Configurar variables de entorno locales
cp .env.example .env
# Genera y coloca un SESSION_HMAC_SECRET aleatorio en .env:
python3 -c "import secrets; print('SESSION_HMAC_SECRET=' + secrets.token_hex(32))"

# 3. Sincronizar dependencias (o añadir ddgs/beautifulsoup4 si ya tenías .venv)
uv sync --extra dev

# 4. Inicializar la base de datos sintética de la clínica (./data/clinica.db)
uv run python -m apps.mcp_servers.clinica_db.seed_data

# 5. Ejecutar la suite unitaria de MCPs y aislamiento de pacientes
uv run pytest tests/unit/test_mcp_clinica.py -v

# 6. Probar en vivo el servidor medical-websearch (con salida a internet del Spark)
uv run python tests/integration/test_mcp_websearch_live.py
```

### Conexión directa desde OpenCode en el Spark

Exporta `SESSION_HMAC_SECRET` en tu shell antes de abrir `opencode`:

```bash
export SESSION_HMAC_SECRET="$(grep '^SESSION_HMAC_SECRET=' .env | cut -d= -f2)"
opencode
# Dentro de OpenCode verifica con: /mcp
```
