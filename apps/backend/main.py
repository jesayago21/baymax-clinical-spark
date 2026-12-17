"""API FastAPI principal de Baymax Clinical Assistant (DGX Spark).

Arranque en el DGX Spark:
    uv run uvicorn apps.backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from apps.backend.orchestrator.agent import BaymaxClinicalOrchestrator
from apps.backend.security.rate_limit import SlidingWindowLimiter, env_int
from apps.backend.security.session_auth import (
    SessionAuthError,
    SessionClaims,
    SessionRole,
    create_session_token,
    verify_session_token,
)
from apps.backend.vision.schemas import StudyChoice
from apps.mcp_servers.clinica_db.seed_data import resolve_db_path
from apps.mcp_servers.clinica_db.service import (
    check_pharmacy_availability_impl,
    get_patient_history_impl,
    get_patient_profile_impl,
    list_appointments_impl,
)

app = FastAPI(
    title="Baymax Clinical Assistant API (DGX Spark)",
    version="0.1.0",
    description="Backend Zero-Trust con LLM local + LoRA, Visión Qwen3-VL, RAG Híbrido y MCPs.",
)

orchestrator = BaymaxClinicalOrchestrator()


# OWASP LLM10 (consumo sin límite): el Spark es compartido, así que nadie puede acaparar el modelo
MAX_MESSAGE_CHARS = 2000
MAX_IMAGE_BYTES = env_int("VISION_MAX_IMAGE_MB", 15) * 1024 * 1024  # Igual que maxUploadSize de .streamlit/config.toml
limiter = SlidingWindowLimiter()


@app.middleware("http")
async def rate_limit(request: Request, call_next: Any) -> Any:
    client = request.client.host if request.client else "?"
    if request.method == "POST" and request.url.path in ("/chat", "/vision/analyze"):
        key, limit = "consulta:" + (request.headers.get("authorization") or client), env_int("RATE_LIMIT_CHAT_PER_MINUTE", 20)
    elif request.method == "POST" and request.url.path == "/auth/session":
        key, limit = "sesion:" + client, env_int("RATE_LIMIT_SESSIONS_PER_MINUTE", 60)
    else:
        return await call_next(request)
    if limiter.over_limit(key, limit):
        return JSONResponse(status_code=429, content={"detail": "Demasiadas consultas seguidas. Espera un minuto."})
    return await call_next(request)


class SessionLoginRequest(BaseModel):
    patient_id: str = Field(..., examples=["P-001"])
    role: SessionRole = "patient"
    assigned_patient_ids: list[str] | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    requested_patient_id: str | None = None
    save_soap_draft: bool = False
    auto_schedule_specialty: str | None = None


class AppointmentRequest(BaseModel):
    specialty: str = Field(..., min_length=3, max_length=80)
    # Sin valor: la prioridad calculada en la última consulta. Un paciente no puede elegir la suya.
    priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"] | None = None
    reason_summary: str | None = Field(None, min_length=5, max_length=500)


def _extract_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Falta header Authorization: Bearer <session_token>.")
    return authorization.split(" ", 1)[1].strip()


def _session(authorization: str | None) -> tuple[str, SessionClaims]:
    """Token y datos de una sesión válida, o error 401 para que la interfaz pida entrar de nuevo."""
    token = _extract_bearer(authorization)
    try:
        return token, verify_session_token(token)
    except SessionAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def _require_staff(authorization: str | None) -> None:
    if _session(authorization)[1].role == "patient":
        raise HTTPException(status_code=403, detail="Solo el personal de la clínica puede ver el registro de actividad.")


def _probe_url(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False


def _loaded_lora(llm_root: str) -> str | None:
    """Nombre del adaptador activo en llama-server: confirma que se está usando el modelo nuevo."""
    try:
        with urllib.request.urlopen(f"{llm_root}/lora-adapters", timeout=2) as resp:  # noqa: S310
            active = [a for a in json.loads(resp.read().decode("utf-8")) if a.get("scale", 0) > 0]
    except Exception:  # noqa: BLE001
        return None
    if not active:
        return None
    name, scale = Path(active[0]["path"]).name, float(active[0]["scale"])
    return name if scale == 1 else f"{name} (intensidad {scale:g})"


@app.post("/auth/session")
def create_session(req: SessionLoginRequest) -> dict[str, Any]:
    """Emite un token HMAC-SHA256 vinculado estrictamente al paciente seleccionado."""
    try:
        token = create_session_token(
            req.patient_id,
            role=req.role,
            assigned_patient_ids=req.assigned_patient_ids,
        )
        claims = verify_session_token(token)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    orchestrator.audit.log_event(
        "AUTH_SESSION_CREATED",
        {"role": claims.role},
        patient_id=claims.patient_id,
        session_id=claims.session_id,
    )
    prof = get_patient_profile_impl(token)
    return {
        "ok": True,
        "session_token": token,
        "session_id": claims.session_id,
        "patient_id": claims.patient_id,
        "role": claims.role,
        "profile_preview": prof.get("profile") if prof.get("ok") else None,
    }


@app.post("/chat")
def clinical_chat(
    req: ChatRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    token = _extract_bearer(authorization)
    return orchestrator.handle_clinical_turn(
        session_token=token,
        user_message=req.message,
        requested_patient_id=req.requested_patient_id,
        save_soap_draft=req.save_soap_draft,
        auto_schedule_specialty=req.auto_schedule_specialty,
    )


@app.post("/vision/analyze")
async def vision_analyze(
    # «auto»: el modelo de visión dice primero qué es la foto. Sin mensaje, se usa la pregunta habitual de ese tipo
    study_type: StudyChoice = Form("auto"),
    message: str = Form("", max_length=MAX_MESSAGE_CHARS),
    save_soap_draft: bool = Form(False),
    auto_schedule_specialty: str | None = Form(None),
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    token = _extract_bearer(authorization)
    image_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="La imagen subida está vacía.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"La imagen pesa más de {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    return orchestrator.handle_clinical_turn(
        session_token=token,
        user_message=message,
        vision_bytes=image_bytes,
        study_type=study_type,
        save_soap_draft=save_soap_draft,
        auto_schedule_specialty=auto_schedule_specialty or None,
    )


@app.get("/pharmacy")
def pharmacy_lookup(query: str) -> dict[str, Any]:
    return check_pharmacy_availability_impl(query)


@app.post("/appointments")
def book_appointment(
    req: AppointmentRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    token, _ = _session(authorization)
    return orchestrator.book_appointment(token, req.specialty, priority=req.priority, reason=req.reason_summary)


@app.post("/notes/draft")
def save_note_draft(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Guarda como borrador sin validar la nota SOAP de la última consulta de la sesión."""
    token, _ = _session(authorization)
    return orchestrator.save_last_note(token)


@app.get("/patient/summary")
def patient_summary(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Ficha, consultas anteriores y citas del paciente de la sesión."""
    token, _ = _session(authorization)
    return {
        "ok": True,
        "profile": get_patient_profile_impl(token).get("profile"),
        "records": get_patient_history_impl(token, limit=10).get("records", []),
        "appointments": list_appointments_impl(token).get("appointments", []),
    }


@app.get("/audit/logs")
def get_audit_logs(limit: int = 40, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _require_staff(authorization)
    return {
        "ok": True,
        "entries": orchestrator.audit.read_recent(limit=limit),
    }


@app.get("/audit/verify")
def verify_audit(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _require_staff(authorization)
    return orchestrator.audit.verify_chain()


@app.get("/health")
def health_check() -> dict[str, Any]:
    llm_root = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1").replace("/v1", "")
    vlm_root = os.getenv("VLM_BASE_URL", "http://127.0.0.1:8081/v1").replace("/v1", "")
    qdrant_root = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
    db_file = Path(resolve_db_path())

    return {
        "ok": True,
        "vision_mode": os.getenv("VISION_MODE", "mock"),
        "services": {
            "llm_baymax_8080": _probe_url(f"{llm_root}/health"),
            "vlm_qwen_8081": _probe_url(f"{vlm_root}/health"),
            "qdrant_6333": _probe_url(f"{qdrant_root}/healthz"),
            "clinica_sqlite_ready": db_file.exists(),
        },
        "lora": _loaded_lora(llm_root),
        "rag_mode": "hibrido" if orchestrator.semantic_triage else "solo_lexico",
        "injection_guard": orchestrator.injection_engine,
        "websearch_enabled": os.getenv("WEBSEARCH_ENABLED", "false").strip().lower() == "true",
        "audit_chain": orchestrator.audit.verify_chain(),
    }
