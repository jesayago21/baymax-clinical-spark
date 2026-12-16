"""Servidor MCP `clinica-db` (FastMCP) con lista blanca estricta de 6 herramientas.

Arranque estándar (stdio para OpenCode o clientes MCP):
    uv run python -m apps.mcp_servers.clinica_db.server

Seguridad aplicada:
- Solo expone las 6 herramientas declaradas en `ALLOWED_CLINICA_TOOLS`.
- Cero herramientas de SQL arbitrario, disco o shell.
- Toda herramienta con datos de paciente exige `session_token` HMAC-SHA256.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

# Garantizar importaciones absolutas incluso si se ejecuta como archivo directo
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from fastmcp import FastMCP
except ImportError:  # Compatibilidad con `mcp` SDK 1.x
    from mcp.server.fastmcp import FastMCP

from apps.mcp_servers.clinica_db.service import (
    ALLOWED_CLINICA_TOOLS,
    check_drug_interactions_impl,
    check_pharmacy_availability_impl,
    get_patient_history_impl,
    get_patient_profile_impl,
    save_draft_soap_note_impl,
    schedule_priority_appointment_impl,
)

mcp = FastMCP(
    "clinica-db",
    instructions=(
        "Servidor MCP oficial de la clínica para Baymax Clinical Assistant. "
        "Todas las consultas de pacientes exigen un session_token HMAC válido y "
        "mantienen aislamiento estricto por paciente. Nunca emitas diagnósticos definitivos."
    ),
)


@mcp.tool(name="get_patient_profile")
def get_patient_profile(
    session_token: str,
    requested_patient_id: str | None = None,
) -> dict[str, Any]:
    """Devuelve perfil, alergias, condiciones crónicas e IMC del paciente autenticado.

    Si se intenta consultar un `requested_patient_id` distinto al del token de paciente,
    retorna `ERROR_ISOLATION_VIOLATION` sin acceder a la base de datos.
    """
    return get_patient_profile_impl(
        session_token=session_token,
        requested_patient_id=requested_patient_id,
    )


@mcp.tool(name="get_patient_history")
def get_patient_history(
    session_token: str,
    limit: int = 5,
    requested_patient_id: str | None = None,
) -> dict[str, Any]:
    """Devuelve hasta `limit` (máx. 20) registros médicos previos del paciente autenticado."""
    return get_patient_history_impl(
        session_token=session_token,
        limit=limit,
        requested_patient_id=requested_patient_id,
    )


@mcp.tool(name="check_pharmacy_availability")
def check_pharmacy_availability(query: str) -> dict[str, Any]:
    """Busca medicamentos en la farmacia de la clínica por nombre o principio activo.

    Si algún medicamento coincide con stock 0, sugiere automáticamente alternativas
    en stock dentro de la misma clase terapéutica.
    """
    return check_pharmacy_availability_impl(query=query)


@mcp.tool(name="check_drug_interactions")
def check_drug_interactions(
    session_token: str,
    medications: str,
    requested_patient_id: str | None = None,
) -> dict[str, Any]:
    """Revisa alergias, interacciones y precauciones de uno o varios medicamentos para el paciente.

    Reglas deterministas respaldadas por las fichas técnicas de CIMA-AEMPS, con cita por alerta.
    """
    return check_drug_interactions_impl(
        session_token=session_token,
        medications=medications,
        requested_patient_id=requested_patient_id,
    )


@mcp.tool(name="schedule_priority_appointment")
def schedule_priority_appointment(
    session_token: str,
    specialty: str,
    priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"],
    reason_summary: str,
    requested_patient_id: str | None = None,
) -> dict[str, Any]:
    """Agenda el próximo horario médico disponible acorde a la prioridad de triaje."""
    return schedule_priority_appointment_impl(
        session_token=session_token,
        specialty=specialty,
        priority=priority,
        reason_summary=reason_summary,
        requested_patient_id=requested_patient_id,
    )


@mcp.tool(name="save_draft_soap_note")
def save_draft_soap_note(
    session_token: str,
    soap_json: dict[str, Any],
    specialty: str = "Orientación Clínica Baymax",
    requested_patient_id: str | None = None,
) -> dict[str, Any]:
    """Guarda un borrador de nota clínica SOAP (claves S, O, A, P) SIEMPRE pendiente de validación médica."""
    return save_draft_soap_note_impl(
        session_token=session_token,
        soap_json=soap_json,
        specialty=specialty,
        requested_patient_id=requested_patient_id,
    )


__all__ = [
    "ALLOWED_CLINICA_TOOLS",
    "mcp",
    "get_patient_profile",
    "get_patient_history",
    "check_pharmacy_availability",
    "check_drug_interactions",
    "schedule_priority_appointment",
    "save_draft_soap_note",
]


if __name__ == "__main__":
    mcp.run(transport="stdio")
