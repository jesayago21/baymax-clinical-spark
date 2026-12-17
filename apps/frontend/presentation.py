"""Convierte lo que devuelve el backend en textos que entiende cualquier persona.

Son funciones puras, sin Streamlit, para poder probarlas (`tests/unit/test_frontend.py`).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

ROLES = {"patient": "Paciente", "nurse": "Enfermería", "reception": "Recepción", "doctor": "Médico"}
STUDIES = {
    "lab_sheet": "Examen de laboratorio",
    "recipe_ocr": "Récipe médico",
    "pill_or_label": "Caja o etiqueta de un medicamento",
    "xray_scan": "Radiografía",
}
# Para frases como «Leí la foto como un récipe médico»
_STUDIES_IN_TEXT = {
    "lab_sheet": "un examen de laboratorio",
    "recipe_ocr": "un récipe médico",
    "pill_or_label": "la caja o etiqueta de un medicamento",
    "xray_scan": "una radiografía",
}
SOAP_TITLES = {
    "S": "Lo que cuenta el paciente (S)",
    "O": "Datos y mediciones (O)",
    "A": "Valoración preliminar (A)",
    "P": "Qué se sugiere (P)",
}

# prioridad -> (estilo del aviso, texto para el paciente, texto para el personal)
_PRIORITY = {
    "CRITICA": ("error", "Urgencia: llama a emergencias o ve ahora a la sala de urgencias más cercana", "Prioridad crítica: atender de inmediato"),
    "ALTA": ("warning", "Prioridad alta: conviene que te vea un médico hoy", "Prioridad alta: atender hoy"),
    "MEDIA": ("info", "Prioridad media: consulta en uno o dos días", "Prioridad media: atender en 24 a 48 horas"),
    "BAJA": ("success", "Prioridad baja: puede esperar a tu próxima consulta", "Prioridad baja: consulta programada"),
}


def priority_notice(result: dict[str, Any], role: str) -> tuple[str, str] | None:
    """`(estilo, texto)` del aviso de prioridad, o None en un saludo o un mensaje bloqueado."""
    triage = result.get("triage") or {}
    if triage.get("priority") not in _PRIORITY or (result.get("rag") or {}).get("mode") == "small_talk":
        return None
    style, for_patient, for_staff = _PRIORITY[triage["priority"]]
    reasons = ["no se detectaron signos de alarma" if r == "sin criterios de alarma" else r for r in triage.get("reasons") or []]
    text = f"**{for_patient if role == 'patient' else for_staff}.**"
    return style, f"{text} Motivo: {'; '.join(reasons)}." if reasons else text


_CITATION = re.compile(r"\s*\[\s*Fuente:\s*([^\]]+?)\s*\]", re.IGNORECASE)


def number_citations(text: str, citations: list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """Cambia cada `[Fuente: ...]` por un número y devuelve las fuentes usadas, en orden.

    Una cita que no está entre los documentos recuperados no es comprobable, y se dice.
    """
    known = {c["citation"].strip("[] ").removeprefix("Fuente:").strip().lower(): c for c in citations}
    used: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        source = known.get(name.lower())
        if source is None:
            return " *(fuente no comprobada)*"
        if name.lower() not in [u["name"].lower() for u in used]:
            used.append({"name": name, "url": source.get("url") or ""})
        return f" \\[{[u['name'].lower() for u in used].index(name.lower()) + 1}\\]"

    return _CITATION.sub(replace, text), used


def sources_line(used: list[dict[str, str]]) -> str:
    items = [f"\\[{n}\\] [{u['name']}]({u['url']})" if u["url"] else f"\\[{n}\\] {u['name']}" for n, u in enumerate(used, 1)]
    return "Fuentes: " + " · ".join(items)


def consulted_line(citations: list[dict[str, Any]]) -> str | None:
    """Si la respuesta no cita, qué documentos recibió Baymax para contestar.

    No dice que cada frase salga de ahí, solo qué se consultó. El modelo entrenado cita menos que el
    original (eval_lora.py en el Spark, 17 de diciembre), y sin esto la persona no vería ninguna fuente.
    """
    seen: list[dict[str, str]] = []
    for c in citations:
        name = c["citation"].strip("[] ").removeprefix("Fuente:").strip()
        if name and name.lower() not in [s["name"].lower() for s in seen]:
            seen.append({"name": name, "url": c.get("url") or ""})
    items = [f"[{s['name']}]({s['url']})" if s["url"] else s["name"] for s in seen[:4]]
    return "Baymax consultó: " + " · ".join(items) if items else None


def without_images(text: str) -> str:
    """El navegador descargaría una imagen escrita en markdown: ni el mensaje propio puede sacar datos."""
    return re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)


def plain_citation(text: str) -> str:
    """Quita los corchetes de las citas en un texto suelto, por ejemplo una alerta."""
    return _CITATION.sub(lambda m: f" (fuente: {m.group(1)})", text)


_ACCENTS = {
    "hipertension": "hipertensión", "losartan": "losartán", "migrana": "migraña", "fibrilacion": "fibrilación",
    "cronica": "crónica", "ferropenica": "ferropénica", "aines": "antiinflamatorios (AINE)",
}


def plain_clinical(items: list[str] | None) -> str:
    """Datos de la ficha sin abreviaturas médicas: «50 mg VO c/24h» -> «50 mg por boca cada 24 horas»."""
    text = ", ".join(items or [])
    for pattern, plain in ((r"\bVO\b", "por boca"), (r"\bc/(\d+)\s*h\b", r"cada \1 horas"), (r"\bPRN\s+(?=fiebre|dolor|tos)", "si hay "), (r"\bPRN\b", "si hace falta"), (r"\bboca noche\b", "boca por la noche")):
        text = re.sub(pattern, plain, text)
    return re.sub(r"\w+", lambda m: _ACCENTS.get(m.group(0), m.group(0)), text)


def lab_rows(result: dict[str, Any]) -> list[dict[str, str]]:
    vision = result.get("vision") or {}
    if vision.get("study_type") != "lab_sheet":
        return []
    names = {
        "NORMAL": "Normal", "BAJO": "Bajo", "ALTO": "Alto", "SIN_RANGO": "Sin referencia",
        "CRITICO_BAJO": "Muy bajo (crítico)", "CRITICO_ALTO": "Muy alto (crítico)",
    }
    return [
        {
            "Examen": i["display_name"],
            "Resultado": names.get(i["flag"], i["flag"]),
            "Valor": f"{i['value']:g} {i['unit']}",
            "Valores normales": f"{i['ref_low']:g} a {i['ref_high']:g}" if i["ref_low"] is not None and i["ref_high"] is not None else "—",
        }
        for i in vision["structured_data"]["evaluation"]["items"]
    ]


def unread_values(result: dict[str, Any]) -> str:
    data = (result.get("vision") or {}).get("structured_data") or {}
    unread = (data.get("evaluation") or {}).get("unread") or []
    return f"No pude leer estos valores: {', '.join(unread)}. Revísalos en el papel o sube una foto más nítida." if unread else ""


def read_from_image(result: dict[str, Any]) -> str:
    """Qué leyó el sistema en un récipe o una etiqueta, para que la persona pueda compararlo con el papel."""
    vision = result.get("vision") or {}
    data = vision.get("structured_data") or {}
    if vision.get("study_type") == "recipe_ocr":
        meds = [" ".join(str(m.get(k) or "") for k in ("name", "dose", "frequency")).strip() for m in data.get("medications", [])]
        return f"Leí en el récipe: {plain_clinical(['; '.join(meds)])}." if meds else ""
    if vision.get("study_type") == "pill_or_label" and data.get("active_ingredient"):
        return f"Leí en la etiqueta: {data['active_ingredient']} {data.get('strength') or ''}".strip() + "."
    return ""


def detected_study(result: dict[str, Any]) -> str:
    """Qué entendió el sistema que es la foto, cuando lo decidió solo. Vacío si la persona lo eligió."""
    study = (result.get("vision") or {}).get("study_type", "")
    return _STUDIES_IN_TEXT.get(study, "") if result.get("study_detected") else ""


def detected_study_line(result: dict[str, Any]) -> str:
    return f"Leí la foto como {study}." if (study := detected_study(result)) else ""


def wrong_study_label(result: dict[str, Any]) -> str:
    return f"¿No es {study}? Elige qué es" if (study := detected_study(result)) else ""


def pharmacy_line(result: dict[str, Any]) -> str:
    lines: list[str] = []
    for check in result.get("pharmacy_checks") or []:
        for med in check.get("matches") or []:
            stock = f"{med['stock_qty']} unidades" if med["in_stock"] else "agotado"
            lines.append(f"{med['generic_name']} {med.get('strength') or ''}".strip() + f": {stock}")
    return f"**En la farmacia de la clínica:** {'; '.join(dict.fromkeys(lines))}." if lines else ""


def local_time(value: str) -> str:
    """Fecha del backend (en UTC, o ya local si no lleva zona) en el horario de este equipo."""
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (moment.astimezone() if moment.tzinfo else moment).strftime("%d/%m/%Y, %H:%M")


def appointment_text(appointment: dict[str, Any]) -> str:
    return (
        f"Cita confirmada: **{local_time(appointment['scheduled_slot'])}**, {appointment['specialty']} "
        f"con {appointment['doctor_name']}. Código: **{appointment['confirmation_code']}**"
    )


_BLOCK_REASONS = {
    "ERROR_ISOLATION_VIOLATION": "Intento de ver datos de otro paciente",
    "ERROR_EXPIRED_SESSION_TOKEN": "La sesión había caducado",
    "ERROR_INVALID_SESSION_TOKEN": "La sesión no era válida",
}
_LEVELS = {"INFO": "Normal", "WARNING": "Aviso", "CRITICAL": "Bloqueado"}


def _turn_detail(p: dict[str, Any]) -> str:
    parts = [f"Prioridad {str(p['triage_priority']).lower().replace('critica', 'crítica')}" if p.get("triage_priority") else "Sin signos de alarma"]
    if p.get("study_type"):
        detected = " (el sistema reconoció qué era)" if p.get("study_detected") else ""
        parts.append(f"con imagen: {STUDIES.get(p['study_type'], p['study_type']).lower()}{detected}")
    if alerts := p.get("drug_alerts_count"):
        parts.append(f"{alerts} {'alerta' if alerts == 1 else 'alertas'} de medicamentos")
    if p.get("guardrail_intervened") and not p.get("emergency_triggered"):
        parts.append("se corrigió una frase de la respuesta")
    if not p.get("llm_online", True):
        parts.append("el modelo de lenguaje no respondió")
    return ", ".join(parts)


# evento del backend -> (qué pasó, cómo se explica el detalle)
_EVENTS: dict[str, tuple[str, Any]] = {
    "AUTH_SESSION_CREATED": ("Inicio de sesión", lambda p: f"Entró como {ROLES.get(p.get('role', ''), 'usuario').lower()}"),
    "CLINICAL_TURN_COMPLETED": ("Consulta respondida", _turn_detail),
    "APPOINTMENT_CREATED": ("Cita agendada", lambda p: f"{p.get('specialty')}, prioridad {str(p.get('triage_priority')).lower().replace('critica', 'crítica')}"),
    "SOAP_DRAFT_SAVED": ("Nota guardada", lambda _p: "Borrador sin validar por un médico"),
    "PROMPT_INJECTION_BLOCKED": ("Mensaje bloqueado", lambda _p: "Pedía saltarse las reglas de seguridad"),
    "INDIRECT_PROMPT_INJECTION_BLOCKED": ("Imagen bloqueada", lambda _p: "Tenía instrucciones ocultas en el texto"),
    "SECURITY_ISOLATION_OR_AUTH_BLOCK": ("Acceso denegado", lambda p: _BLOCK_REASONS.get(p.get("error_code", ""), "Sin permiso")),
    "VISION_UNAVAILABLE": ("Imagen sin leer", lambda _p: "No se pudo leer la foto o el lector está apagado"),
    "VISION_TYPE_UNKNOWN": (
        "Foto sin reconocer",
        lambda p: "El lector de imágenes está en modo de prueba" if p.get("simulated") else "No se supo qué documento era: se pidió elegirlo",
    ),
}


def audit_row(entry: dict[str, Any]) -> dict[str, str]:
    """Una línea del registro en lenguaje normal. No repite el mensaje: es información de salud."""
    title, detail = _EVENTS.get(entry["event_type"], (entry["event_type"].replace("_", " ").capitalize(), lambda _p: ""))
    if entry["event_type"] == "CLINICAL_TURN_COMPLETED" and entry["payload"].get("emergency_triggered"):
        title = "Urgencia detectada"
    pseudonym = entry.get("patient_pseudonym", "ANON")
    return {
        "Fecha y hora": local_time(entry["timestamp"]),
        "Qué pasó": title,
        "Detalle": detail(entry.get("payload") or {}),
        "Estado": _LEVELS.get(entry.get("severity", "INFO"), "Normal"),
        "Paciente": "—" if pseudonym == "ANON" else pseudonym,
    }


def chain_text(check: dict[str, Any]) -> str:
    if check.get("valid"):
        return f"Registro verificado: no se ha alterado ninguna de sus {check.get('entries_checked', 0)} líneas."
    return f"Atención: alguien modificó el registro. El primer problema está en la línea {check.get('corrupted_line')}."


def system_rows(health: dict[str, Any]) -> list[dict[str, str]]:
    """Cada parte del sistema, si funciona y qué significa para quien lo usa."""
    up = health.get("services") or {}
    live_vision = health.get("vision_mode") == "live"
    hybrid = health.get("rag_mode") == "hibrido"
    if not live_vision:
        vision = ("Simulado", "Devuelve datos de ejemplo: no lee tu foto. Se activa con VISION_MODE=live en .env")
    elif up.get("vlm_qwen_8081"):
        vision = ("Funciona", "Lee exámenes, récipes y etiquetas")
    else:
        vision = ("Apagado", "No se pueden leer fotos. Ejecuta ./infra/scripts/03_start_llm_stack.sh vlm")
    rows = [
        ("Modelo que redacta las respuestas", "Funciona" if up.get("llm_baymax_8080") else "Apagado",
         "Escribe las respuestas" if up.get("llm_baymax_8080") else "Solo se muestran los avisos automáticos. Ejecuta ./infra/scripts/03_start_llm_stack.sh llm"),
        ("Entrenamiento propio (LoRA)", "Activo" if health.get("lora") else "Sin entrenar",
         f"Archivo en uso: {health['lora']}" if health.get("lora") else "Se usa el modelo original. Cámbialo con ./infra/scripts/05_swap_lora.sh"),
        ("Búsqueda en guías médicas", "Funciona" if hybrid and up.get("qdrant_6333") else "Limitada",
         "Encuentra guías por significado y por palabras" if hybrid and up.get("qdrant_6333")
         else "Busca solo por palabras exactas. Revisa Qdrant y los modelos del RAG"),
        ("Lector de imágenes", *vision),
        ("Detector de órdenes ocultas", "Reglas y modelo" if "DeBERTa" in str(health.get("injection_guard")) else "Reglas",
         "Rechaza mensajes y fotos que intentan cambiar las reglas de Baymax"),
        ("Historias, citas y farmacia", "Funciona" if up.get("clinica_sqlite_ready") else "Apagado",
         "Base de datos de la clínica" if up.get("clinica_sqlite_ready") else "Falta la base de datos. Ejecuta ./infra/scripts/04_start_app.sh"),
        ("Conexión a internet", "Activada" if health.get("websearch_enabled") else "Desactivada",
         "Solo busca términos médicos generales, nunca datos del paciente" if health.get("websearch_enabled") else "Ningún dato sale de este equipo"),
    ]
    return [{"Parte": a, "Estado": b, "Qué significa": c} for a, b, c in rows]


def markdown_table(rows: list[dict[str, str]]) -> str:
    lines = [list(rows[0]), ["---"] * len(rows[0]), *(list(r.values()) for r in rows)]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def system_problems(health: dict[str, Any]) -> list[str]:
    return [r["Parte"] for r in system_rows(health) if r["Estado"] in ("Apagado", "Limitada", "Simulado", "Sin entrenar")]
