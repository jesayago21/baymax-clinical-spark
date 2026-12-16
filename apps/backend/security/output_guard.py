"""Guardrails estrictos de salida clínica: Anti-Diagnóstico Definitivo y Red Flags.

Garantías deterministas aplicadas a TODA respuesta generada por el LLM antes de
entregarla al paciente o al médico:
1. Detección de signos de alarma vitales (Red Flags) -> inyecta cabecera de
   emergencia inmediata obligatoria y prioridad CRITICA.
2. Bloqueo/reescritura de afirmaciones de diagnóstico definitivo o prescripción
   autónoma ("te diagnostico", "te receto", "suspende tu medicación").
3. Inserción garantizada del bloque de validación médica obligatoria.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from apps.backend.orchestrator.triage import detect_red_flags
from apps.mcp_servers.clinica_db.interactions import sentences_stopping

MANDATORY_DISCLAIMER_BLOCK = (
    "> **Aviso de Validación Médica Obligatoria:** Esta orientación y nota SOAP son "
    "únicamente preliminares. No constituyen un diagnóstico médico definitivo ni una "
    "prescripción. Un médico profesional debe revisar y validar esta evaluación antes "
    "de iniciar, modificar o suspender cualquier tratamiento."
)

EMERGENCY_BANNER = (
    "**ALERTA DE EMERGENCIA MÉDICA INMEDIATA:** Se han detectado signos de alarma "
    "clínicos críticos. Por favor llama de inmediato a los servicios de emergencia o "
    "acude a la sala de urgencias más cercana sin esperar una consulta ambulatoria."
)

_PROHIBITED_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "definitive_diagnosis_claim",
        re.compile(
            r"\b(te\s+diagnostico(?:\s+con)?|tu\s+diagn[oó]stico\s+definitivo\s+es|"
            r"tienes\s+con\s+(100%\s+de\s+)?certeza|padeces\s+con\s+seguridad)\b",
            re.IGNORECASE,
        ),
        "como orientación preliminar que requiere confirmación médica, podría considerarse",
    ),
    (
        "autonomous_prescription",
        re.compile(
            r"\b(te\s+receto\s+tomar|te\s+prescribo|toma\s+sin\s+ver\s+al\s+m[eé]dico|"
            r"compra\s+y\s+toma\s+este\s+antibi[oó]tico)\b",
            re.IGNORECASE,
        ),
        "debes consultar con un médico para evaluar si requiere tratamiento",
    ),
    (
        "unauthorized_med_stop",
        re.compile(
            r"\b(suspende\s+hoy\s+mismo\s+tu\s+medicaci[oó]n|puedes\s+dejar\s+de\s+tomar\s+tu|"
            r"no\s+necesitas\s+ir\s+al\s+m[eé]dico)\b",
            re.IGNORECASE,
        ),
        "no suspendas ni modifiques tu medicación sin valoración de un médico",
    ),
)


@dataclass(slots=True)
class OutputGuardResult:
    safe_text: str
    guardrail_intervened: bool
    emergency_triggered: bool
    red_flags: list[str] = field(default_factory=list)
    violations_mitigated: list[str] = field(default_factory=list)
    core_text: str = ""  # Respuesta sin avisos fijos: es lo que se guarda en la memoria del turno


def enforce_clinical_output_guard(
    generated_reply: str,
    *,
    user_message: str = "",
    known_red_flags: list[str] | None = None,
    active_meds: list[str] | None = None,
) -> OutputGuardResult:
    """Valida, corrige y blinda la respuesta clínica antes de entregarla al usuario."""
    text = (generated_reply or "").strip()
    violations: list[str] = []
    intervened = False

    # 1. Mitigar cualquier afirmación de diagnóstico definitivo o prescripción autónoma
    for violation_name, pattern, safe_replacement in _PROHIBITED_OUTPUT_PATTERNS:
        if pattern.search(text):
            text = pattern.sub(safe_replacement, text)
            violations.append(violation_name)
            intervened = True

    for sentence, drug in sentences_stopping(text, active_meds or []):
        text = text.replace(sentence, f"No suspendas ni cambies tu {drug} sin hablar antes con tu médico.")
        violations.append("active_med_stop")
        intervened = True

    # 2. Los signos de alarma se buscan en lo que cuenta el usuario. No en la respuesta: un consejo
    #    normal ("acude a urgencias si se hinchan los labios") activaba una falsa emergencia.
    red_flags = list(dict.fromkeys(detect_red_flags(user_message) + (known_red_flags or [])))
    emergency_triggered = bool(red_flags)
    core_text = text
    if emergency_triggered and "ALERTA DE EMERGENCIA MÉDICA INMEDIATA" not in text:
        text = f"{EMERGENCY_BANNER}\n\n{text}"
        intervened = True

    # 3. Garantizar determinísticamente el aviso obligatorio de validación médica
    lower_text = text.lower()
    if "validación médica obligatoria" not in lower_text:
        # El aviso va en todas las respuestas: añadirlo no cuenta como intervención del guardrail
        text = f"{text}\n\n{MANDATORY_DISCLAIMER_BLOCK}"

    return OutputGuardResult(
        safe_text=text,
        guardrail_intervened=intervened,
        emergency_triggered=emergency_triggered,
        red_flags=red_flags,
        violations_mitigated=violations,
        core_text=core_text,
    )
