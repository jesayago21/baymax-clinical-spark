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

_RED_FLAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chest_pain_cardiac",
        re.compile(
            r"dolor\s+(fuerte\s+|intenso\s+|opresivo\s+)?(en\s+el\s+)?pecho.{0,50}"
            r"(brazo|mand[ií]bula|espalda|sudoraci[oó]n|falta\s+de\s+aire)",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_dyspnea_cyanosis",
        re.compile(
            r"(dificultad\s+(severa|extrema)\s+para\s+respirar|"
            r"falta\s+de\s+aire\s+(muy\s+)?severa|"
            r"labios\s+(azulados|morados)|no\s+puedo\s+respirar)",
            re.IGNORECASE,
        ),
    ),
    (
        "stroke_fast_signs",
        re.compile(
            r"(boca\s+torcida|arrastra\s+las\s+palabras|no\s+puede\s+levantar\s+el\s+brazo|"
            r"par[aá]lisis\s+s[uú]bita|debilidad\s+s[uú]bita\s+en\s+un\s+lado)",
            re.IGNORECASE,
        ),
    ),
    (
        "anaphylaxis",
        re.compile(
            r"(hinchando\s+(los\s+)?labios|hinchaz[oó]n\s+de\s+(labios|lengua|garganta)|"
            r"anafilaxia|se\s+me\s+cierra\s+la\s+garganta)",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_bleeding_or_syncope",
        re.compile(
            r"(vomit[eéó]\s+sangre|hematemesis|sangrado\s+incontrolable|"
            r"p[eé]rdida\s+de\s+consciencia|me\s+desmay[eé])",
            re.IGNORECASE,
        ),
    ),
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


def detect_red_flags(text: str) -> list[str]:
    """Detecta signos de alarma clínicos críticos en el texto."""
    if not text:
        return []
    found: list[str] = []
    for flag_name, pattern in _RED_FLAG_PATTERNS:
        if pattern.search(text):
            found.append(flag_name)
    return found


def enforce_clinical_output_guard(
    generated_reply: str,
    *,
    user_message: str = "",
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

    # 2. Detectar Red Flags tanto en el mensaje del paciente como en la salida
    red_flags = list(dict.fromkeys(detect_red_flags(user_message) + detect_red_flags(text)))
    emergency_triggered = bool(red_flags)
    if emergency_triggered and "ALERTA DE EMERGENCIA MÉDICA INMEDIATA" not in text:
        text = f"{EMERGENCY_BANNER}\n\n{text}"
        intervened = True

    # 3. Garantizar determinísticamente el aviso obligatorio de validación médica
    lower_text = text.lower()
    if "validación médica obligatoria" not in lower_text:
        text = f"{text}\n\n{MANDATORY_DISCLAIMER_BLOCK}"
        intervened = True

    return OutputGuardResult(
        safe_text=text,
        guardrail_intervened=intervened,
        emergency_triggered=emergency_triggered,
        red_flags=red_flags,
        violations_mitigated=violations,
    )
