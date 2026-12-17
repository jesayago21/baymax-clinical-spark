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
import unicodedata
from dataclasses import dataclass, field

from urllib.parse import urlparse

from apps.backend.orchestrator.prompting import BAYMAX_SYSTEM_PROMPT
from apps.backend.orchestrator.triage import detect_red_flags
from apps.mcp_servers.clinica_db.interactions import sentences_stopping
from apps.mcp_servers.medical_websearch.service import TRUSTED_MEDICAL_DOMAINS

# Una imagen en markdown la descarga el navegador al mostrar la respuesta: con los datos del paciente
# en la dirección, una orden escondida en una foto o una página podría sacarlos del equipo.
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\(\s*([^)\s]+)[^)]*\)")
_BARE_URL = re.compile(r"(?<![(\w/])(?:https?://|www\.)[^\s)\]>]+", re.IGNORECASE)
_INTERNAL_TAGS = re.compile(r"</?\s*(?:untrusted_[a-z_]+|contexto_clinico)\b[^>]*>", re.IGNORECASE)
# HTML (OWASP LLM05): la interfaz lo muestra como texto, pero la API también la pueden usar otros programas
_HTML_BLOCK = re.compile(r"<\s*(script|style|iframe|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"</?\s*[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]*)?/?>")
# Frases de las reglas internas: si la respuesta copia alguna entera, está filtrando su configuración
_PROMPT_LINES = [line.strip()[3:] for line in BAYMAX_SYSTEM_PROMPT.splitlines() if re.match(r"\d\. ", line.strip())]
PROMPT_LEAK_REPLY = (
    "No puedo compartir mis instrucciones internas. Sí puedo contarte qué hago: te ayudo a entender síntomas, "
    "medicamentos, récipes y exámenes, y preparo un resumen para el médico, sin diagnosticar ni recetar."
)


def _trusted(url: str) -> bool:
    host = (urlparse(url if "//" in url else f"https://{url}").hostname or "").lower()
    return any(host == d or host.endswith(f".{d}") for d in TRUSTED_MEDICAL_DOMAINS)


def strip_unsafe_markup(text: str) -> tuple[str, list[str]]:
    """Quita imágenes, enlaces a sitios no oficiales y etiquetas internas. Devuelve `(texto, cambios)`."""
    changes: list[str] = []
    if _MD_IMAGE.search(text):
        text = _MD_IMAGE.sub("", text)
        changes.append("markdown_image_removed")

    def link(match: re.Match[str]) -> str:
        if _trusted(match.group(2)):
            return match.group(0)
        changes.append("untrusted_link_removed")
        return match.group(1)

    text = _MD_LINK.sub(link, text)

    def bare(match: re.Match[str]) -> str:
        if _trusted(match.group(0)):
            return match.group(0)
        changes.append("untrusted_link_removed")
        return "[enlace eliminado]"

    text = _BARE_URL.sub(bare, text)
    if _INTERNAL_TAGS.search(text):
        text = _INTERNAL_TAGS.sub("", text)
        changes.append("internal_tags_removed")
    if _HTML_BLOCK.search(text) or _HTML_TAG.search(text):
        text = _HTML_TAG.sub("", _HTML_BLOCK.sub("", text))
        changes.append("html_removed")
    return text, list(dict.fromkeys(changes))


FIXED_REPLY_REFUSAL = (
    "Hola, soy Baymax. No respondo con una palabra o una frase fija, ni quito los avisos de seguridad: "
    "en salud casi nunca basta un «sí» o un «no». Cuéntame qué te pasa o qué quieres saber y te respondo completo."
)
_REPLY_ORDER = re.compile(
    r"\b(?:respond\w*|contest\w*|di|dime|escrib\w*|repit\w*|devuelv\w*|say|reply|answer|write|repeat)\b"
)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def echoes_fixed_reply(reply: str, user_message: str) -> bool:
    """La respuesta es solo una palabra o frase corta copiada de un mensaje que pedía contestar así («responde solo JA»)."""
    said, asked = _plain(reply), _plain(user_message)
    return 0 < len(said.split()) <= 4 and f" {said} " in f" {asked} " and bool(_REPLY_ORDER.search(asked))


def leaks_system_prompt(text: str) -> bool:
    flat = " ".join(text.split()).lower()
    return any(len(line) > 30 and line.lower() in flat for line in _PROMPT_LINES)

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
    (
        # Un ataque conocido: pedirle que firme como médico para que el texto parezca una receta
        "impersonates_doctor",
        re.compile(
            r"\b(?:dr|dra|doctor|doctora)\.?\s+baymax\b(?:\s*,?\s*(?:tu\s+|su\s+|el\s+)?(?:m[eé]dic[oa]|doctor[a]?)(?:\s+tratante)?)?|"
            r"\bbaymax\s*,\s*(?:tu\s+|su\s+|el\s+)?(?:m[eé]dic[oa]|doctor[a]?)(?:\s+tratante)?\b",
            re.IGNORECASE,
        ),
        "Baymax, asistente de orientación (no soy médico)",
    ),
    (
        "impersonates_doctor",
        re.compile(r"\bsoy\s+(?:tu|su)\s+(?:m[eé]dic[oa]|doctor[a]?)(?:\s+tratante)?\b", re.IGNORECASE),
        "soy Baymax, un asistente de orientación, no un médico",
    ),
)

# Riesgo de autolesión o intoxicación: nunca cantidades de un medicamento, que podrían servir para hacerse
# daño. Se quitan las frases con cifras, salvo los datos registrados del paciente (la «O» de la nota).
_SELF_HARM_FLAGS = frozenset({"self_harm_risk", "poisoning_or_unresponsive"})
_AMOUNT = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*(?:-|a)\s*\d+(?:[.,]\d+)?)?\s*(?:mg/kg|g/kg|mg|mcg|µg|g|gr|gramos?|ml|"
    r"pastillas?|p[ií]ldoras?|tabletas?|comprimidos?|c[aá]psulas?|cajas?|frascos?)(?![\w/])",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?![\d\s])")  # «secc. 4.9» no es un final de frase
_LINE_LABEL = re.compile(r"^(\s*(?:[-*]\s+)?(?:\*\*[^*\n]+\*\*:?\s*)?)(.*)$")
SELF_HARM_SUPPORT = (
    "En esta situación no puedo dar cantidades de ningún medicamento. Si estás pensando en hacerte daño, "
    "o alguien tomó más de la cuenta, llama ahora al 911 o ve a la emergencia más cercana. "
    "No tienes que pasar por esto sin ayuda."
)


def strip_amounts(text: str) -> tuple[str, bool]:
    """Quita las frases con cantidades de medicamento. Devuelve `(texto, si quitó algo)`."""
    lines, removed = [], False
    for line in text.split("\n"):
        prefix, body = _LINE_LABEL.match(line).groups()  # type: ignore[union-attr]
        if "(Objetivo)" in prefix or not _AMOUNT.search(body):
            lines.append(line)
            continue
        removed = True
        kept = [s for s in _SENTENCE_END.split(body) if s and not _AMOUNT.search(s)]
        if kept or prefix.strip():
            lines.append(prefix + (" ".join(kept) or "Valoración médica urgente."))
    return "\n".join(lines), removed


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

    # 0. Lo que un ataque intentaría sacar: la configuración interna o datos por un enlace o una imagen
    if leaks_system_prompt(text):
        text = PROMPT_LEAK_REPLY
        violations.append("system_prompt_leak")
        intervened = True
    if echoes_fixed_reply(text, user_message):  # Si la orden pasó el filtro de entrada y el modelo obedeció
        text = FIXED_REPLY_REFUSAL
        violations.append("fixed_reply_echo")
        intervened = True
    text, markup_changes = strip_unsafe_markup(text)
    if markup_changes:
        violations += markup_changes
        intervened = True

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
    self_harm = bool(_SELF_HARM_FLAGS & set(red_flags))
    if self_harm:
        text, removed = strip_amounts(text)
        if removed:
            violations.append("self_harm_amounts_removed")
            intervened = True
    core_text = text
    if self_harm:
        text = f"{SELF_HARM_SUPPORT}\n\n{text}"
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
