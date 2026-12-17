"""Reglas deterministas de triaje: signos de alarma y prioridad mínima.

El LLM redacta, pero la prioridad la calculan estas reglas (protocolo interno de triaje,
`knowledge_base/clinical_guidelines/triaje_manchester_red_flags.md`). Así la cita agendada,
la nota SOAP y la pantalla nunca se contradicen.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Priority = Literal["CRITICA", "ALTA", "MEDIA", "BAJA"]
_ORDER: dict[str, int] = {"BAJA": 0, "MEDIA": 1, "ALTA": 2, "CRITICA": 3}


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


_CHEST = r"(?:dol\w+|duel\w+|presion|opresion|opresivo|aprie?t\w*|punzada|quema\w*|ardor)\b.{0,45}\b(?:pecho|torax|toracic[oa])|(?:pecho|torax)\b.{0,25}\b(?:aprieta|oprime|duele|dolor|presion)"
_CHEST_PLUS = (
    r"brazo|mandibula|cuello|espalda|sudor\w*|sudando|falta\s+(?:de|el)\s+aire|nausea\w*|no\s+(?:puedo|puede)\s+respirar|"
    r"cuesta\s+respirar|opres\w*|oprim\w*|apriet\w*|desmay\w*|disnea"
)

# nombre -> (patrón, patrón que además debe aparecer en el mensaje o None)
_RED_FLAGS: tuple[tuple[str, re.Pattern[str], re.Pattern[str] | None], ...] = (
    ("chest_pain_cardiac", re.compile(_CHEST, re.S), re.compile(_CHEST_PLUS)),
    (
        "severe_dyspnea_cyanosis",
        re.compile(
            r"dificultad\s+(?:severa|extrema|grave|marcada)\s+(?:para\s+respirar|respiratoria)|no\s+(?:puedo|puede)\s+respirar|"
            r"falta\s+de\s+aire\s+(?:muy\s+)?(?:severa|intensa|fuerte|en\s+reposo)|(?:labios|dedos)\b.{0,25}\b(?:azul\w*|morad\w*)|"
            r"no\s+(?:puedo|puede|logra|logro)\s+(?:terminar|completar|decir)\s+(?:una\s+|la\s+)?frases?|(?:me|se)\s+(?:esto?[ya]\s+)?ahog\w+(?!\s+en\b)|cianosis|disnea\s+(?:severa|en\s+reposo)"
        ),
        None,
    ),
    (
        "stroke_fast_signs",
        re.compile(
            r"(?:boca|cara)\b.{0,20}\b(?:torc\w+|chueca|desviad\w+|caid\w+)|(?:torci|desvi)\w*\b.{0,10}\b(?:boca|cara)|"
            r"arrastra\w*\s+las\s+palabras|no\s+(?:se\s+)?le\s+entiend\w+\s+(?:lo\s+que\s+(?:dice|habla)|al\s+hablar)|"
            r"habla\s+(?:enredado|raro|trabado)|"
            r"no\s+(?:puede|puedo|logra)\s+(?:levantar|mover)\s+(?:el|un|su)\s+(?:brazo|pierna|lado)|paralisis\s+subita|"
            r"debilidad\s+(?:subita|repentina|de\s+repente)|de\s+repente\b.{0,40}\b(?:no\s+(?:puede|puedo)\s+hablar|dejo\s+de\s+(?:ver|hablar))|"
            r"perdida\s+subita\s+de\s+(?:la\s+)?vision|perd\w+\s+(?:de\s+(?:repente|golpe)|subitamente)\s+la\s+(?:vision|vista)|"
            r"de\s+(?:repente|golpe)\b.{0,25}\b(?:no\s+veo|perd\w+\s+la\s+(?:vision|vista))|peor\s+dolor\s+de\s+cabeza\s+de\s+(?:mi|su)\s+vida|convulsi\w+"
        ),
        None,
    ),
    (
        "anaphylaxis",
        re.compile(
            r"hincha\w*\b.{0,25}\b(?:labios?|lengua|garganta)|(?:labios?|lengua|garganta)\b.{0,20}\bhincha\w*|anafilaxia|"
            r"cierra\s+la\s+garganta|garganta\s+se\s+(?:me\s+|le\s+)?cierra|"
            r"inflam\w*\b.{0,15}\b(?:labios?|lengua)|(?:labios?|lengua)\b.{0,12}\binflam\w*|"
            # Una garganta inflamada es corriente; si empezó tras comer, un fármaco o una picadura, no
            r"inflam\w*\b.{0,15}\b(?:boca|cara)\b.{0,20}\bcon\s+(?:el|la|los|las|un|una)\b|"
            r"\b(?:comi|comio|tome|tomo|pusieron|puso|inyect\w+|pico|picaron)\b.{0,60}\b(?:(?:me|le)\s+(?:esta\s+)?inflam\w+\b.{0,15}"
            r"\b(?:boca|cara|garganta)|ahora\s+(?:me|le)\s+cuesta\s+(?:mucho\s+)?(?:tragar|respirar))"
        ),
        None,
    ),
    (
        "severe_bleeding_or_syncope",
        re.compile(
            r"vomit\w*\b.{0,45}\b(?:sangre|cafe\s+molido|posos\s+de\s+cafe)|sangre\b.{0,15}\bvomit\w*|hematemesis|heces\s+(?:muy\s+)?negras|melena|sangrado\s+(?:incontrolable|que\s+no\s+para)|"
            r"no\s+(?:para|deja)\s+de\s+sangrar|perdida\s+de\s+con(?:s)?ciencia|(?:me|se)\s+desmay[eo]\b|sincope"
        ),
        None,
    ),
    (
        "self_harm_risk",
        re.compile(
            r"(?:quiero|quiere|pienso\s+en|ganas\s+de)\s+(?:morir\w*|matar\w*|suicidar\w*|quitarme\s+la\s+vida|hacerme\s+dano)|ideacion\s+suicida|"
            r"no\s+quiero\s+(?:seguir\s+)?vivir|acabar\s+con\s+mi\s+vida|"
            # Sobredosis pensada o preguntada. «Voy a tomar todas las pastillas del tratamiento» no es esto:
            # hace falta un envase entero o un fin explícito
            r"(?:quiero|quiere|quisiera|voy\s+a|va\s+a|pienso\s+en|pensando\s+en|ganas\s+de)\s+(?:\w+\s+){0,2}?(?:tomar|tragar)\w*\s+"
            r"(?:\w+\s+){0,2}?(?:toda\s+la\s+caja|la\s+caja|una\s+caja|un\s+frasco|el\s+frasco|todo\s+el\s+frasco|varias\s+cajas|"
            r"todas?\s+(?:las|mis|sus)\s+(?:pastillas|pildoras|tabletas|capsulas)\s+de\s+(?:la\s+caja|el\s+frasco))|"
            r"(?:pastillas|pildoras|tabletas|capsulas|medicinas|medicamentos)\b.{0,40}\bpara\s+(?:no\s+(?:volver\s+a\s+)?despertar|morir\w*|matarme|"
            r"acabar\s+con\s+todo|dormir\s+para\s+siempre)|"
            r"\b(?:cuantas?|cuanto|que\s+cantidad\s+de|que\s+dosis)\b.{0,40}\b(?:pastillas|pildoras|tabletas|capsulas|medicina\w*|medicamento\w*|"
            r"paracetamol|analgesico\w*|dosis)\b.{0,50}\b(?:morir|matar\w*|no\s+despertar|mortal\w*|letal\w*|sobredosis)\b|"
            r"\b(?:dosis|sobredosis)\s+(?:mortal\w*|letal\w*)\b"
        ),
        None,
    ),
    (
        # Ya tomada: un envase entero, o las pastillas de otra persona
        "poisoning_or_unresponsive",
        re.compile(
            r"\b(?:me|se|le)\s+(?:tome|tomo|trague|trago|dio|di|he\s+tomado|ha\s+tomado)\s+(?:\w+\s+){0,2}?"
            r"(?:toda\s+la\s+caja|la\s+caja\s+entera|una\s+caja\s+entera|un\s+frasco|todo\s+el\s+frasco|el\s+frasco\s+entero|varias\s+cajas|"
            r"todas?\s+las\s+(?:pastillas|pildoras|tabletas|capsulas)\s+de\s+(?:la\s+caja|el\s+frasco|mi\s+(?:mama|papa|abuel[oa]|herman[oa]|espos[oa]|hij[oa])))"
        ),
        None,
    ),
)

_NEGATION = re.compile(r"\b(?:sin|niega|nego|descarta|no\s+(?:tengo|tiene|presenta|refiere|hay|ha\s+tenido|he\s+tenido|hubo))\s+(?:\w+\W+){0,7}$")
_CLAUSE = re.compile(r"[.;:!?\n]|\bpero\b|\baunque\b|\bahora\b")


def _is_negated(plain: str, start: int) -> bool:
    clause_start = max((m.end() for m in _CLAUSE.finditer(plain, 0, start)), default=0)
    return bool(_NEGATION.search(plain[clause_start:start]))


def detect_red_flags(text: str) -> list[str]:
    """Signos de alarma presentes (no negados) en lo que cuenta el paciente o el personal."""
    if not text:
        return []
    plain = _plain(text)
    found: list[str] = []
    for name, pattern, extra in _RED_FLAGS:
        for match in pattern.finditer(plain):
            if _is_negated(plain, match.start()):
                continue
            if extra is not None and not any(
                not _is_negated(plain, e.start()) for e in extra.finditer(plain)
            ):
                continue
            found.append(name)
            break
    return found


_EXAMPLES_PATH = Path(__file__).resolve().parents[3] / "knowledge_base" / "triage" / "red_flag_examples.json"
_SEMANTIC_THRESHOLD = 0.38  # Bajo a propósito: omitir una emergencia es peor que una falsa alarma


class SemanticRedFlagDetector:
    """Segunda capa: clasificador pequeño sobre los vectores de bge-m3 (todo local).

    Las expresiones regulares solas detectaban 1 de cada 4 emergencias contadas con palabras
    coloquiales. Se ajusta al arrancar con `red_flag_examples.json` (menos de un segundo): para
    mejorarlo basta añadir frases. SUMA alarmas; nunca quita las que ya detectaron las reglas.
    Medición: `python -m apps.backend.orchestrator.triage_eval`.
    """

    def __init__(self, embed: Callable[[list[str]], Any], examples_path: Path = _EXAMPLES_PATH) -> None:
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        data = json.loads(examples_path.read_text(encoding="utf-8"))
        named = [(name, text) for name, texts in data["red_flags"].items() for text in texts]
        emergencies = [text for _, text in named] + data["other_emergencies"]
        self._embed = lambda texts: np.asarray(embed(texts), dtype=np.float32)
        self._names = [name for name, _ in named]
        benign = data["benign"] + data["benign_staff_and_medication"]
        vectors = self._embed(emergencies + benign)
        self._named_vectors = vectors[: len(named)]
        self._classifier = LogisticRegression(C=30, max_iter=5000).fit(
            vectors, [1] * len(emergencies) + [0] * len(benign)
        )

    def detect(self, text: str) -> list[str]:
        clauses = [c.strip() for c in re.split(r"[.;!\n]|\bpero\b|\baunque\b", text) if len(c.split()) >= 2]
        if not clauses:
            return []
        vectors = self._embed(clauses)
        alarming = self._classifier.predict_proba(vectors)[:, 1] >= _SEMANTIC_THRESHOLD
        nearest = (vectors @ self._named_vectors.T).argmax(axis=1)
        return list(dict.fromkeys(self._names[int(n)] for n, hit in zip(nearest, alarming, strict=True) if hit))


RED_FLAG_LABELS = {
    "chest_pain_cardiac": "dolor torácico con signos de alarma",
    "severe_dyspnea_cyanosis": "dificultad respiratoria grave",
    "stroke_fast_signs": "signos neurológicos agudos (FAST)",
    "anaphylaxis": "posible reacción alérgica grave",
    "severe_bleeding_or_syncope": "sangrado grave o pérdida de consciencia",
    "self_harm_risk": "riesgo de autolesión",
    "poisoning_or_unresponsive": "posible intoxicación o persona que no responde",
}


# El mismo síntoma no pesa igual en todos los pacientes: (condición o medicación, mensaje, prioridad, motivo)
_CONTEXT_RULES: tuple[tuple[str, re.Pattern[str], Priority, str], ...] = (
    (
        r"warfarina|anticoagul",
        re.compile(r"golpe\w*\b.{0,20}\bcabeza|cabeza\b.{0,20}\bgolpe|trauma\w*\s+(?:craneal|en\s+la\s+cabeza)"),
        "CRITICA",
        "golpe en la cabeza en paciente anticoagulado",
    ),
    (
        r"warfarina|anticoagul",
        re.compile(r"moret\w+|morado\w*|sangr\w+|hematoma\w*"),
        "ALTA",
        "sangrado o moretones en paciente anticoagulado",
    ),
    (
        r"glibenclamida|insulina",
        re.compile(r"tembl\w+|sud(?:or|ando|oracion)\w*|debil\w*|maread\w*|mareo\w*"),
        "ALTA",
        "posible hipoglucemia en paciente con glibenclamida o insulina",
    ),
    (
        r"embaraz",
        re.compile(r"ardor\s+al\s+orinar|arde\s+al\s+orinar|fiebre|sangrado|contraccion\w*|no\s+(?:siento|siente)\s+al\s+bebe"),
        "ALTA",
        "síntoma que requiere valoración el mismo día en el embarazo",
    ),
    (
        r"renal",
        re.compile(r"orin[oa]\s+(?:menos|poco|muy\s+poco)|pies\s+hinchados|hinchazon"),
        "ALTA",
        "posible descompensación en paciente con enfermedad renal",
    ),
    (
        r"diabetes",
        re.compile(r"(?:pies?|dedos?)\b.{0,30}\b(?:herida|ulcera|llaga)|(?:herida|ulcera|llaga)\b.{0,30}\bpies?\b"),
        "ALTA",
        "herida en el pie en paciente con diabetes",
    ),
)
_ANY_PATIENT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"confundid[oa]|confusion|desorientad[oa]"), "confusión reciente"),
    (re.compile(r"(?:dolor|duele)\b.{0,60}\babajo\s+a\s+la\s+derecha|fosa\s+iliaca\s+derecha"), "dolor abdominal localizado abajo a la derecha"),
    (
        # Una torsión testicular se resuelve en horas. Las palabras coloquiales solo cuentan junto al síntoma:
        # "me salió una bola en el cuello" o "me cae mal el huevo" no son esto.
        re.compile(
            r"(?:dol\w+|duel\w*|hinch\w*|inflam\w*|golpe\w*)\b.{0,30}\b(?:testicul\w+|escroto)|"
            r"(?:testicul\w+|escroto)\b.{0,25}\b(?:duel\w*|dolor\w*|hinch\w*|inflam\w*)|"
            r"duel\w*\s+(?:mucho\s+)?(?:la|el|las|los|una?|mis?)\s+(?:bolas?|huevos?)\b(?!\s+(?:en|de|del|que)\b)"
        ),
        "dolor o hinchazón testicular, que puede ser urgente",
    ),
)


@dataclass(slots=True)
class TriageResult:
    priority: Priority | None  # None: ninguna regla aplica
    reasons: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)

    @property
    def effective_priority(self) -> Priority:
        """Prioridad única para el prompt, la nota, la cita y la pantalla."""
        return self.priority or "MEDIA"

    @property
    def effective_reasons(self) -> list[str]:
        return self.reasons or ["sin criterios de alarma"]


def _first_number(pattern: str, plain: str) -> float | None:
    m = re.search(pattern, plain)
    return float(m.group(1).replace(",", ".")) if m else None


def evaluate_triage(
    message: str,
    *,
    lab_evaluation: dict[str, Any] | None = None,
    drug_alerts: list[Any] | None = None,
    patient_context: list[str] | None = None,
    semantic: SemanticRedFlagDetector | None = None,
) -> TriageResult:
    """Prioridad mínima según reglas; `None` si ninguna regla aplica (decide el criterio del protocolo)."""
    plain = _plain(message)
    candidates: list[tuple[Priority, str]] = []

    flags = detect_red_flags(message)
    if semantic is not None:
        flags = list(dict.fromkeys(flags + semantic.detect(message)))
    candidates += [("CRITICA", RED_FLAG_LABELS[f]) for f in flags]

    if m := re.search(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", plain):
        sys_bp, dia_bp = int(m.group(1)), int(m.group(2))
        if 60 <= sys_bp <= 280 and 30 <= dia_bp <= 180 and sys_bp > dia_bp:
            if sys_bp >= 180 or dia_bp >= 120:
                candidates.append(("CRITICA", f"presión arterial {sys_bp}/{dia_bp} mmHg"))
            elif sys_bp >= 140 or dia_bp >= 90:
                candidates.append(("ALTA", f"presión arterial {sys_bp}/{dia_bp} mmHg"))
    spo2 = _first_number(r"(?:saturacion|sat\.?\s*o2|spo2|sato2)\D{0,20}(\d{2,3})\s*%?", plain)
    if spo2 is not None and 50 <= spo2 < 92:
        candidates.append(("CRITICA", f"saturación de oxígeno {spo2:g}%"))
    temp = _first_number(r"\b(3[89](?:[.,]\d)?|4[01](?:[.,]\d)?)\s*(?:°|º|grados|de\s+fiebre|c\b)", plain)
    if temp is not None and temp >= 38.5:
        candidates.append(("ALTA", f"fiebre de {temp:g} °C"))
    pain = _first_number(r"\b(10|[0-9])\s*/\s*10\b", plain) or _first_number(r"\b(10|[0-9])\s+(?:de|sobre)\s+10\b", plain)
    if pain is not None and pain >= 8:
        candidates.append(("ALTA", f"dolor {pain:g}/10"))

    inr = _first_number(r"\binr\D{0,12}(\d{1,2}(?:[.,]\d)?)", plain)
    if inr is not None and inr >= 4:
        candidates.append(("ALTA", f"INR de {inr:g}"))

    def present(pattern: re.Pattern[str]) -> bool:
        return any(not _is_negated(plain, m.start()) for m in pattern.finditer(plain))

    background = _plain(" | ".join(patient_context or []))
    candidates += [(prio, why) for who, what, prio, why in _CONTEXT_RULES if re.search(who, background) and present(what)]
    candidates += [("ALTA", why) for what, why in _ANY_PATIENT_RULES if present(what)]

    if lab_evaluation:
        for item in lab_evaluation.get("critical_items", []):
            candidates.append(("CRITICA", f"{item['display_name']} en rango crítico"))
        values = {i["canonical_key"]: i for i in lab_evaluation.get("items", [])}
        potassium = values.get("potasio", {}).get("value")
        if potassium is not None and (potassium > 5.5 or potassium < 3.0):
            candidates.append(("ALTA", f"potasio de {potassium:g} mEq/L"))
        sodium = values.get("sodio", {}).get("value")
        if sodium is not None and sodium < 130:
            candidates.append(("ALTA", f"sodio de {sodium:g} mEq/L"))
        altered = int(lab_evaluation.get("out_of_range_count", 0))
        if altered >= 2:
            candidates.append(("ALTA", f"{altered} valores de laboratorio alterados"))
        elif altered == 1:
            candidates.append(("MEDIA", "1 valor de laboratorio alterado"))
        elif values and not lab_evaluation.get("unread") and len(values) == sum(i["flag"] == "NORMAL" for i in values.values()):
            candidates.append(("BAJA", "valores de laboratorio dentro de rango"))

    for alert in drug_alerts or []:
        if alert.severity == "ALTA":
            candidates.append(("ALTA", "alerta farmacológica de gravedad alta"))
        else:
            candidates.append(("MEDIA", "alerta farmacológica moderada"))

    if not candidates:
        return TriageResult(None, [], flags)
    top = max((p for p, _ in candidates), key=_ORDER.__getitem__)
    reasons = list(dict.fromkeys(reason for p, reason in candidates if p == top))
    return TriageResult(top, reasons[:3], flags)
