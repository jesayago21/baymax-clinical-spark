"""Ensambla el contexto clínico verificado de un turno (alertas, prioridad, farmacia y evidencia).

Lo usan el orquestador en producción y `training/scripts/build_dataset.py`, de modo que el
modelo se entrena con exactamente el mismo formato y la misma recuperación que verá en vivo.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from apps.backend.orchestrator.prompting import PromptContext
from apps.backend.orchestrator.triage import (
    RED_FLAG_LABELS,
    SemanticRedFlagDetector,
    TriageResult,
    evaluate_triage,
)
from apps.backend.rag.retriever import ClinicalHybridRetriever, RagChunk, RagRetrievalResult
from apps.mcp_servers.clinica_db.interactions import (
    DrugAlert,
    check_drug_safety,
    display_name,
    find_drugs,
    normalize,
    suggested_drugs,
)

MAX_CHUNKS = 3

# Raíces de denominaciones comunes internacionales: permiten reconocer fármacos fuera del
# inventario sin enviar texto libre del paciente a ningún servicio externo.
_INN_STEMS = re.compile(
    r"\b[a-z]{3,}(?:glutida|gliptina|gliflozina|glitazona|sartan|pril|prilo|olol|dipino|statina|prazol|tidina|cilina|"
    r"micina|oxacino|ciclina|conazol|ciclovir|triptan|setron|azepam|zolam|oxetina|pramina|caina|profeno|coxib|"
    r"xaban|gatran|parina|mab|tinib|lukast|terol|sonida|metasona|solona|tiazida|semida|formina|lactona|fibrato)\b"
)
_WEB_CONDITIONS = (
    "hipertension", "diabetes", "anemia", "migrana", "asma", "dengue", "gastroparesia", "hipotiroidismo",
    "hipertiroidismo", "neumonia", "bronquitis", "gripe", "covid", "alergia", "urticaria", "reflujo", "gastritis",
    "colesterol", "trigliceridos", "embarazo", "lactancia", "insuficiencia renal", "insuficiencia cardiaca",
    "fibrilacion auricular", "epilepsia", "gota", "artritis", "osteoporosis", "infeccion urinaria", "varicela",
    "sarampion", "kawasaki", "celiaca", "psoriasis", "lupus", "endometriosis", "glaucoma", "hepatitis",
    "interacciones", "efectos secundarios", "contraindicaciones", "dosis", "vacuna",
)


def build_safe_web_query(text: str) -> str:
    """Consulta para el respaldo web formada SOLO por términos de un vocabulario médico cerrado.

    Zero data egress: ni el mensaje, ni el OCR, ni nombres, cédulas o valores del paciente
    salen del equipo. Si no se reconoce ningún término, devuelve "" y no se consulta la web.
    """
    plain = normalize(text)
    drugs = [display_name(d) for d in find_drugs(text)]
    stems = [m.group(0) for m in _INN_STEMS.finditer(plain)]
    known = {normalize(d) for d in drugs}
    terms = drugs + [s for s in stems if s not in known] + [c for c in _WEB_CONDITIONS if c in plain]
    return " ".join(list(dict.fromkeys(terms))[:5])


@dataclass(slots=True)
class TurnContext:
    prompt: PromptContext
    triage: TriageResult
    alerts: list[DrugAlert] = field(default_factory=list)
    rag: RagRetrievalResult | None = None


_SMALL_TALK = re.compile(
    r"^\W*(?:(?:muchas\s+)?gracias|hola|hello|buen[oa]s?\s+(?:dias|tardes|noches)|buenas|ok|okey|listo|entendido|"
    r"de\s+acuerdo|perfecto|chao|adios|hasta\s+(?:luego|pronto))\b"
)


def is_small_talk(message: str) -> bool:
    """Saludo, despedida o agradecimiento breve: no hace falta buscar evidencia clínica."""
    return bool(_SMALL_TALK.search(normalize(message))) and len(message.split()) <= 7


_NEW_COMPLAINT = re.compile(r"\b(?:me|le)\s+(?:esta\s+)?(?:duel|dol|ard|pic)\w*|\b(?:tengo|tiene|siento|siente)\s+(?:un\s+|mucho\s+)?(?:dolor|ardor|fiebre|tos|mareos?|nauseas?)\b")


def is_new_complaint(message: str) -> bool:
    """Nombra un síntoma propio: se entiende solo, y mezclarlo con el mensaje anterior desvía la búsqueda."""
    return bool(_NEW_COMPLAINT.search(normalize(message)))


def _drugs_in_study(vision: dict[str, Any] | None) -> list[str]:
    if not vision:
        return []
    data = vision["structured_data"]
    if vision["study_type"] == "pill_or_label":
        return find_drugs(f"{data.get('active_ingredient', '')} {data.get('detected_text', '')}")
    if vision["study_type"] == "recipe_ocr":
        return [d for m in data.get("medications", []) for d in find_drugs(str(m.get("name") or ""))]
    return []


def _retrieval_hints(
    message: str,
    alerts: list[DrugAlert],
    drugs: list[str],
    lab_evaluation: dict[str, Any] | None,
    triage: TriageResult,
) -> list[str]:
    hints: list[str] = []
    if triage.red_flags:
        hints.append("signos de alarma críticos " + " ".join(RED_FLAG_LABELS[f] for f in triage.red_flags))
    hints += [f"{a.drug} {a.against} {a.effect}" for a in alerts[:2]]
    if not alerts:
        hints += [f"{display_name(d)} {message}" for d in drugs[:2]]
    for item in (lab_evaluation or {}).get("out_of_range_items", [])[:3]:
        level = "alto" if "ALTO" in str(item["flag"]) else "bajo"
        hints.append(f"{item['display_name']} {level} qué significan los resultados")
    return hints[:4]


# Motivo de prioridad -> documento que lo explica: (inicio del motivo, doc_id, sección, consulta)
_REASON_EVIDENCE = (
    ("presión arterial", "gpc-hta-02", "1", "crisis hipertensiva presión arterial"),
    ("sangrado o moretones en paciente anticoagulado", "cima-warfarina", "4.8", "hemorragia sangrado hematoma"),
    ("golpe en la cabeza en paciente anticoagulado", "cima-warfarina", "4.8", "hemorragia sangrado hematoma"),
    ("posible hipoglucemia", "cima-glibenclamida", "4.4", "hipoglucemia síntomas"),
)


def _patient_specific_evidence(
    message: str, active_meds: list[str], triage: TriageResult, retriever: ClinicalHybridRetriever
) -> RagChunk | None:
    """Evidencia que la búsqueda general no encuentra porque depende de QUIÉN pregunta.

    "Me salieron moretones" no menciona la warfarina, y "PA 186/122" no dice "crisis hipertensiva".
    """
    for reason in triage.reasons:
        for start, doc_id, section, query in _REASON_EVIDENCE:
            if reason.startswith(start):
                return retriever.best_in_section(doc_id, section, query)
    active = {f"cima-{d}" for med in active_meds for d in find_drugs(med)}
    return retriever.side_effect_evidence(active, message) if active else None


def check_reply_drugs(reply: str, turn: TurnContext) -> list[DrugAlert]:
    """Alertas de los fármacos que sugiere el propio modelo y que nadie había consultado."""
    profile = turn.prompt.profile
    active_meds = list(profile.get("active_meds") or [])
    known = {d for text in [*active_meds, turn.prompt.message] for d in find_drugs(text)}
    known |= set(_drugs_in_study(turn.prompt.vision))
    return check_drug_safety(
        [d for d in suggested_drugs(reply) if d not in known],
        active_meds=active_meds,
        allergies=list(profile.get("allergies") or []),
        conditions=list(profile.get("chronic_conditions") or []),
    )


def assemble_turn(
    *,
    message: str,
    role: str,
    profile: dict[str, Any],
    history: list[dict[str, Any]],
    vision: dict[str, Any] | None,
    retriever: ClinicalHybridRetriever,
    pharmacy_lookup: Callable[[str], dict[str, Any]],
    previous_message: str = "",
    semantic: SemanticRedFlagDetector | None = None,
    max_chunks: int = MAX_CHUNKS,
) -> TurnContext:
    allergies = list(profile.get("allergies") or [])
    active_meds = list(profile.get("active_meds") or [])
    conditions = list(profile.get("chronic_conditions") or [])

    study_drugs = _drugs_in_study(vision)
    # "Ya me tomé una": si el mensaje no nombra ningún fármaco, se habla del turno anterior
    drugs = list(dict.fromkeys(study_drugs + find_drugs(message))) or find_drugs(previous_message)
    alerts = check_drug_safety(drugs, active_meds=active_meds, allergies=allergies, conditions=conditions)

    lab = vision["structured_data"]["evaluation"] if vision and vision["study_type"] == "lab_sheet" else None
    triage = evaluate_triage(
        message,
        lab_evaluation=lab,
        drug_alerts=alerts,
        patient_context=conditions + active_meds,
        semantic=None if is_small_talk(message) else semantic,
    )

    # Farmacia: solo si preguntan por un fármaco; nunca se ofrece como alternativa algo contraindicado
    pharmacy: list[dict[str, Any]] = []
    for drug in drugs[:3]:
        result = pharmacy_lookup(display_name(drug).split(" (")[0].split("-")[0])
        if not result.get("ok"):
            continue
        result = dict(result)
        result["in_stock_alternatives"] = [
            m
            for m in result.get("in_stock_alternatives", [])
            if not any(
                a.severity == "ALTA"
                for a in check_drug_safety(
                    find_drugs(m["generic_name"]), active_meds=active_meds, allergies=allergies, conditions=conditions
                )
            )
        ]
        pharmacy.append(result)

    hints = _retrieval_hints(message, alerts, drugs, lab, triage)
    if is_new_complaint(message):
        previous_message = ""
    if previous_message:  # "¿y cada cuánto?" solo se entiende con la pregunta anterior
        hints = [f"{previous_message[:300]} {message}", *hints]
    if is_small_talk(message) and not vision:
        rag = RagRetrievalResult(query=message, mode="small_talk", needs_web_fallback=False)
    else:
        rag = retriever.retrieve(message, top_k=max_chunks, hints=hints[:4])
        if not (drugs or lab or triage.red_flags):
            extra = _patient_specific_evidence(f"{previous_message[:300]} {message}", active_meds, triage, retriever)
            if extra:
                main = [c for c in rag.chunks if c.score >= rag.threshold and c.citation != extra.citation]
                rag.chunks = main[: max_chunks - 1] + [extra]
                rag.needs_web_fallback = False
                rag.max_score = max(rag.max_score, extra.score)
    # La evidencia que respalda cada alerta va siempre en el contexto: así su cita es verificable
    chunks: list[RagChunk] = []
    for alert in alerts[:2]:
        chunk = retriever.best_in_section(alert.doc_id, alert.section, f"{alert.drug} {alert.against} {alert.effect}")
        if chunk and chunk.chunk_key not in {c.chunk_key for c in chunks}:
            chunks.append(chunk)
    if not rag.needs_web_fallback or chunks:
        # Los fragmentos flojos solo alargan el contexto y distraen al modelo
        chunks += [
            c for c in rag.chunks if c.score >= rag.threshold and c.citation not in {x.citation for x in chunks}
        ]
    chunks = chunks[:max_chunks]

    prompt = PromptContext(
        message=message,
        role=role,
        profile=profile,
        history=history,
        priority=triage.effective_priority,
        priority_reasons=triage.effective_reasons,
        alerts=[a.to_text() for a in alerts[:3]],
        vision=vision,
        pharmacy=pharmacy,
        chunks=chunks,
    )
    return TurnContext(prompt=prompt, triage=triage, alerts=alerts, rag=rag)
