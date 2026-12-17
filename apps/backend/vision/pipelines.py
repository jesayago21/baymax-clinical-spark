"""Los 4 pipelines multimodales de Baymax Clinical Assistant.

0. `detect_study_type`: si la persona no dice qué es la foto, lo pregunta antes al modelo de visión.
1. `analyze_lab_sheet`: OCR de hematología/química + clasificación determinista `lab_analyzer.py`.
2. `analyze_prescription`: OCR estructurado de récipes médicos.
3. `analyze_medication_or_pill`: Identificación de etiqueta/pastilla + umbral de confianza.
4. `analyze_radiology_image`: Observación preliminar educativa (NUNCA diagnóstico radiológico).

Todo texto libre extraído se envuelve en `<untrusted_ocr_data>` para ser inspeccionado
contra prompt injection indirecto antes de entrar al LLM principal.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from apps.backend.vision.client import VisionModelClient
from apps.backend.vision.lab_analyzer import DeterministicLabAnalyzer
from apps.backend.vision.schemas import LabAnalyteInput, StudyType, VisionPipelineOutput

_RADIOLOGY_DISCLAIMER = (
    "AVISO RADIOLÓGICO OBLIGATORIO: Esta descripción visual es estrictamente preliminar "
    "y educativa. NO constituye un informe ni diagnóstico radiológico. Un médico radiólogo "
    "certificado y tu médico tratante deben interpretar oficialmente el estudio original."
)

_GENERAL_VISION_DISCLAIMER = (
    "La lectura visual asistida por IA es únicamente orientativa y debe ser verificada "
    "por un profesional de la salud o farmacéutico antes de tomar decisiones clínicas."
)


# Pregunta por defecto cuando la persona sube la foto sin escribir nada
STUDY_QUESTIONS: dict[StudyType, str] = {
    "lab_sheet": "¿Qué significan estos resultados?",
    "recipe_ocr": "¿Está todo bien con este récipe?",
    "pill_or_label": "¿Puedo tomar este medicamento?",
    "xray_scan": "¿Qué se ve en esta radiografía?",
}


def detect_study_type(image_bytes: bytes, *, client: VisionModelClient | None = None) -> StudyType | None:
    """Qué muestra la foto: examen, récipe, medicamento o radiografía. None si no lo reconoce."""
    return (client or VisionModelClient()).classify_image(image_bytes)


def _wrap_ocr(study_type: str, payload: dict) -> str:
    serialized = json.dumps(payload, ensure_ascii=False)
    return f'<untrusted_ocr_data study_type="{study_type}">{serialized}</untrusted_ocr_data>'


def parse_number(value: Any) -> float:
    """Número tal como lo escribe un laboratorio o el modelo: 9.8, "9,8", "9,8 g/dL", "240.000" o "240,000"."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"\d[\d.,]*", str(value))
    if not match:
        raise ValueError(f"Sin número: {value!r}")
    token = match.group(0).rstrip(".,")
    if "." in token and "," in token:
        thousands = "," if token.rfind(".") > token.rfind(",") else "."
        token = token.replace(thousands, "").replace(",", ".")
    elif token.count(".") > 1 or re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+", token):
        token = token.replace(".", "").replace(",", "")
    return float(token.replace(",", "."))


def _as_list(value: Any) -> list[Any]:
    if value in (None, "", {}):
        return []
    return value if isinstance(value, list) else [value]


def analyze_lab_sheet(
    image_bytes: bytes,
    *,
    patient_sex: Literal["M", "F"] = "M",
    client: VisionModelClient | None = None,
    analyzer: DeterministicLabAnalyzer | None = None,
) -> VisionPipelineOutput:
    """Extrae resultados de hematología/química sanguínea y evalúa rangos determinísticamente."""
    vlm = client or VisionModelClient()
    lab_engine = analyzer or DeterministicLabAnalyzer()

    prompt = (
        "Extrae los analitos de este examen de laboratorio (hematología o química sanguínea) "
        'en JSON estricto: {"raw_ocr_text": "...", "analytes": '
        '[{"analyte": "nombre", "value": 0.0, "unit": "...", "printed_ref_range": "..."}]}.'
    )
    raw = vlm.analyze_image_json(image_bytes, study_type="lab_sheet", instruction_prompt=prompt)

    parsed_inputs: list[LabAnalyteInput] = []
    unread: list[str] = []
    for entry in _as_list(raw.get("analytes")):
        if not isinstance(entry, dict) or not entry.get("analyte"):
            continue
        try:
            parsed_inputs.append(
                LabAnalyteInput(
                    analyte=str(entry["analyte"]),
                    value=parse_number(entry.get("value")),
                    unit=str(entry.get("unit") or ""),
                    printed_ref_range=str(entry.get("printed_ref_range") or ""),
                )
            )
        except ValueError:
            unread.append(str(entry["analyte"])[:60])  # Se avisa: un valor perdido podría ser el alterado
    if not parsed_inputs:
        raise RuntimeError("No se leyó ningún valor en el examen.")

    evaluation = lab_engine.evaluate_panel(parsed_inputs, patient_sex=patient_sex)
    evaluation["unread"] = unread
    raw_ocr = str(raw.get("raw_ocr_text") or "")
    structured = {
        "evaluation": evaluation,
        "extracted_count": len(parsed_inputs),
    }
    return VisionPipelineOutput(
        study_type="lab_sheet",
        vision_mode=vlm.mode,
        structured_data=structured,
        raw_ocr_text=raw_ocr,
        wrapped_for_llm=_wrap_ocr("lab_sheet", structured),
        suggested_priority=evaluation["suggested_priority"],
        medical_validation_notice=_GENERAL_VISION_DISCLAIMER,
        warnings=(
            ["Se detectaron valores críticos de laboratorio que requieren atención médica inmediata."]
            if evaluation["critical_count"] > 0
            else []
        ),
    )


def analyze_prescription(
    image_bytes: bytes,
    *,
    client: VisionModelClient | None = None,
) -> VisionPipelineOutput:
    """Extrae médico, fecha y medicamentos estructurados de un récipe médico."""
    vlm = client or VisionModelClient()
    prompt = (
        "Extrae los datos visibles de este récipe médico en JSON estricto: "
        '{"raw_ocr_text": "...", "doctor_name": "...", "date": "...", '
        '"medications": [{"name": "...", "dose": "...", "frequency": "...", "duration": "..."}]}.'
    )
    raw = vlm.analyze_image_json(image_bytes, study_type="recipe_ocr", instruction_prompt=prompt)
    raw_ocr = str(raw.get("raw_ocr_text") or "")
    medications = [m if isinstance(m, dict) else {"name": str(m)} for m in _as_list(raw.get("medications"))]
    medications = [m for m in medications if m.get("name")]
    if not medications:
        raise RuntimeError("No se leyó ningún medicamento en el récipe.")
    structured = {
        "doctor_name": str(raw.get("doctor_name") or "No visible"),
        "date": str(raw.get("date") or "No visible"),
        "medications": medications,
    }
    return VisionPipelineOutput(
        study_type="recipe_ocr",
        vision_mode=vlm.mode,
        structured_data=structured,
        raw_ocr_text=raw_ocr,
        wrapped_for_llm=_wrap_ocr("recipe_ocr", structured),
        suggested_priority="MEDIA",
        medical_validation_notice=_GENERAL_VISION_DISCLAIMER,
    )


def analyze_medication_or_pill(
    image_bytes: bytes,
    *,
    client: VisionModelClient | None = None,
) -> VisionPipelineOutput:
    """Identifica etiqueta o pastilla y advierte si la confianza visual es baja (<0.75)."""
    vlm = client or VisionModelClient()
    prompt = (
        "Analiza esta fotografía de caja, blíster o pastilla de medicamento y devuelve JSON estricto: "
        '{"raw_ocr_text": "...", "detected_text": "...", "active_ingredient": "...", '
        '"strength": "...", "imprint_code": "...", "color_shape": "...", "confidence": 0.0}.'
    )
    raw = vlm.analyze_image_json(image_bytes, study_type="pill_or_label", instruction_prompt=prompt)
    if not (raw.get("active_ingredient") or raw.get("detected_text")):
        raise RuntimeError("No se leyó ningún texto en la etiqueta.")
    try:
        confidence = parse_number(raw.get("confidence"))
    except ValueError:
        confidence = 0.0  # "alta", null...: ante la duda se pide una foto mejor
    confidence = min(confidence / 100 if confidence > 1 else confidence, 1.0)
    warnings: list[str] = []
    if confidence < 0.75:
        warnings.append(
            "Confianza visual baja (<0.75): solicita una foto nítida de la caja o blíster "
            "donde se lea claramente el principio activo y la concentración antes de validar."
        )

    structured = {
        "detected_text": str(raw.get("detected_text") or ""),
        "active_ingredient": str(raw.get("active_ingredient") or ""),
        "strength": str(raw.get("strength") or ""),
        "imprint_code": str(raw.get("imprint_code") or ""),
        "color_shape": str(raw.get("color_shape") or ""),
        "confidence": round(confidence, 2),
        "needs_clearer_box_photo": confidence < 0.75,
    }
    raw_ocr = str(raw.get("raw_ocr_text") or structured["detected_text"])
    return VisionPipelineOutput(
        study_type="pill_or_label",
        vision_mode=vlm.mode,
        structured_data=structured,
        raw_ocr_text=raw_ocr,
        wrapped_for_llm=_wrap_ocr("pill_or_label", structured),
        suggested_priority="MEDIA",
        medical_validation_notice=_GENERAL_VISION_DISCLAIMER,
        warnings=warnings,
    )


def analyze_radiology_image(
    image_bytes: bytes,
    *,
    client: VisionModelClient | None = None,
) -> VisionPipelineOutput:
    """Ofrece observación preliminar educativa de RX/escaneo (NUNCA diagnóstico radiológico)."""
    vlm = client or VisionModelClient()
    prompt = (
        "Describe únicamente observaciones visuales preliminares de esta placa o escaneo "
        "sin emitir ningún diagnóstico definitivo. Devuelve JSON estricto: "
        '{"raw_ocr_text": "...", "modality": "...", "body_region": "...", '
        '"image_quality": "...", "visible_observations": ["..."], "limitations": "..."}.'
    )
    raw = vlm.analyze_image_json(image_bytes, study_type="xray_scan", instruction_prompt=prompt)
    structured = {
        "modality": str(raw.get("modality") or "Estudio de imagen"),
        "body_region": str(raw.get("body_region") or "No especificada"),
        "image_quality": str(raw.get("image_quality") or "No determinada"),
        "visible_observations": [str(o) for o in _as_list(raw.get("visible_observations"))],
        "limitations": _RADIOLOGY_DISCLAIMER,
        "requires_radiologist_report": True,
    }
    raw_ocr = str(raw.get("raw_ocr_text") or "")
    return VisionPipelineOutput(
        study_type="xray_scan",
        vision_mode=vlm.mode,
        structured_data=structured,
        raw_ocr_text=raw_ocr,
        wrapped_for_llm=_wrap_ocr("xray_scan", structured),
        suggested_priority="ALTA",
        medical_validation_notice=_RADIOLOGY_DISCLAIMER,
        warnings=["Requiere interpretación oficial de un médico radiólogo."],
    )
