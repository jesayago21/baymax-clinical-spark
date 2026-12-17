"""Contratos de datos estructurados para los 4 pipelines de Visión Multimodal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

StudyType = Literal["lab_sheet", "recipe_ocr", "pill_or_label", "xray_scan"]
# Lo que puede pedir la interfaz: un tipo concreto o «auto», que pregunta primero al modelo de visión qué es
StudyChoice = Literal["auto", "lab_sheet", "recipe_ocr", "pill_or_label", "xray_scan"]
LabFlag = Literal["NORMAL", "BAJO", "ALTO", "CRITICO_BAJO", "CRITICO_ALTO", "SIN_RANGO"]


@dataclass(slots=True)
class LabAnalyteInput:
    analyte: str
    value: float
    unit: str = ""
    printed_ref_range: str = ""


@dataclass(slots=True)
class LabAnalyteEvaluated:
    raw_name: str
    canonical_key: str
    display_name: str
    value: float
    unit: str
    ref_low: float | None
    ref_high: float | None
    flag: LabFlag
    is_out_of_range: bool
    is_critical: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VisionPipelineOutput:
    study_type: StudyType
    vision_mode: str
    structured_data: dict[str, Any]
    raw_ocr_text: str
    wrapped_for_llm: str
    suggested_priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"]
    medical_validation_notice: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
