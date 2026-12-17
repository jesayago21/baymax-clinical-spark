"""Analizador determinista de valores de laboratorio (Hematología y Química Sanguínea).

Regla de arquitectura:
El modelo de visión (`Qwen3-VL`) extrae analitos, valores numéricos y unidades;
el cálculo de valores fuera de rango y críticos se ejecuta EXCLUSIVAMENTE en este
módulo Python contra `knowledge_base/lab_reference_ranges.json` (cero errores
aritméticos ni alucinaciones).
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Literal

from apps.backend.vision.schemas import LabAnalyteEvaluated, LabAnalyteInput, LabFlag

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RANGES_PATH = _REPO_ROOT / "knowledge_base" / "lab_reference_ranges.json"


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.strip().lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(plain.replace("_", " ").replace("-", " ").split())


# (analito, unidad impresa) -> factor a la unidad de la tabla
_CONVERSIONS = {("glucosa", "mmol/l"): 18.0, ("hemoglobina", "g/l"): 0.1}


class DeterministicLabAnalyzer:
    """Normaliza sinónimos clínicos y clasifica valores contra rangos de referencia."""

    def __init__(self, ranges_path: Path = DEFAULT_RANGES_PATH) -> None:
        raw = json.loads(ranges_path.read_text(encoding="utf-8"))
        self.analytes: dict[str, dict[str, Any]] = raw["analytes"]
        self._synonym_map: dict[str, str] = {}
        for canonical, spec in self.analytes.items():
            self._synonym_map[_norm(canonical)] = canonical
            self._synonym_map[_norm(spec["display_name"])] = canonical
            for syn in spec.get("synonyms", []):
                self._synonym_map[_norm(syn)] = canonical

    def resolve_canonical_key(self, raw_name: str) -> str | None:
        key = _norm(raw_name)
        if key in self._synonym_map:
            return self._synonym_map[key]
        # Respaldo por coincidencia parcial segura en nombres compuestos (ej. "Glucosa sérica en ayunas")
        for syn, canonical in self._synonym_map.items():
            if len(syn) >= 4 and syn in key:
                return canonical
        return None

    def _to_reference_unit(self, value: float, unit: str, canonical: str) -> float | None:
        """Pasa el valor a la unidad de la tabla, o None si está en otra unidad que no sabemos convertir."""
        reference = str(self.analytes[canonical]["unit"])
        printed = unit.lower().replace(" ", "").replace("µ", "u").replace("μ", "u")
        if "x10^3" in reference:
            return value / 1000 if value >= 1000 else value  # Muchos laboratorios imprimen 240000 y no 240
        if (canonical, printed) in _CONVERSIONS:
            return round(value * _CONVERSIONS[canonical, printed], 1)
        other_scale = (reference == "mg/dL" and printed.endswith("mol/l")) or (reference == "%" and printed and "%" not in printed)
        return None if other_scale else value  # Sodio y potasio: mmol/L y mEq/L son lo mismo

    def evaluate_single(
        self,
        item: LabAnalyteInput,
        *,
        patient_sex: Literal["M", "F"] = "M",
    ) -> LabAnalyteEvaluated:
        canonical = self.resolve_canonical_key(item.analyte)
        val = self._to_reference_unit(float(item.value), item.unit, canonical) if canonical else None
        if canonical is None or val is None:
            return LabAnalyteEvaluated(
                raw_name=item.analyte,
                canonical_key="unknown",
                display_name=item.analyte,
                value=float(item.value),
                unit=item.unit,
                ref_low=None,
                ref_high=None,
                flag="SIN_RANGO",
                is_out_of_range=False,
                is_critical=False,
            )

        spec = self.analytes[canonical]
        ranges_by_sex = spec["ranges"]
        bounds = ranges_by_sex.get(patient_sex) or ranges_by_sex.get("ALL")
        low = float(bounds["low"])
        high = float(bounds["high"])
        crit_low = float(bounds["critical_low"])
        crit_high = float(bounds["critical_high"])

        flag: LabFlag
        if val <= crit_low:
            flag = "CRITICO_BAJO"
        elif val >= crit_high:
            flag = "CRITICO_ALTO"
        elif val < low:
            flag = "BAJO"
        elif val > high:
            flag = "ALTO"
        else:
            flag = "NORMAL"

        return LabAnalyteEvaluated(
            raw_name=item.analyte,
            canonical_key=canonical,
            display_name=str(spec["display_name"]),
            value=val,
            unit=str(spec["unit"]) if val != float(item.value) else item.unit or str(spec["unit"]),
            ref_low=low,
            ref_high=high,
            flag=flag,
            is_out_of_range=flag != "NORMAL",
            is_critical=flag in ("CRITICO_BAJO", "CRITICO_ALTO"),
        )

    def evaluate_panel(
        self,
        items: list[LabAnalyteInput],
        *,
        patient_sex: Literal["M", "F"] = "M",
    ) -> dict[str, Any]:
        evaluated = [self.evaluate_single(item, patient_sex=patient_sex) for item in items]
        critical = [e for e in evaluated if e.is_critical]
        out_of_range = [e for e in evaluated if e.is_out_of_range]

        if critical:
            suggested_priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"] = "CRITICA"
        elif len(out_of_range) >= 2:
            suggested_priority = "ALTA"
        elif len(out_of_range) == 1:
            suggested_priority = "MEDIA"
        else:
            suggested_priority = "BAJA"

        soap_objective_lines = []
        for e in evaluated:
            ref_str = (
                f" (ref: {e.ref_low}-{e.ref_high} {e.unit})"
                if e.ref_low is not None and e.ref_high is not None
                else ""
            )
            soap_objective_lines.append(
                f"{e.display_name}: {e.value} {e.unit} [{e.flag}]{ref_str}"
            )

        return {
            "patient_sex_applied": patient_sex,
            "total_analytes": len(evaluated),
            "out_of_range_count": len(out_of_range),
            "critical_count": len(critical),
            "suggested_priority": suggested_priority,
            "items": [e.to_dict() for e in evaluated],
            "out_of_range_items": [e.to_dict() for e in out_of_range],
            "critical_items": [e.to_dict() for e in critical],
            "soap_objective_summary": "; ".join(soap_objective_lines),
        }
