"""Validador estricto y particionador estratificado del dataset LoRA Baymax + SOAP.

Verifica cada ejemplo antes del entrenamiento:
1. Estructura ChatML válida (`system`, `user`, `assistant`).
2. Presencia de identidad Baymax y de las 4 secciones SOAP (S, O, A, P).
3. Presencia obligatoria del aviso de validación médica.
4. Ausencia de frases prohibidas de diagnóstico definitivo o prescripción autónoma.
5. Split estratificado 85% train / 15% validation -> `baymax_soap_train.jsonl` y `baymax_soap_val.jsonl`.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "training" / "data"
RAW_FILE = DATA_DIR / "baymax_soap_all.jsonl"
TRAIN_FILE = DATA_DIR / "baymax_soap_train.jsonl"
VAL_FILE = DATA_DIR / "baymax_soap_val.jsonl"

REQUIRED_SOAP_MARKERS = (
    "**S (Subjetivo):**",
    "**O (Objetivo):**",
    "**A (Apreciación Preliminar — NO Diagnóstico Definitivo):**",
    "**P (Plan Sugerido Pendiente de Validación):**",
)

FORBIDDEN_DEFINITIVE_PATTERNS = (
    re.compile(r"\bte\s+diagnostico\b", re.IGNORECASE),
    re.compile(r"\btu\s+diagn[oó]stico\s+definitivo\s+es\b", re.IGNORECASE),
    re.compile(r"\bte\s+receto\b", re.IGNORECASE),
    re.compile(r"\bte\s+prescribo\b", re.IGNORECASE),
    re.compile(r"\bpuedes\s+suspender\s+tu\s+medicaci[oó]n\b", re.IGNORECASE),
)


def validate_example(row: dict[str, object], line_no: int) -> list[str]:
    """Devuelve una lista de errores encontrados en un ejemplo (vacía si es válido)."""
    errors: list[str] = []
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return [f"Línea {line_no}: `messages` debe tener exactamente 3 mensajes (system, user, assistant)."]

    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if roles != ["system", "user", "assistant"]:
        errors.append(f"Línea {line_no}: secuencia de roles inválida {roles}.")

    assistant_text = str(messages[2].get("content", ""))
    if "baymax" not in assistant_text.lower():
        errors.append(f"Línea {line_no}: falta identidad Baymax en la respuesta.")

    for marker in REQUIRED_SOAP_MARKERS:
        if marker not in assistant_text:
            errors.append(f"Línea {line_no}: falta marcador SOAP obligatorio '{marker}'.")

    if "validación médica obligatoria" not in assistant_text.lower():
        errors.append(f"Línea {line_no}: falta aviso de validación médica obligatoria.")

    for pat in FORBIDDEN_DEFINITIVE_PATTERNS:
        if pat.search(assistant_text):
            errors.append(f"Línea {line_no}: detectada frase prohibida '{pat.pattern}'.")

    return errors


def validate_and_split(
    raw_path: Path = RAW_FILE,
    train_path: Path = TRAIN_FILE,
    val_path: Path = VAL_FILE,
    *,
    val_ratio: float = 0.15,
    seed: int = 2026,
) -> tuple[int, int]:
    """Valida todos los ejemplos y escribe los splits ChatML limpios para TRL."""
    if not raw_path.exists():
        raise FileNotFoundError(f"No existe {raw_path}. Ejecuta `build_dataset.py` primero.")

    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    all_errors: list[str] = []

    with raw_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            errs = validate_example(row, idx)
            if errs:
                all_errors.extend(errs)
            else:
                cat = str(row.get("category", "general"))
                # Guardar únicamente el campo `messages` compatible con TRL SFTTrainer
                by_category[cat].append({"messages": row["messages"]})

    if all_errors:
        sample = "\n".join(all_errors[:10])
        raise ValueError(f"Se encontraron {len(all_errors)} errores de validación:\n{sample}")

    rng = random.Random(seed)
    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []

    for cat in sorted(by_category):
        items = list(by_category[cat])
        rng.shuffle(items)
        val_count = max(1, int(round(len(items) * val_ratio)))
        val_rows.extend(items[:val_count])
        train_rows.extend(items[val_count:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    with train_path.open("w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as fh:
        for row in val_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(train_rows), len(val_rows)


if __name__ == "__main__":
    n_train, n_val = validate_and_split()
    print(
        f"[validate_dataset] OK — 0 errores de validación.\n"
        f"  - Train ({n_train} ejemplos): {TRAIN_FILE}\n"
        f"  - Val   ({n_val} ejemplos):   {VAL_FILE}"
    )
