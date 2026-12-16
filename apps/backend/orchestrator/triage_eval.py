"""Mide la detección de emergencias (reglas + capa semántica) con frases coloquiales.

Uso: python -m apps.backend.orchestrator.triage_eval
Las frases de `test` no están entre los ejemplos con los que se ajusta el clasificador.
"""

from __future__ import annotations

import json
from pathlib import Path

from apps.backend.orchestrator.triage import SemanticRedFlagDetector, detect_red_flags
from apps.backend.rag.retriever import ClinicalHybridRetriever

BENCHMARK = Path(__file__).resolve().parents[3] / "knowledge_base" / "eval" / "red_flag_benchmark.json"


def main() -> None:
    embed = ClinicalHybridRetriever().embedding_function()
    semantic = SemanticRedFlagDetector(embed) if embed else None
    if semantic is None:
        print("Aviso: sin bge-m3 solo se miden las reglas de texto.")
    for split, rows in json.loads(BENCHMARK.read_text(encoding="utf-8")).items():
        missed, false_alarms = [], []
        for text, is_emergency in rows:
            flagged = bool(detect_red_flags(text) or (semantic and semantic.detect(text)))
            if is_emergency and not flagged:
                missed.append(text)
            if not is_emergency and flagged:
                false_alarms.append(text)
        total = sum(label for _, label in rows)
        print(f"[{split}] emergencias detectadas: {total - len(missed)}/{total} | falsas alarmas: {len(false_alarms)}/{len(rows) - total}")
        print("  no detectadas:", missed)
        print("  falsas alarmas:", false_alarms)


if __name__ == "__main__":
    main()
