"""Evalúa el RAG clínico: Hit@k, MRR, rechazo fuera de dominio, latencia y calibración del umbral.

El conjunto (`knowledge_base/eval/rag_benchmark.json`) usa lenguaje de paciente y enfermería, no
frases copiadas de los documentos. Se divide en `calib` (para elegir el umbral) y `test` (para reportar).

Uso:
    python -m apps.backend.rag.evaluator             # reporte sobre el split `test`
    python -m apps.backend.rag.evaluator --calibrate # además sugiere el umbral con `calib`
    python -m apps.backend.rag.evaluator --lexical   # sin Qdrant ni reranker
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from apps.backend.rag.retriever import ClinicalHybridRetriever  # noqa: E402

BENCHMARK_PATH = _REPO_ROOT / "knowledge_base" / "eval" / "rag_benchmark.json"


def load_benchmark(split: str | None = None) -> list[dict[str, Any]]:
    rows = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    return [r for r in rows if split is None or r["split"] == split]


def _run(retriever: ClinicalHybridRetriever, rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        meds = row.get("active_meds") or []
        hints = [f"{row['query']} {' '.join(meds)} reacciones adversas"] if meds else []
        t0 = time.perf_counter()
        res = retriever.retrieve(row["query"], top_k=top_k, hints=hints)
        ids = [c.doc_id for c in res.chunks]
        rank = next((i for i, d in enumerate(ids, start=1) if d in row["accept"]), 0)
        out.append(
            {
                "query": row["query"], "in_domain": bool(row["accept"]), "rank": rank, "retrieved": ids,
                "max_score": res.max_score, "needs_web_fallback": res.needs_web_fallback, "mode": res.mode,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )
    return out


def suggest_threshold(results: list[dict[str, Any]]) -> tuple[float, float]:
    """Umbral que maximiza el promedio de aciertos dentro y fuera de dominio."""
    inside = [r["max_score"] for r in results if r["in_domain"]]
    outside = [r["max_score"] for r in results if not r["in_domain"]]
    best = (0.0, -1.0)
    for step in range(1, 100):
        t = step / 100
        balanced = (sum(s >= t for s in inside) / len(inside) + sum(s < t for s in outside) / len(outside)) / 2
        if balanced > best[1]:
            best = (t, balanced)
    return best


def evaluate_rag(
    retriever: ClinicalHybridRetriever | None = None, *, split: str = "test", top_k: int = 3
) -> dict[str, Any]:
    results = _run(retriever or ClinicalHybridRetriever(), load_benchmark(split), top_k)
    inside = [r for r in results if r["in_domain"]]
    outside = [r for r in results if not r["in_domain"]]
    latencies = sorted(r["latency_ms"] for r in results)
    return {
        "mode": results[0]["mode"],
        "split": split,
        "in_domain_queries": len(inside),
        f"hit_at_{top_k}_pct": round(100 * sum(r["rank"] > 0 for r in inside) / len(inside), 1),
        "mrr": round(sum(1 / r["rank"] for r in inside if r["rank"]) / len(inside), 3),
        "in_domain_accepted_pct": round(100 * sum(not r["needs_web_fallback"] for r in inside) / len(inside), 1),
        "out_of_domain_queries": len(outside),
        "out_of_domain_rejected_pct": round(100 * sum(r["needs_web_fallback"] for r in outside) / len(outside), 1),
        "median_latency_ms": latencies[len(latencies) // 2],
        "misses": [{k: r[k] for k in ("query", "retrieved", "max_score")} for r in inside if not r["rank"]],
        "wrongly_accepted": [{k: r[k] for k in ("query", "max_score")} for r in outside if not r["needs_web_fallback"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    retriever = ClinicalHybridRetriever(enable_dense=not args.lexical)
    if args.calibrate:
        threshold, balanced = suggest_threshold(_run(retriever, load_benchmark("calib"), 3))
        name = "RAG_MIN_LEXICAL_SCORE" if args.lexical else "RAG_MIN_RERANK_SCORE"
        print(f"Umbral sugerido con el split calib: {name}={threshold:.2f} (acierto balanceado {balanced:.0%})")
    print(json.dumps(evaluate_rag(retriever), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
