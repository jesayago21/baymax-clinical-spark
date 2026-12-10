"""Evaluador automático de calidad del RAG clínico (Hit@5, MRR, Fallback Web y Latencia).

Uso en DGX Spark:
    uv run python -m apps.backend.rag.evaluator
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from apps.backend.rag.retriever import ClinicalHybridRetriever

EVAL_BENCHMARK: list[dict[str, Any]] = [
    {
        "query": "¿Qué antibiótico alternativo se valora si hay alergia a penicilina y amoxicilina?",
        "expected_doc_id": "gpc-ira-04",
        "expect_fallback": False,
    },
    {
        "query": "¿Cuáles son los signos de alarma críticos de dolor torácico y criterios FAST en triaje?",
        "expected_doc_id": "gpc-triaje-01",
        "expect_fallback": False,
    },
    {
        "query": "Presión arterial 180/120 crisis hipertensiva y control de potasio con enalapril en ERC",
        "expected_doc_id": "gpc-hta-02",
        "expect_fallback": False,
    },
    {
        "query": "Manejo de hipoglucemia crítica glucosa menor a 54 mg/dL en diabetes tipo 2 con metformina",
        "expected_doc_id": "gpc-dm2-03",
        "expect_fallback": False,
    },
    {
        "query": "Interacción peligrosa de warfarina con aspirina e ibuprofeno y riesgo de sangrado INR",
        "expected_doc_id": "pharm-seg-05",
        "expect_fallback": False,
    },
    {
        "query": "Cómo tomar levotiroxina separada de omeprazol y sulfato ferroso",
        "expected_doc_id": "pharm-seg-05",
        "expect_fallback": False,
    },
    {
        "query": "Fiebre aguda con plaquetas bajas trombocitopenia y evitar AINEs",
        "expected_doc_id": "gpc-triaje-01",
        "expect_fallback": False,
    },
    {
        "query": "Asma bronquial e intolerancia a AINEs ibuprofeno usar paracetamol",
        "expected_doc_id": "gpc-ira-04",
        "expect_fallback": False,
    },
    # 2 consultas deliberadamente FUERA del corpus local -> deben disparar fallback web
    {
        "query": "Interacciones farmacológicas de semaglutida Ozempic en gastroparesia",
        "expected_doc_id": None,
        "expect_fallback": True,
    },
    {
        "query": "Protocolo de inmunoglobulina intravenosa para enfermedad de Kawasaki pediátrica",
        "expected_doc_id": None,
        "expect_fallback": True,
    },
]


def evaluate_rag(retriever: ClinicalHybridRetriever | None = None) -> dict[str, Any]:
    ret = retriever or ClinicalHybridRetriever()
    in_domain_total = 0
    hits_at_5 = 0
    mrr_sum = 0.0
    fallback_total = 0
    fallback_correct = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for case in EVAL_BENCHMARK:
        t0 = time.perf_counter()
        res = ret.retrieve(case["query"], top_k=5)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        retrieved_ids = [c.doc_id for c in res.chunks]
        if case["expect_fallback"]:
            fallback_total += 1
            ok = res.needs_web_fallback is True
            if ok:
                fallback_correct += 1
            details.append(
                {
                    "query": case["query"],
                    "expected": "WEB_FALLBACK",
                    "max_score": res.max_score,
                    "needs_web_fallback": res.needs_web_fallback,
                    "passed": ok,
                    "latency_ms": elapsed_ms,
                }
            )
        else:
            in_domain_total += 1
            expected = case["expected_doc_id"]
            rank = retrieved_ids.index(expected) + 1 if expected in retrieved_ids else 0
            hit = rank > 0 and not res.needs_web_fallback
            if hit:
                hits_at_5 += 1
                mrr_sum += 1.0 / rank
            details.append(
                {
                    "query": case["query"],
                    "expected_doc_id": expected,
                    "retrieved_top3": retrieved_ids[:3],
                    "rank": rank,
                    "max_score": res.max_score,
                    "needs_web_fallback": res.needs_web_fallback,
                    "passed": hit,
                    "latency_ms": elapsed_ms,
                }
            )

    return {
        "mode": ret.retrieve(EVAL_BENCHMARK[0]["query"], top_k=1).mode,
        "in_domain_queries": in_domain_total,
        "hit_at_5_pct": round(100.0 * hits_at_5 / max(1, in_domain_total), 1),
        "mrr": round(mrr_sum / max(1, in_domain_total), 4),
        "fallback_queries": fallback_total,
        "fallback_accuracy_pct": round(100.0 * fallback_correct / max(1, fallback_total), 1),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "details": details,
    }


if __name__ == "__main__":
    report = evaluate_rag()
    print(json.dumps(report, indent=2, ensure_ascii=False))
