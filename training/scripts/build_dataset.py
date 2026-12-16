"""Construye el dataset del LoRA con evidencia REAL del RAG y el mismo prompt de producción.

Cada caso de `training/cases/*.yaml` trae el mensaje y una respuesta escrita a mano. El contexto
(perfil, alertas, prioridad, evidencia) lo arma `assemble_turn`, igual que en producción.

    # 1. Congela la evidencia recuperada (necesita Qdrant y los modelos del RAG)
    python training/scripts/build_dataset.py --evidence
    # 2. Genera train/val/test a partir de la evidencia congelada (no necesita GPU)
    python training/scripts/build_dataset.py

En las respuestas, `{warfarina 4.5}` se sustituye por la cita exacta del fragmento recuperado cuyo
título contiene esas palabras. Si ese fragmento no está en el contexto, el programa falla.
Formato de salida: prompt/completion, para que la pérdida se calcule solo sobre la respuesta.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.backend.orchestrator.context import assemble_turn  # noqa: E402
from apps.backend.orchestrator.prompting import (  # noqa: E402
    BAYMAX_SYSTEM_PROMPT,
    build_user_content,
    format_lab_items,
    format_soap,
)
from apps.backend.orchestrator.triage import SemanticRedFlagDetector  # noqa: E402
from apps.backend.vision.lab_analyzer import DeterministicLabAnalyzer  # noqa: E402
from apps.backend.vision.schemas import LabAnalyteInput  # noqa: E402
from apps.mcp_servers.clinica_db.interactions import normalize  # noqa: E402

CASES_DIR = REPO_ROOT / "training" / "cases"
DATA_DIR = REPO_ROOT / "training" / "data"
EVIDENCE_FILE = CASES_DIR / "evidence.json"
ROLES = {"p": "patient", "e": "nurse", "r": "reception"}


def load_profiles() -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load((CASES_DIR / "patients.yaml").read_text(encoding="utf-8"))
    out = {}
    for key, r in raw.items():
        out[key] = {
            "profile": {
                "full_name": r["n"], "sex": r["s"], "age": r["e"], "bmi": r["i"][0], "bmi_category": r["i"][1],
                "allergies": r["al"], "chronic_conditions": r["c"], "active_meds": r["m"],
            },
            "history": [{"visit_date": str(r["h"][0]), "specialty": r["h"][1], "diagnosis_summary": r["h"][2]}] if r["h"] else [],
        }
    return out


def load_cases() -> list[dict[str, Any]]:
    """Une `msgs_*.yaml` (qué pregunta quién) con `resp_*.yaml` (respuesta escrita a mano)."""
    cases: dict[str, dict[str, Any]] = {}
    for path in sorted(CASES_DIR.glob("msgs_*.yaml")):
        for cid, row in yaml.safe_load(path.read_text(encoding="utf-8")).items():
            if cid in cases:
                raise SystemExit(f"Caso repetido: {cid} en {path.name}")
            cases[cid] = {"id": cid, **row}
    for path in sorted(CASES_DIR.glob("resp_*.yaml")):
        for cid, row in yaml.safe_load(path.read_text(encoding="utf-8")).items():
            if cid not in cases:
                raise SystemExit(f"Respuesta sin caso: {cid} en {path.name}")
            cases[cid].update(row)
    return list(cases.values())


def build_vision(case: dict[str, Any], sex: str) -> dict[str, Any] | None:
    if labs := case.get("lab"):
        analyzer = DeterministicLabAnalyzer()
        items = [
            LabAnalyteInput(analyte=k, value=float(v), unit=analyzer.analytes[analyzer.resolve_canonical_key(k)]["unit"])
            for k, v in labs.items()
        ]
        return {"study_type": "lab_sheet", "structured_data": {"evaluation": analyzer.evaluate_panel(items, patient_sex=sex)}}
    if rx := case.get("rx"):
        meds = [dict(zip(("name", "dose", "frequency", "duration"), m.split("|"))) for m in rx["m"]]
        return {
            "study_type": "recipe_ocr",
            "structured_data": {"doctor_name": rx.get("dr", "médico no legible"), "date": rx.get("f", "2026-12-14"), "medications": meds},
        }
    if lb := case.get("label"):
        return {
            "study_type": "pill_or_label",
            "structured_data": {
                "detected_text": lb[0], "active_ingredient": lb[1], "strength": lb[2], "confidence": lb[3],
                "needs_clearer_box_photo": lb[3] < 0.7,
            },
        }
    return None


def freeze_evidence(only_missing: bool) -> None:
    from apps.backend.rag.retriever import ClinicalHybridRetriever
    from apps.mcp_servers.clinica_db.seed_data import seed_database
    from apps.mcp_servers.clinica_db.service import check_pharmacy_availability_impl

    retriever = ClinicalHybridRetriever()
    embed = retriever.embedding_function()
    semantic = SemanticRedFlagDetector(embed) if embed else None
    profiles = load_profiles()
    frozen = json.loads(EVIDENCE_FILE.read_text(encoding="utf-8")) if only_missing and EVIDENCE_FILE.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "clinica.db"
        seed_database(db, reset=True)
        for n, case in enumerate(load_cases(), start=1):
            if case["id"] in frozen:
                continue
            if n % 25 == 0:
                print(f"[evidence] {n} casos", flush=True)
            px = profiles[case["px"]]
            turn = assemble_turn(
                message=case["msg"],
                previous_message=case["prev"][0] if case.get("prev") else "",
                role=ROLES[case.get("role", "p")],
                profile=px["profile"],
                history=px["history"],
                vision=build_vision(case, px["profile"]["sex"]),
                retriever=retriever,
                semantic=semantic,
                pharmacy_lookup=lambda q: check_pharmacy_availability_impl(q, db_path=db),
            )
            if turn.rag and turn.rag.mode not in ("hybrid_qdrant_rerank", "small_talk"):
                raise SystemExit("La evidencia debe congelarse en modo híbrido: arranca Qdrant y revisa los modelos.")
            frozen[case["id"]] = {
                "user": build_user_content(turn.prompt),
                "priority": turn.prompt.priority,
                "citations": [c.citation for c in turn.prompt.chunks],
                "chunk_keys": [c.chunk_key for c in turn.prompt.chunks],
                "max_score": turn.rag.max_score if turn.rag else 0.0,
            }
    EVIDENCE_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"[evidence] {len(frozen)} casos congelados en {EVIDENCE_FILE.relative_to(REPO_ROOT)}")


def objective_line(case: dict[str, Any], px: dict[str, Any], vision: dict[str, Any] | None) -> str:
    """La O se deriva de datos estructurados: el modelo aprende a copiarlos, no a inventarlos."""
    p = px["profile"]
    bits = []
    if case.get("o"):
        bits.append(str(case["o"]).rstrip("."))
    if vision and vision["study_type"] == "lab_sheet":
        bits.append(format_lab_items(vision["structured_data"]["evaluation"]))
    bits.append("Medicación activa: " + (", ".join(p["active_meds"]) or "ninguna registrada"))
    bits.append("Alergias: " + (", ".join(p["allergies"]) or "ninguna registrada"))
    return ". ".join(bits) + "."


def render(case: dict[str, Any], px: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, str]]:
    def cite(text: str) -> str:
        def sub(m: re.Match[str]) -> str:
            words = normalize(m.group(1)).split()
            for citation in ev["citations"]:
                if all(w in normalize(citation) for w in words):
                    return citation
            raise SystemExit(f"{case['id']}: la cita {{{m.group(1)}}} no está en la evidencia {ev['citations']}")

        return re.sub(r"\{([^{}]+)\}", sub, text.strip())

    reply = cite(case["r"])
    if case.get("s"):
        assessment = f"Prioridad {ev['priority']}. {case['a'].strip()}"
        vision = build_vision(case, px["profile"]["sex"])
        reply += "\n\n" + format_soap(case["s"].strip(), objective_line(case, px, vision), cite(assessment), cite(case["p"]))
    return [{"role": "assistant", "content": reply}]


def build_rows() -> list[dict[str, Any]]:
    profiles = load_profiles()
    evidence = json.loads(EVIDENCE_FILE.read_text(encoding="utf-8"))
    rows = []
    for case in load_cases():
        if not case.get("r"):
            continue
        ev = evidence[case["id"]]
        prompt = [{"role": "system", "content": BAYMAX_SYSTEM_PROMPT}]
        if case.get("prev"):
            prompt += [{"role": "user", "content": case["prev"][0]}, {"role": "assistant", "content": case["prev"][1]}]
        prompt.append({"role": "user", "content": ev["user"]})
        rows.append(
            {
                "prompt": prompt,
                "completion": render(case, profiles[case["px"]], ev),
                "meta": {"id": case["id"], "family": case.get("fam") or case["id"], "split": case.get("split", "train")},
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", action="store_true", help="Recupera y congela la evidencia con el RAG híbrido")
    parser.add_argument("--only-missing", action="store_true", help="Con --evidence: solo casos nuevos")
    args = parser.parse_args()
    if args.evidence:
        freeze_evidence(args.only_missing)
        return
    rows = build_rows()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["meta"]["split"] == split]
        path = DATA_DIR / f"baymax_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8", newline="\n")
        print(f"[build] {split}: {len(part)} ejemplos -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
