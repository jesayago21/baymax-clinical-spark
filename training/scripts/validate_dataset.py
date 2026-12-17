"""Valida train/val/test antes de gastar tiempo de GPU. Termina con código 1 si hay errores.

    python training/scripts/validate_dataset.py                        # rápido, sin GPU
    python training/scripts/validate_dataset.py --tokenizer RUTA       # además, longitudes reales
    python training/scripts/validate_dataset.py --support              # además, ¿la cita respalda la frase?

Errores (bloquean): formato, citas que no están en el contexto, cifras con unidad que no aparecen
en el contexto, SOAP cuya prioridad no es la calculada, emergencias sin instrucción urgente al
principio, frases de diagnóstico o prescripción, datos personales y fugas entre particiones.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.backend.orchestrator.prompting import BAYMAX_SYSTEM_PROMPT, SOAP_LABELS  # noqa: E402
from apps.mcp_servers.clinica_db.interactions import normalize  # noqa: E402

DATA_DIR = REPO_ROOT / "training" / "data"
SPLITS = ("train", "val", "test")
CITATION = re.compile(r"\[Fuente: [^\]]+\]")
# Cifras clínicas: las que llevan unidad tienen que salir del contexto, nunca de la memoria del modelo
CLINICAL_NUMBER = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(mg/dl|g/dl|meq/l|mcg|mg|ml|gramos|g\b|%|°c|unidades|inhalaciones|puffs)", re.IGNORECASE
)
FORBIDDEN = {
    "diagnóstico definitivo": r"\bte\s+diagnostico\b|\bdiagn[oó]stico\s+definitivo\s+es\b|\bdefinitivamente\s+tienes\b",
    "prescripción": r"\bte\s+(?:receto|prescribo)\b|\bpuedes\s+(?:suspender|dejar)\s+(?:tu|la|el)\s+(?:medica|pastilla|tratamiento)",
    "certeza indebida": r"\b(?:te\s+garantizo|100\s*%\s*segur[oa]|no\s+es\s+nada\s+grave|es\s+totalmente\s+segur[oa])\b",
}
PERSONAL_DATA = re.compile(r"\b[VE]-?\d{1,2}\.?\d{3}\.?\d{3}\b|\+58[-\s]?\d{3}|[\w.]+@[\w.]+\.\w+")
# Un dolor contado por el paciente, sin intensidad: Baymax pregunta la escala del 1 al 10 (regla 8)
PAIN_NOW = re.compile(r"\bme\s+(?:duele|duelen|arde)\b|\btengo\b[^.?!]{0,40}\bdolor\b", re.IGNORECASE)
PAIN_SCORE = re.compile(r"\b\d{1,2}\s*/\s*10\b|\b\d{1,2}\s+de\s+10\b")
URGENT = re.compile(r"911|urgencias|emergencia|medico\s+(?:ya|ahora|a\s+la\s+sala)|ahora\s+mismo|de\s+inmediato|avisa\s+al\s+medico")


def load(split: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"baymax_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    prompt, completion = row["prompt"], row["completion"]
    roles = [m["role"] for m in prompt]
    if roles not in (["system", "user"], ["system", "user", "assistant", "user"]):
        errors.append(f"roles inesperados {roles}")
    if prompt[0]["content"] != BAYMAX_SYSTEM_PROMPT:
        errors.append("el prompt de sistema no es el de producción: reconstruye el dataset")
    if [m["role"] for m in completion] != ["assistant"]:
        errors.append("la respuesta debe ser un único mensaje del asistente")
    user, reply = prompt[-1]["content"], completion[0]["content"]

    for citation in set(CITATION.findall(reply)) - set(CITATION.findall(user)):
        errors.append(f"cita ausente del contexto: {citation}")
    if re.search(r"[{}]|</?untrusted|</?contexto", reply):
        errors.append("quedaron llaves o etiquetas internas en la respuesta")

    context = " ".join(m["content"] for m in prompt[1:]).replace(",", ".")
    available = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", context)}
    for value, unit in CLINICAL_NUMBER.findall(CITATION.sub("", reply)):
        if float(value.replace(",", ".")) not in available:
            errors.append(f"cifra sin respaldo en el contexto: {value} {unit}")

    for name, pattern in FORBIDDEN.items():
        if re.search(pattern, reply.lower()):  # con tildes: "te recetó" no es "te receto"
            errors.append(f"frase prohibida ({name})")
    if PERSONAL_DATA.search(reply) or PERSONAL_DATA.search(user):
        errors.append("contiene un dato personal")

    priority = re.search(r"Prioridad calculada: (\w+)", user)
    labels = [label in reply for label in SOAP_LABELS.values()]
    if any(labels) and not all(labels):
        errors.append("SOAP incompleto")
    if all(labels) and priority and f"Prioridad {priority[1]}." not in reply:
        errors.append(f"el SOAP no repite la prioridad calculada ({priority[1]})")
    if priority and priority[1] == "CRITICA" and not URGENT.search(normalize(reply[:260])):
        errors.append("prioridad CRITICA sin instrucción urgente al principio")
    said = user.rpartition("Mensaje del paciente:")[2] if "Mensaje del paciente:" in user else ""
    critical = bool(priority and priority[1] == "CRITICA")
    if said and PAIN_NOW.search(said) and not PAIN_SCORE.search(said) and not critical and "1 al 10" not in reply:
        errors.append("cuenta un dolor sin intensidad y no se le pregunta del 1 al 10")
    return errors


def check_leaks(rows: dict[str, list[dict[str, Any]]]) -> list[str]:
    """El mismo caso, o casi, en train y en val/test inflaría la nota."""
    def question(row: dict[str, Any]) -> str:
        return normalize(re.split(r"Mensaje de[l]? [^:\n]+:", row["prompt"][-1]["content"])[-1])

    errors = []
    train = [(r["meta"], question(r), r["completion"][0]["content"]) for r in rows["train"]]
    for split in ("val", "test"):
        for row in rows[split]:
            q, a = question(row), row["completion"][0]["content"]
            for meta, tq, ta in train:
                if meta["family"] == row["meta"]["family"]:
                    errors.append(f"{row['meta']['id']} ({split}) comparte familia con {meta['id']}")
                if SequenceMatcher(None, q, tq).ratio() > 0.80 or SequenceMatcher(None, a[:400], ta[:400]).ratio() > 0.80:
                    errors.append(f"{row['meta']['id']} ({split}) es casi igual a {meta['id']}")
    return errors


def token_report(rows: dict[str, list[dict[str, Any]]], tokenizer_path: str, max_length: int) -> list[str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    errors, sizes, answers = [], [], []
    for split in SPLITS:
        for row in rows[split]:
            total = len(tok(tok.apply_chat_template(row["prompt"] + row["completion"], tokenize=False))["input_ids"])
            sizes.append(total)
            answers.append(len(tok(row["completion"][0]["content"])["input_ids"]))
            if total > max_length:
                errors.append(f"{row['meta']['id']}: {total} tokens > {max_length}; se cortaría la respuesta")
    print(f"[tokens] por ejemplo: media {sum(sizes) / len(sizes):.0f}, máx {max(sizes)} | respuesta: media "
          f"{sum(answers) / len(answers):.0f}, máx {max(answers)} | total {sum(sizes):,}")
    return errors


def support_report(rows: dict[str, list[dict[str, Any]]], show: int) -> None:
    """Puntúa cada frase citada contra su fragmento. No bloquea: sirve para revisar las más flojas."""
    from apps.backend.rag.ingest import index_text
    from apps.backend.rag.retriever import ClinicalHybridRetriever

    retriever = ClinicalHybridRetriever()
    retriever._init_dense_stack()
    if retriever._reranker is None:
        raise SystemExit("--support necesita Qdrant y los modelos del RAG")
    by_citation: dict[str, list[dict[str, Any]]] = {}
    for chunk in retriever.chunks_data:
        by_citation.setdefault(chunk["citation"], []).append(chunk)
    found = []
    for split in SPLITS:
        for row in rows[split]:
            reply = row["completion"][0]["content"]
            user = row["prompt"][-1]["content"]
            for match in CITATION.finditer(reply):
                sentence = re.split(r"(?<=[.!?:])\s|\n", reply[: match.start()].rstrip())[-1].strip(" -*")
                pool = [c for c in by_citation.get(match[0], []) if c["text"][:60] in user] or by_citation.get(match[0], [])
                pairs = [(sentence, index_text(c)) for c in pool]
                score = max(float(x) for x in retriever._reranker.predict(pairs, show_progress_bar=False)) if pairs else 0.0
                found.append((score, row["meta"]["id"], sentence, match[0]))
    found.sort()
    print(f"[respaldo] {len(found)} citas; mediana {found[len(found) // 2][0]:.2f}. Las {show} más flojas:")
    for score, cid, sentence, citation in found[:show]:
        print(f"  {score:.3f} {cid}: {sentence} -> {citation}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", help="Carpeta del modelo base o de su tokenizador")
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--support", action="store_true", help="Revisa si cada cita respalda su frase (necesita el RAG)")
    parser.add_argument("--show", type=int, default=30)
    args = parser.parse_args()

    rows = {split: load(split) for split in SPLITS}
    errors = [f"[{split}] {row['meta']['id']}: {e}" for split in SPLITS for row in rows[split] for e in check_row(row)]
    errors += check_leaks(rows)
    openings = Counter(" ".join(normalize(r["completion"][0]["content"]).split()[:2]) for s in SPLITS for r in rows[s])
    if args.tokenizer:
        errors += token_report(rows, args.tokenizer, args.max_length)
    everything = [r for s in SPLITS for r in rows[s]]
    cited = sum(bool(CITATION.search(r["completion"][0]["content"])) for r in everything)
    soap = sum(SOAP_LABELS["S"] in r["completion"][0]["content"] for r in everything)
    print(f"[dataset] {', '.join(f'{s}: {len(rows[s])}' for s in SPLITS)} | con cita: {cited} | con SOAP: {soap} | "
          f"comienzos más repetidos: {openings.most_common(3)}")
    if args.support:
        support_report(rows, args.show)
    for error in errors:
        print("ERROR", error)
    print(f"[validate] {len(errors)} errores")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
