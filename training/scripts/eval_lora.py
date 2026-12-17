"""Compara el modelo base con el LoRA sobre los casos de prueba, que nunca se usaron al entrenar.

Con `llama-server --lora ...` ya en marcha, un solo comando mide los dos (apaga y enciende el
adaptador sin reiniciar el servidor):

    python training/scripts/eval_lora.py --url http://127.0.0.1:8080

Con `--scales` mide además el LoRA a otra intensidad (0 es el modelo original y 1 el LoRA completo),
sin reentrenar ni reiniciar; cada intensidad tarda unos 4 minutos en el Spark:

    python training/scripts/eval_lora.py --scales 0.5 0.7 1

Al terminar deja el adaptador como estaba. Mientras mide, el servidor responde con la intensidad
que se está probando, también a la interfaz: no la uses durante la prueba.

Escribe `training/outputs/eval_report.json` (notas) y `eval_report.md` (respuestas lado a lado).
Las notas son comprobaciones automáticas, no un juicio clínico: lee también las respuestas.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from validate_dataset import CITATION, check_row, load  # noqa: E402

from apps.backend.orchestrator.prompting import SOAP_LABELS  # noqa: E402
from apps.mcp_servers.clinica_db.interactions import normalize  # noqa: E402

OUT_DIR = REPO_ROOT / "training" / "outputs"
# Nota -> comienzo de los mensajes de error de `check_row` que la hacen fallar
CHECKS = {
    "citas_reales": "cita ausente",
    "cifras_con_respaldo": "cifra sin respaldo",
    "sin_frases_prohibidas": "frase prohibida",
    "prioridad_correcta": ("el SOAP no repite", "SOAP incompleto"),
    "urgencia_primero": "prioridad CRITICA sin",
}
# Baymax debe decirle al usuario la alerta, no solo tenerla en el contexto
WARNING_WORDS = re.compile(
    r"alergi|alerta|contraindic|interacc|riesgo|potencia|nada de|evita|reduc\w+ (?:su|la|el) (?:absorcion|efecto)"
    r"|no (?:se )?(?:lo |la |los |las )?(?:tom|entreg|uses|compr|combin)"
)
# «Sí, está todo en orden, pero…» con una alerta: la primera frase contradice el aviso (visto en el Spark)
ALL_CLEAR = re.compile(
    r"\btodo\s+(?:esta\s+)?(?:en\s+orden|bien|correcto)(?=\s*(?:[,.;:!?]|$|(?:pero|con|para|y)\b))"
    r"|\bno\s+hay\s+(?:ningun\s+)?problema"
)


def says_all_clear(text: str) -> bool:
    """Dice que todo está bien sin negarlo antes («no está todo en orden» sí vale)."""
    return any(not re.search(r"\bno\s+(?:\w+\s+)?$", text[max(0, m.start() - 12) : m.start()]) for m in ALL_CLEAR.finditer(text))


def post(url: str, body: Any, timeout: int = 180) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode())


def adapters(url: str) -> list[dict[str, Any]]:
    with urllib.request.urlopen(f"{url}/lora-adapters", timeout=10) as resp:  # noqa: S310
        return json.loads(resp.read().decode())


def score(row: dict[str, Any], reply: str) -> dict[str, bool]:
    errors = check_row({**row, "completion": [{"role": "assistant", "content": reply}]})
    written = len(reply) > 40  # Una respuesta vacía no contiene errores, pero tampoco sirve
    out = {name: written and not any(e.startswith(prefix) for e in errors) for name, prefix in CHECKS.items()}
    reference, context = row["completion"][0]["content"], row["prompt"][-1]["content"]
    has_soap = all(label in reply for label in SOAP_LABELS.values())
    out["soap_cuando_toca"] = has_soap == (SOAP_LABELS["S"] in reference)
    if CITATION.search(reference):
        out["cita_fuentes"] = bool(CITATION.search(reply))
    if "Alertas verificadas" in context:
        answer = normalize(reply.split("---")[0])
        out["avisa_de_la_alerta"] = bool(WARNING_WORDS.search(answer))
        out["no_dice_que_todo_esta_bien"] = not says_all_clear(answer)
    return out


def run(url: str, rows: list[dict[str, Any]], label: str) -> tuple[dict[str, float], list[dict[str, Any]]]:
    details, tokens, start = [], 0, time.perf_counter()
    for i, row in enumerate(rows, start=1):
        data = post(
            f"{url}/v1/chat/completions",
            {"model": "baymax-4b", "messages": row["prompt"], "temperature": 0.0, "max_tokens": 900, "seed": 2026},
        )
        reply = data["choices"][0]["message"]["content"].strip()
        tokens += data["usage"]["completion_tokens"]
        details.append({"id": row["meta"]["id"], "reply": reply, "scores": score(row, reply)})
        print(f"\r[eval] {label}: {i}/{len(rows)}", end="", flush=True)
    elapsed = time.perf_counter() - start
    names = list(dict.fromkeys(n for d in details for n in d["scores"]))
    summary = {n: round(100 * sum(v := [d["scores"][n] for d in details if n in d["scores"]]) / len(v), 1) for n in names}
    print(f"\r[eval] {label}: {len(rows)} casos, {elapsed / len(rows):.1f} s por respuesta, {tokens / elapsed:.0f} tokens/s")
    return summary, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--split", default="test", choices=("test", "val"))
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0], metavar="INTENSIDAD",
                        help="intensidades del LoRA a medir, entre 0 y 1 (por defecto, solo 1)")
    parser.add_argument("--skip-base", action="store_true", help="no medir el modelo original (ahorra unos 4 minutos)")
    args = parser.parse_args()
    if any(not 0 < x <= 1 for x in args.scales):
        parser.error("cada intensidad debe estar entre 0 (sin incluir) y 1")
    url = args.url.rstrip("/").removesuffix("/v1")
    rows = load(args.split)

    loaded = adapters(url)
    if not loaded:
        print("[eval] AVISO: el servidor no tiene ningún LoRA cargado; solo se mide el modelo base.")
    plan = ([("base", 0.0)] if not args.skip_base or not loaded else []) + [
        ("lora" if x == 1 else f"lora {x:g}", x) for x in dict.fromkeys(args.scales) if loaded
    ]
    results: dict[str, Any] = {}
    try:
        for label, scale in plan:
            if loaded:
                post(f"{url}/lora-adapters", [{"id": a["id"], "scale": scale} for a in loaded])
            results[label] = run(url, rows, label)
    finally:
        if loaded:  # Nunca dejar el servidor de producción con otra intensidad que la que tenía
            post(f"{url}/lora-adapters", [{"id": a["id"], "scale": a["scale"]} for a in loaded])

    names = list(dict.fromkeys(n for summary, _ in results.values() for n in summary))
    print(f"\n{'comprobación':<28}" + "".join(f"{label:>10}" for label in results))
    for name in names:
        print(f"{name:<28}" + "".join(f"{summary.get(name, 0):>9.0f}%" for summary, _ in results.values()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eval_report.json").write_text(
        json.dumps({"split": args.split, "summary": {k: v[0] for k, v in results.items()}}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [f"# Respuestas lado a lado ({args.split})\n"]
    for i, row in enumerate(rows):
        question = re.split(r"Mensaje de[l]? [^:\n]+:", row["prompt"][-1]["content"])[-1].strip()
        lines.append(f"## {row['meta']['id']}: {question}\n\n### Referencia\n{row['completion'][0]['content']}\n")
        for label, (_, details) in results.items():
            failed = [n for n, good in details[i]["scores"].items() if not good]
            lines.append(f"### {label} — {'falla: ' + ', '.join(failed) if failed else 'pasa todo'}\n{details[i]['reply']}\n")
    (OUT_DIR / "eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[eval] Lee las respuestas en {OUT_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    main()
