"""Entrena el LoRA de Baymax (PEFT + TRL). En el Spark se lanza con `training/scripts/train_on_spark.sh`.

    python training/scripts/train_lora.py --check        # solo revisa la GPU (30 segundos)
    python training/scripts/train_lora.py --speed-test   # 12 pasos: mide y estima el tiempo total
    python training/scripts/train_lora.py                # entrenamiento completo

Qué lo hace rápido frente a la versión anterior:
- Sin recálculo de activaciones (gradient checkpointing): recalculaba cada capa para ahorrar una memoria que aquí sobra.
- Ejemplos de longitud parecida en el mismo lote: menos relleno.
- Pesos leídos de una vez (`disable_mmap`): el mapeo en memoria es lo que hacía lenta la carga.
- La pérdida se calcula solo sobre la respuesta: hacen falta menos épocas.
- Parada temprana: si la validación deja de mejorar, termina.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Todo local: transformers 5 descargaría núcleos acelerados de internet al cargar el modelo
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch  # noqa: E402
import transformers  # noqa: E402
import trl  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LOW_POWER_HELP = """
  La GPU parece atascada en bajo consumo: el entrenamiento tardaría varias veces más.
  Apaga el Spark, desconecta el cable de corriente unos minutos, vuelve a conectarlo y enciéndelo.
  Usa su cargador original, directo al enchufe. Luego repite `--check`.
  Para continuar de todos modos: --ignore-checks"""


def nvidia_smi(fields: str) -> dict[str, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return {}
    return dict(zip(fields.split(","), (v.strip() for v in out.split(",")), strict=False))


def free_memory_gb() -> tuple[float, float]:
    """Memoria libre y total. En el Spark CPU y GPU la comparten, y CUDA cuenta la caché de disco como ocupada."""
    free, total = (x / 1024**3 for x in torch.cuda.mem_get_info())
    if getattr(torch.cuda.get_device_properties(0), "is_integrated", False):
        try:
            lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
            available = next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable"))
            free = max(free, available / 1024**2)
        except (OSError, StopIteration, ValueError):
            pass
    return free, total


def check_gpu(min_free_gb: float) -> bool:
    """Detecta en segundos lo que haría lento el entrenamiento: bajo consumo o memoria ocupada."""
    if not torch.cuda.is_available():
        print("[check] ERROR: PyTorch no ve la GPU. ¿Arrancaste el contenedor con --gpus all?")
        return False
    ok = True
    free, total = free_memory_gb()
    print(f"[check] GPU: {torch.cuda.get_device_name(0)} | memoria libre {free:.0f} de {total:.0f} GB")
    if free < min_free_gb:
        print(f"[check] AVISO: hay menos de {min_free_gb:.0f} GB libres. Cierra llama-server, el backend y otros modelos.")
        ok = False

    n = 4096
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        a @ a
    torch.cuda.synchronize()
    start, rounds, clocks, last_sample = time.perf_counter(), 0, [], 0.0
    while time.perf_counter() - start < 4:
        for _ in range(20):
            a @ a
        if time.perf_counter() - last_sample > 1:  # Con la GPU aún ocupada: en reposo el reloj siempre baja
            last_sample = time.perf_counter()
            clocks.append(nvidia_smi("clocks.sm,power.draw,temperature.gpu"))
        torch.cuda.synchronize()
        rounds += 20
    tflops = 2 * n**3 * rounds / (time.perf_counter() - start) / 1e12
    del a
    torch.cuda.empty_cache()
    last = next((c for c in reversed(clocks) if c), {})
    print(f"[check] Cálculo sostenido: {tflops:.1f} TFLOPS bf16 | reloj {last.get('clocks.sm', '?')} MHz | "
          f"consumo {last.get('power.draw', '?')} W | {last.get('temperature.gpu', '?')} °C")
    try:
        low_clock = float(last["clocks.sm"]) < 1200
    except (KeyError, ValueError):
        low_clock = False
    if low_clock:
        print("[check] AVISO:" + LOW_POWER_HELP)
        ok = False
    print("[check] " + ("OK" if ok else "Hay avisos: resuélvelos antes de entrenar."))
    return ok


class SpeedCallback(TrainerCallback):
    """Tras unos pasos dice cuánto va a tardar de verdad, en vez de adivinarlo."""

    def __init__(self, tokens_per_step: float, warmup: int = 3, measure: int = 7) -> None:
        self.tokens_per_step, self.warmup, self.last = tokens_per_step, warmup, warmup + measure
        self.seconds_per_step = 0.0

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step not in (self.warmup, self.last):
            return
        torch.cuda.synchronize()
        if state.global_step == self.warmup:
            self._start = time.perf_counter()
            return
        self.seconds_per_step = (time.perf_counter() - self._start) / (self.last - self.warmup)
        full_steps = getattr(self, "full_steps", state.max_steps)
        minutes = (full_steps - state.global_step) * self.seconds_per_step / 60
        print(f"\n[velocidad] {self.seconds_per_step:.2f} s/paso, {self.tokens_per_step / self.seconds_per_step:,.0f} tokens/s. "
              f"Entrenamiento completo ({full_steps} pasos): unos {minutes:.0f} min más la validación.\n", flush=True)


def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main() -> None:
    env = os.environ.get
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=env("BASE_MODEL_PATH", "/models/hf-base/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--train", default=env("LORA_TRAIN_FILE", str(REPO_ROOT / "training/data/baymax_train.jsonl")))
    parser.add_argument("--val", default=env("LORA_VAL_FILE", str(REPO_ROOT / "training/data/baymax_val.jsonl")))
    parser.add_argument("--out", default=env("LORA_OUTPUT_DIR", str(REPO_ROOT / "training/outputs/baymax-lora")))
    parser.add_argument("--epochs", type=float, default=float(env("LORA_EPOCHS", "3")))
    parser.add_argument("--lr", type=float, default=float(env("LORA_LR", "1.5e-4")))
    parser.add_argument("--batch", type=int, default=int(env("LORA_BATCH", "2")))
    parser.add_argument("--accumulate", type=int, default=int(env("LORA_ACCUMULATE", "4")))
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--max-steps", type=int, default=-1, help="Corta antes; útil para ensayos")
    parser.add_argument("--min-free-gb", type=float, default=50.0)
    parser.add_argument("--checkpointing", action="store_true", help="Menos memoria a cambio de ~30% más de tiempo")
    parser.add_argument("--check", action="store_true", help="Solo revisa la GPU")
    parser.add_argument("--speed-test", action="store_true", help="12 pasos, estima el tiempo total y no guarda nada")
    parser.add_argument("--ignore-checks", action="store_true")
    args = parser.parse_args()

    healthy = check_gpu(args.min_free_gb)
    if args.check:
        sys.exit(0 if healthy else 1)
    if not healthy and not (args.ignore_checks and torch.cuda.is_available()):
        sys.exit("[train] Detenido por los avisos anteriores. Con --ignore-checks se continúa igualmente.")

    torch.cuda.set_per_process_memory_fraction(0.85)  # En memoria unificada, deja aire al sistema operativo
    torch.backends.cuda.matmul.allow_tf32 = True

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", disable_mmap=True
    )
    model.config.use_cache = False
    print(f"[train] Modelo cargado en {time.perf_counter() - t_load:.0f} s: {args.base}")

    dataset = load_dataset("json", data_files={"train": args.train, "validation": args.val})
    dataset = dataset.remove_columns([c for c in dataset["train"].column_names if c not in ("prompt", "completion")])
    sizes = [
        len(tokenizer(tokenizer.apply_chat_template(r["prompt"] + r["completion"], tokenize=False))["input_ids"])
        for r in dataset["train"]
    ]
    if max(sizes) > args.max_length:
        sys.exit(f"[train] Hay un ejemplo de {max(sizes)} tokens y el límite es {args.max_length}: se cortaría la respuesta.")
    steps_per_epoch = max(1, -(-len(sizes) // (args.batch * args.accumulate)))
    total_steps = args.max_steps if args.max_steps > 0 else round(steps_per_epoch * args.epochs)
    eval_steps = max(1, steps_per_epoch // 2)
    print(f"[train] {len(sizes)} ejemplos, {sum(sizes):,} tokens por época, {total_steps} pasos previstos")

    speed = SpeedCallback(tokens_per_step=sum(sizes) / steps_per_epoch)
    speed.full_steps = total_steps
    training = not args.speed_test
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if training else 12,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accumulate,
        activation_checkpointing=args.checkpointing,
        train_sampling_strategy="group_by_length",
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, total_steps // 15),
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        bf16=True,
        optim="adamw_torch_fused",
        logging_steps=5,
        eval_strategy="steps" if training else "no",
        eval_steps=eval_steps,
        save_strategy="steps" if training else "no",
        save_steps=eval_steps,
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=training,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=2026,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=TARGET_MODULES
        ),
        processing_class=tokenizer,
        callbacks=[speed, *([EarlyStoppingCallback(early_stopping_patience=2)] if training else [])],
    )

    start = time.perf_counter()
    try:
        initial = trainer.evaluate()["eval_loss"] if training else None
        result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        hint = f"--batch {args.batch // 2} --accumulate {args.accumulate * 2}" if args.batch > 1 else "--checkpointing"
        sys.exit(f"[train] Sin memoria. Cierra otros modelos o repite con {hint}")
    minutes = (time.perf_counter() - start) / 60
    if not training:
        print("[train] Prueba de velocidad terminada; no se guardó ningún modelo.")
        return

    final_dir = Path(args.out) / "final_adapter"
    trainer.save_model(str(final_dir))  # Con load_best_model_at_end, es el mejor punto, no el último
    tokenizer.save_pretrained(str(final_dir))
    history = [{"step": h["step"], "eval_loss": round(h["eval_loss"], 4)} for h in trainer.state.log_history if "eval_loss" in h]
    summary = {
        "base_model": args.base,
        "train_file": Path(args.train).name,
        "train_sha256": file_hash(args.train),
        "train_samples": len(dataset["train"]),
        "val_samples": len(dataset["validation"]),
        "epochs_requested": args.epochs,
        "steps_done": trainer.state.global_step,
        "learning_rate": args.lr,
        "batch": f"{args.batch}x{args.accumulate}",
        "train_loss": round(result.training_loss, 4),
        "eval_loss_before": round(initial, 4),
        "eval_loss_best": round(min(h["eval_loss"] for h in history), 4),
        "eval_history": history,
        "minutes": round(minutes, 1),
        "seconds_per_step": round(speed.seconds_per_step, 2),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 1),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__},
    }
    (Path(args.out) / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[train] Listo en {minutes:.1f} min. Adaptador: {final_dir}")


if __name__ == "__main__":
    main()
