"""Entrenamiento LoRA (PEFT + TRL SFTTrainer) para Baymax + Notas Clínicas SOAP en NVIDIA DGX Spark.

Ejecución recomendada dentro del contenedor oficial NVIDIA NGC PyTorch (ARM64 + Blackwell):

    docker run --gpus all -it --rm --ipc=host \
      -v "$HOME/models:/models" \
      -v "$HOME/projects/baymax-clinical-spark:/workspace" \
      -w /workspace \
      nvcr.io/nvidia/pytorch:26.10-py3 bash -c \
      "pip install --no-cache-dir transformers datasets accelerate peft trl tensorboard && python3 training/scripts/train_lora.py"
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main() -> None:
    # Proteger la memoria unificada de 128 GB del DGX Spark para no congelar el sistema operativo
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.80)

    model_path = os.getenv("BASE_MODEL_PATH", "/models/hf-base/Qwen3-4B-Instruct-2507")
    train_file = os.getenv("LORA_TRAIN_FILE", "/workspace/training/data/baymax_soap_train.jsonl")
    val_file = os.getenv("LORA_VAL_FILE", "/workspace/training/data/baymax_soap_val.jsonl")
    output_dir = os.getenv("LORA_OUTPUT_DIR", "/workspace/training/outputs/baymax-qwen3-4b-lora")
    epochs = int(os.getenv("LORA_EPOCHS", "3"))
    lr = float(os.getenv("LORA_LR", "1.5e-4"))

    print(f"[train_lora] Modelo base: {model_path}")
    print(f"[train_lora] Train: {train_file} | Val: {val_file}")
    print(f"[train_lora] CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[train_lora] GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # BF16 nativo en GPU Blackwell GB10 (Qwen3-4B cabe holgadamente en los 128 GB sin QLoRA)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    dataset = load_dataset(
        "json",
        data_files={"train": train_file, "validation": val_file},
    )

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,  # Batch efectivo = 16
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=3072,
        bf16=True,
        optim="adamw_torch_fused",
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=20,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="tensorboard",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    t0 = time.time()
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    elapsed_sec = round(time.time() - t0, 1)

    final_dir = Path(output_dir) / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "base_model": model_path,
        "epochs": epochs,
        "learning_rate": lr,
        "lora_r": 16,
        "lora_alpha": 32,
        "train_samples": len(dataset["train"]),
        "val_samples": len(dataset["validation"]),
        "train_loss": train_result.training_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "elapsed_seconds": elapsed_sec,
        "final_adapter_dir": str(final_dir),
    }
    summary_path = Path(output_dir) / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[train_lora] COMPLETADO en {elapsed_sec}s.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
