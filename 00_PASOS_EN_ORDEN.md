# Pasos en orden para entrenar y probar en el DGX Spark

Lista corta para el día de entrenamiento. Cada comando se ejecuta desde la carpeta del proyecto, en este orden. El porqué de cada paso y qué hacer si algo falla está en [GUIA_SPARK.md](GUIA_SPARK.md). Lo que cambió y por qué está en [BITACORA_CAMBIOS.md](BITACORA_CAMBIOS.md).

Tiempo total aproximado: 1,5 horas, de las que unos 20 minutos son de entrenamiento.

## 1. Traer el código (5 min)

```bash
cd ~/projects/baymax-clinical-spark
git status --short
```

Si aparecen los archivos de la práctica del 16 de diciembre (`train_lora_spark.py`, `run_lora.sh`, `*_clean.jsonl`), guárdalos antes en una rama local. Esa rama no se sube y esos archivos no se usan para entrenar:

```bash
sudo chown -R "$USER": training logs
git switch -c respaldo-16dic
git add -A && git commit -m "Respaldo de la práctica del 16 de diciembre"
```

Trae la rama y comprueba que no falte nada:

```bash
git fetch origin
git checkout feat/rag-dataset-v2
git pull
ls 00_PASOS_EN_ORDEN.md       # si existe este archivo, tienes la versión correcta
uv pip install "streamlit>=1.50" "scikit-learn>=1.5" "pyyaml>=6"
./infra/scripts/00_check_spark.sh
```

Cada «[FALTA]» trae el comando que lo arregla. Repite `00_check_spark.sh` hasta que diga «Todo listo».

## 2. Comprobar que el sistema arranca (5 min)

```bash
./infra/scripts/03_start_llm_stack.sh
./infra/scripts/04_start_app.sh
```

Abre http://localhost:8501, entra como **Enfermería** y mira **Estado del sistema**. La primera vez indexa las guías médicas, y eso tarda 1-2 minutos.

## 3. Decidir qué hacer con DeBERTa (1 min)

DeBERTa **no es necesario**: sin él, Baymax usa solo las reglas, que bloquean todos los ataques de las pruebas y ninguna consulta normal. Pero si está descargado en el Spark se activa solo, y nunca se probó en español. Mídelo:

```bash
uv run --no-sync python scripts/check_injection_guard.py
```

Si te da una línea para el `.env`, añádela y ejecuta `./infra/scripts/04_start_app.sh`. Si prefieres apagarlo y usar solo las reglas:

```bash
echo "INJECTION_MODEL_PATH=none" >> .env
./infra/scripts/04_start_app.sh
```

## 4. Liberar la GPU y comprobarla

```bash
for s in llm-baymax vlm-qwen baymax-api; do tmux kill-session -t $s; done
./training/scripts/train_on_spark.sh --check
```

La primera vez construye la imagen de entrenamiento: necesita internet y tarda un rato. Si avisa de **bajo consumo**, apaga el Spark, desconéctalo unos minutos y repite.

## 5. Entrenar (unos 20 min)

Medido en el Spark el 17 de diciembre: 17 minutos para las 3 épocas, a unos 950 tokens por segundo (12 s por paso). `--speed-test` da la cifra en 2-3 minutos: solo mide la velocidad, no entrena ni guarda nada. El entrenamiento de verdad se detiene antes si el modelo deja de mejorar.

```bash
./training/scripts/train_on_spark.sh --speed-test     # dice cuánto tardará
tmux new -s entrenar
./training/scripts/train_on_spark.sh
```

- Para salir de tmux sin cortar el entrenamiento: **Ctrl+B** y luego **D**. Para volver: `tmux attach -t entrenar`.
- Cuando acaba muestra «Listo» y la ruta del adaptador.

| Si ocurre | Haz esto |
|---|---|
| «archivos de otro usuario» o `Permission denied` | `sudo chown -R "$USER": training/outputs logs` y repite |
| Menos de 50 GB libres en la GPU | Cierra otros modelos (`tmux ls`) y repite |
| Falta memoria | `./training/scripts/train_on_spark.sh --batch 1 --accumulate 8` |

**Si tarda mucho:**

| Si ocurre | Haz esto |
|---|---|
| `--speed-test` calcula bastante más de 20 min | Mira `nvidia-smi`. Si hay modelos de otros grupos, la GPU se comparte: pide que los cierren o entrena cuando esté libre. Si avisa de bajo consumo, apaga el Spark, desconéctalo unos minutos y repite |
| Va a la velocidad normal, pero no te da tiempo | `./training/scripts/train_on_spark.sh --epochs 2`: unos 12 min. Aprende algo menos, pero sirve |
| Hay que cortarlo a medias | Pulsa Ctrl+C. Cada media época se guarda una copia en `training/outputs/baymax-lora/checkpoint-N`. Para saber cuál es la mejor: `grep -h best_model_checkpoint training/outputs/baymax-lora/checkpoint-*/trainer_state.json`; el número del final es su carpeta. Ponla en uso con `ADAPTER_DIR=training/outputs/baymax-lora/checkpoint-N ./infra/scripts/05_swap_lora.sh` |

No uses `--checkpointing` salvo que falte memoria: es un 30 % más lento. Si se corta, el entrenamiento no continúa donde se quedó: empieza de cero.

## 6. Poner el modelo nuevo y la visión real (5 min)

```bash
./infra/scripts/05_swap_lora.sh
./infra/scripts/03_start_llm_stack.sh vlm
sed -i 's/^VISION_MODE=.*/VISION_MODE=live/' .env
./infra/scripts/04_start_app.sh
```

En **Estado del sistema**, «Entrenamiento propio (LoRA)» debe decir *Activo*.

## 7. Medir y probar (20-30 min)

```bash
uv run --no-sync python training/scripts/eval_lora.py
uv run --no-sync python training/scripts/redteam_eval.py
uv run --no-sync python scripts/demo_mcp.py
```

- `eval_lora.py` compara el modelo base con el entrenado. Lee `training/outputs/eval_report.md`. Para probar el LoRA a menos intensidad, sin reentrenar: `eval_lora.py --scales 0.5 0.7 1` (unos 4 minutos por valor, sin usar la interfaz mientras tanto). Si un valor mejora, ponlo en `.env` como `LORA_SCALE=0.7` y reinicia con `./infra/scripts/03_start_llm_stack.sh llm`.
- `redteam_eval.py` lanza 39 ataques contra el sistema entero. Lee `training/outputs/redteam_report.md`.
- `demo_mcp.py` muestra los servidores MCP funcionando por el protocolo.

En la interfaz, prueba los mensajes de la tabla de la sección 7 de [GUIA_SPARK.md](GUIA_SPARK.md), las tres imágenes de `samples/` y alguna foto, de cerca y recta, de un examen **inventado**. Súbelas con el clip, sin elegir nada: Baymax debe decir «Leí la foto como…» con el tipo correcto. Si se equivoca, el botón «¿No es…?» deja elegirlo.

## 8. Cerrar

```bash
uv run --no-sync pytest tests -q
uv pip freeze > requirements.lock && git add requirements.lock && git commit -m "Versiones que funcionan en el Spark"
```

## Si algo sale mal

- **El modelo nuevo responde peor:** `./infra/scripts/05_swap_lora.sh --rollback` vuelve al anterior.
- **Las fotos dan problemas:** vuelve a las simuladas con `sed -i 's/^VISION_MODE=.*/VISION_MODE=mock/' .env` y `./infra/scripts/04_start_app.sh`.
- **Un puerto ocupado:** `tmux ls` muestra tus sesiones y `ss -ltnp | grep :8080` qué programa usa el puerto. Si es de otro grupo, pregunta antes de cerrarlo.
- **Cualquier otro error:** sección «Problemas» de [GUIA_SPARK.md](GUIA_SPARK.md) y los registros en `logs/`.
