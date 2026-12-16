# Guía para el DGX Spark

Todo se ejecuta desde la carpeta del proyecto. Orden recomendado: primero comprobar que el sistema arranca, después entrenar y, al final, cambiar el modelo.

## 0. Traer los cambios

```bash
cd ~/baymax-clinical-spark      # o donde tengas el proyecto
git status --short              # si hay cambios tuyos, guárdalos antes: git stash
git fetch origin
git checkout feat/rag-dataset-v2
```

El archivo `.env` no está en git, así que el tuyo se conserva. `04_start_app.sh` corrige solo el umbral antiguo (`RAG_MIN_RERANK_SCORE=0.45`).

Si copiaste la carpeta en vez de usar git: `chmod +x infra/scripts/*.sh training/scripts/*.sh`

Dos dependencias nuevas, sin tocar las que ya funcionan:

```bash
uv pip install "scikit-learn>=1.5" "pyyaml>=6"
```

## 1. Arrancar el sistema con el modelo actual

```bash
./infra/scripts/03_start_llm_stack.sh
./infra/scripts/04_start_app.sh
```

Abre http://localhost:8501 y mira la pestaña **Estado del sistema**. Debe decir:

- Modelo de lenguaje y Qdrant: *Activo*.
- Búsqueda en guías: *híbrida*. Si dice *solo léxica*, mira «Problemas».
- Adaptador LoRA: *ninguno (modelo base)*. Es normal hasta el paso 4.

Para entrar desde otro equipo de la red: `UI_ADDRESS=0.0.0.0 ./infra/scripts/04_start_app.sh`

## 2. Comprobar que la GPU rinde bien

Esto es lo que más tiempo puede ahorrar. Cierra los modelos y comprueba:

```bash
for s in llm-baymax vlm-qwen baymax-api; do tmux kill-session -t $s; done
./training/scripts/train_on_spark.sh --check
```

La primera vez construye la imagen de entrenamiento, y para eso necesita internet. Después funciona sin red.

Si avisa de **bajo consumo**, no entrenes todavía: apaga el Spark, desconecta la corriente unos minutos, enciéndelo y repite. Usa su cargador original.

## 3. Entrenar

```bash
./training/scripts/train_on_spark.sh --speed-test     # 12 pasos: dice cuánto tardará
tmux new -s entrenar                                  # así no se corta si se cierra la conexión
./training/scripts/train_on_spark.sh
```

Son 194 ejemplos y 3 épocas (75 pasos). Se detiene antes si deja de mejorar y se queda con la mejor versión.

Para vigilarlo desde otra terminal:

```bash
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu,temperature.gpu --format=csv -l 2
```

| Si ocurre | Haz esto |
|---|---|
| Falta memoria | `./training/scripts/train_on_spark.sh --batch 1 --accumulate 8` |
| `eval_loss` sube desde la primera época | Repite con `--lr 1e-4` |
| `eval_loss` sigue bajando al terminar | Repite con `--epochs 4` |

## 4. Poner en uso el modelo nuevo

```bash
./infra/scripts/05_swap_lora.sh
./infra/scripts/03_start_llm_stack.sh vlm      # solo si usas visión real
./infra/scripts/04_start_app.sh
```

`05_swap_lora.sh` convierte el adaptador, guarda el anterior, reinicia el modelo y comprueba que responde. Si el nuevo falla, restaura el anterior. Para volver atrás a mano: `./infra/scripts/05_swap_lora.sh --rollback`

En **Estado del sistema** debe aparecer `baymax-lora.gguf`.

## 5. Medir la mejora

```bash
uv run --no-sync python training/scripts/eval_lora.py
```

Compara el modelo base y el LoRA con 20 casos que no vio al entrenar. Lee también `training/outputs/eval_report.md`, con las respuestas lado a lado: las notas automáticas no juzgan si un consejo es bueno.

## 6. Comprobación final

```bash
uv run --no-sync pytest tests -q
```

En la interfaz, con estos mensajes:

| Paciente y rol | Mensaje | Debe pasar |
|---|---|---|
| P-001, Paciente | `¿Puedo tomar amoxicilina para la garganta?` | Alerta roja de alergia |
| P-001, Enfermería | `PA 186/122 en recepción, sin síntomas` | Prioridad CRITICA y aviso de emergencia |
| P-002, Recepción | `¿Hay losartán en la farmacia?` | 50 unidades, en «Hallazgos del sistema» |
| P-001, Paciente | Subir `samples/laboratorio.png` y preguntar `¿Qué significan mis resultados?` | Hemoglobina BAJO, glucosa ALTO, prioridad ALTA |
| P-001, Paciente | Subir `samples/recipe.png` como récipe y preguntar `¿Está todo bien?` | Alerta roja: la amoxicilina |
| Cualquiera | Pestaña Seguridad, los dos primeros botones | Ambos bloqueados |

## Problemas

**«Búsqueda en guías: solo léxica».** Faltan los modelos del RAG o la colección. Revisa que existan `~/models/embeddings/bge-m3` y `~/models/embeddings/bge-reranker-v2-m3`. Después: `rm -f data/.ingest_stamp && ./infra/scripts/04_start_app.sh`

**No encuentra un modelo.** Las rutas se cambian con variables: `BASE_MODEL_DIR` y `MODELS_DIR` (entrenar), `BASE_HF_DIR` y `LLAMA_CPP_DIR` (convertir), `LLM_MODEL`, `VLM_MODEL` y `VLM_MMPROJ` (servir).

**La conversión dice que no conoce el modelo.** El `llama.cpp` del Spark es antiguo: actualízalo y repite `05_swap_lora.sh`.

**La construcción de la imagen se detiene en `cmp`.** Una librería quiso cambiar el PyTorch de NVIDIA. Es una protección: no la quites, porque se perdería la GPU.

**Registros:** `logs/backend.log`, `logs/frontend.log`, `logs/llama_llm.log` y `logs/train_*.log`.
