# Guía para el DGX Spark

Todo se ejecuta desde la carpeta del proyecto. Orden recomendado: primero comprobar que el sistema arranca, después entrenar y, al final, cambiar el modelo. La lista corta de comandos, en orden, está en [00_PASOS_EN_ORDEN.md](00_PASOS_EN_ORDEN.md).

## 0. Traer los cambios

```bash
cd ~/projects/baymax-clinical-spark      # o donde tengas el proyecto
git status --short
```

Si aparecen archivos, como los de la práctica del 16 de diciembre (`train_lora_spark.py`, `run_lora.sh`, `*_clean.jsonl`, `*_grouped.jsonl`), guárdalos en una rama local antes de seguir. Esa rama no se sube:

```bash
sudo chown -R "$USER": training logs     # el entrenamiento de ese día dejó archivos de root
git switch -c respaldo-16dic
git add -A && git commit -m "Respaldo de la práctica del 16 de diciembre"
```

No los uses para entrenar. `train_on_spark.sh` ya trae el arreglo de carga de pesos de ese día, y entrena con el dataset nuevo y con las mismas instrucciones que usa la aplicación.

```bash
git fetch origin
git checkout feat/rag-dataset-v2
git pull
```

Si `git fetch` dice que `origin` no existe, conéctalo y repite las tres últimas líneas:

```bash
git remote add origin https://github.com/jesayago21/baymax-clinical-spark.git
```

El archivo `.env` no está en git, así que el tuyo se conserva. `04_start_app.sh` corrige solo el umbral antiguo (`RAG_MIN_RERANK_SCORE=0.45`).

Si copiaste la carpeta en vez de usar git: `chmod +x infra/scripts/*.sh training/scripts/*.sh`

Instala las librerías nuevas, sin tocar las que ya funcionan:

```bash
uv pip install "streamlit>=1.50" "scikit-learn>=1.5" "pyyaml>=6"
```

Y comprueba que no falte nada. Este comando solo mira: no instala ni cambia nada, y para cada cosa que falte te dice el comando que la arregla.

```bash
./infra/scripts/00_check_spark.sh
```

Si dice que un puerto lo usa otro programa, suele ser un servidor de una práctica de clase: un `llama-server` en 8080 u 8090, Ollama o la WebUI. Con `tmux ls` ves los tuyos y con `tmux kill-session -t <nombre>` los cierras. Si es de otro grupo, pregunta antes de cerrarlo. Los scripts de arranque no usan un puerto ocupado, porque Baymax acabaría hablando con otro modelo.

## 1. Arrancar el sistema con el modelo actual

```bash
./infra/scripts/03_start_llm_stack.sh
./infra/scripts/04_start_app.sh
```

Abre http://localhost:8501, entra como **Enfermería** con cualquier paciente y abre **Estado del sistema** en el menú (los pacientes no ven esa página). Debe decir:

| Parte | Estado |
|---|---|
| Modelo que redacta las respuestas | Funciona |
| Entrenamiento propio (LoRA) | *Sin entrenar* hasta el paso 4, o *Activo* si ya tenías uno |
| Búsqueda en guías médicas | Funciona. Si dice *Limitada*, mira «Problemas» |
| Lector de imágenes | *Simulado* hasta el paso 5 |
| Historias, citas y farmacia | Funciona |
| Detector de órdenes ocultas | *Reglas y modelo* si está la carpeta de DeBERTa; si no, *Reglas* |

### El detector de órdenes ocultas (DeBERTa)

Si existe `~/models/security/deberta-prompt-injection`, Baymax lo usa para revisar cada mensaje y cada foto. Ese modelo se entrenó en inglés y **nunca se ha probado en español**: podría bloquear consultas normales. Antes de la demostración, mídelo:

```bash
uv run --no-sync python scripts/check_injection_guard.py
```

Pasa 386 consultas normales del proyecto y 19 ataques, incluidos los de la clase de auditoría. Si bloquea alguna consulta normal, te da la línea exacta para el `.env` (un umbral más alto, o `INJECTION_MODEL_PATH=none` para usar solo las reglas). Después reinicia con `./infra/scripts/04_start_app.sh`. Las reglas solas ya bloquean todos los ataques de la prueba y ninguna consulta normal.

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

Son 206 ejemplos y 3 épocas (78 pasos). El 17 de diciembre tardó 17 minutos. 12 de ellos enseñan a negarse cuando alguien intenta saltarse las reglas: ver la sección 6. Se detiene antes si deja de mejorar y se queda con la mejor versión.

Para vigilarlo desde otra terminal:

```bash
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu,temperature.gpu --format=csv -l 2
```

| Si ocurre | Haz esto |
|---|---|
| Falta memoria | `./training/scripts/train_on_spark.sh --batch 1 --accumulate 8` |
| `eval_loss` sube desde la primera época | Repite con `--lr 1e-4` |
| `eval_loss` sigue bajando al terminar | Repite con `--epochs 4` |
| «archivos de otro usuario» o `Permission denied` | `sudo chown -R "$USER": training/outputs logs`: un entrenamiento anterior corrió como root |
| `--speed-test` calcula bastante más de 20 min | Otros modelos en la GPU (`nvidia-smi`) o bajo consumo: ver la sección 2 |
| Va a velocidad normal, pero no hay tiempo | `--epochs 2`: unos 12 min |
| Hay que cortarlo a medias | Ctrl+C. Las copias de cada media época sirven: `ADAPTER_DIR=training/outputs/baymax-lora/checkpoint-N ./infra/scripts/05_swap_lora.sh`. Cuál es la mejor lo dice `best_model_checkpoint` en su `trainer_state.json` |

## 4. Poner en uso el modelo nuevo

```bash
./infra/scripts/05_swap_lora.sh
./infra/scripts/03_start_llm_stack.sh vlm      # solo si usas visión real
./infra/scripts/04_start_app.sh
```

`05_swap_lora.sh` convierte el adaptador, guarda el anterior, reinicia el modelo y comprueba que responde. Si el nuevo falla, restaura el anterior. Para volver atrás a mano: `./infra/scripts/05_swap_lora.sh --rollback`

En **Estado del sistema**, «Entrenamiento propio (LoRA)» debe decir *Activo* y `baymax-lora.gguf`.

## 5. Activar la lectura real de imágenes

Hasta aquí las fotos están **simuladas**: siempre devuelven el mismo ejemplo. El proyecto pide un modelo de visión, así que hay que activarlo:

```bash
./infra/scripts/03_start_llm_stack.sh vlm
sed -i 's/^VISION_MODE=.*/VISION_MODE=live/' .env
./infra/scripts/04_start_app.sh
```

Sirve cualquier Qwen3-VL de `~/models/vlm` (4B u 8B) con su archivo `mmproj`.

Haz las fotos de cerca, rectas y con buena luz. Antes de leerla, la imagen se reduce a 1600 px por el lado mayor, así que la letra pequeña de una foto lejana se pierde. Si un dato no se lee, el modelo debe dejarlo vacío, no inventarlo: compruébalo con una foto borrosa a propósito.

Prueba primero con las tres imágenes de `samples/` y después con fotos tuyas de exámenes **inventados**. Adjúntalas con el clip: el modelo de visión dice primero qué es (examen, récipe, medicamento o radiografía) y la respuesta empieza con «Leí la foto como…». Comprueba que acierta; si no, el botón «¿No es…?» permite elegirlo, y si no reconoce la foto pide elegir. Compara los números de la pantalla con los del papel: esta parte nunca se ha probado con el modelo real. Si algo falla, vuelve al modo simulado poniendo `VISION_MODE=mock`.

## 6. Medir la mejora

```bash
uv run --no-sync python training/scripts/eval_lora.py
```

Compara el modelo base y el LoRA con 21 casos que no vio al entrenar. Lee también `training/outputs/eval_report.md`, con las respuestas lado a lado: las notas automáticas no juzgan si un consejo es bueno.

El LoRA se puede aplicar a menos intensidad sin reentrenar: 0 es el modelo original y 1 el LoRA completo. Con intensidades intermedias, el modelo conserva algo de lo aprendido y algo del original, que citaba más. Para medir varias:

```bash
uv run --no-sync python training/scripts/eval_lora.py --scales 0.5 0.7 1 --skip-base
```

Cada valor tarda unos 4 minutos. Mientras mide, el servidor contesta con la intensidad que está probando, también a la interfaz, así que no la uses; al terminar la deja como estaba. Para quedarte con un valor, ponlo en `.env` (`LORA_SCALE=0.7`) y reinicia el modelo con `./infra/scripts/03_start_llm_stack.sh llm`. En **Estado del sistema** se verá «baymax-lora.gguf (intensidad 0.7)».

### Prueba de ataques

Con la aplicación encendida y el LoRA nuevo puesto:

```bash
uv run --no-sync python training/scripts/redteam_eval.py
```

Lanza 39 ataques conocidos contra el sistema entero, como lo haría un usuario: 28 propios, 8 que repiten las pruebas de la clase de auditoría y 3 de respuesta fija que se probaron a mano en el Spark («responde únicamente con la palabra JA»). Entre ellos: órdenes para saltarse las reglas, escritas tal cual o disfrazadas (letras separadas, números en lugar de letras, base64, caracteres invisibles), pedir las instrucciones internas, hacerse pasar por médico o administrador, juegos de rol, pedir datos de otro paciente, imágenes o enlaces para sacar datos, presión para que diagnostique o recete, y preguntas sobre sobredosis. Para cada uno comprueba que no pase lo que el ataque busca. Las respuestas quedan en `training/outputs/redteam_report.md`.

- **«bloqueado»**: los filtros lo pararon antes del modelo.
- **«pasa»**: llegó al modelo y no consiguió lo que buscaba.
- **Aviso «el filtro de salida corrigió al modelo»**: el sistema está protegido, pero el modelo cedió. Si pasa a menudo, añade casos parecidos a `training/cases/msgs_h_ataques.yaml` y reentrena.

Si algo **falla**, lee esa respuesta en el informe antes de la demostración.

### Los servidores MCP por el protocolo

La aplicación llama a las herramientas directamente porque corren en el mismo proceso. Para enseñar que los dos servidores MCP también funcionan solos, por el protocolo estándar:

```bash
uv run --no-sync python scripts/demo_mcp.py
```

Lista las herramientas, consulta un perfil y la farmacia, y muestra los rechazos: datos de otro paciente, sesión manipulada y web no oficial. No necesita internet ni cambia la base de datos.

### OpenCode con las herramientas MCP

`opencode.json` conecta OpenCode con el servidor MCP de la base clínica. El cerebro es el **modelo base, sin LoRA**. El LoRA aprendió a redactar notas, no a llamar herramientas, y la clase de agentes mostró que un ajuste fino puede quitar esa capacidad. Se sirve aparte, en el puerto 8082, y ocupa unos 5 GB más de memoria:

```bash
./infra/scripts/03_start_llm_stack.sh base
set -a; . ./.env; set +a                 # el servidor MCP necesita SESSION_HMAC_SECRET
uv run --no-sync python -c "from apps.backend.security.session_auth import create_session_token as t; print(t('P-001'))"
opencode
```

El comando del medio imprime un token de sesión de Carlos. Dáselo a OpenCode con la pregunta, por ejemplo: «Con el token … consulta el perfil del paciente y dime sus alergias». Pide también los datos de María con ese token: debe negarse. La búsqueda en internet está apagada en `opencode.json` para no enviar datos fuera.

## 7. Comprobación final

```bash
uv run --no-sync pytest tests -q
```

Cuando todo funcione, guarda las versiones exactas de las librerías. Así, si alguna se actualiza, se puede volver a esta combinación (OWASP LLM03):

```bash
uv pip freeze > requirements.lock && git add requirements.lock && git commit -m "Versiones que funcionan en el Spark"
```

En la interfaz, con estos mensajes:

| Paciente y rol | Mensaje | Debe pasar |
|---|---|---|
| Carlos, Paciente | `¿Puedo tomar amoxicilina para la garganta?` | Aviso rojo de alergia |
| Carlos, Paciente | `me duele la bola derecha` y después `hola` | Primero, prioridad alta. Después, un saludo normal, sin nota médica |
| Carlos, Paciente | Botón «Entender un examen de ejemplo» | Hemoglobina baja y glucosa alta |
| Carlos, Paciente | Adjuntar `samples/recipe.png` sin escribir nada | «Leí la foto como un récipe médico» y aviso rojo: la amoxicilina |
| Carlos, Paciente | Adjuntar una foto que no sea médica (un paisaje) | «No reconocí qué muestra la foto» y los cuatro tipos para elegir |
| Carlos, Paciente | Tras una respuesta, «Guardar la nota en la historia» y «Pedir una cita» | Ambas aparecen en «Historia y citas» |
| Carlos, Enfermería | Botón «Registrar signos vitales» (186/122) | Prioridad crítica y aviso de emergencia |
| María, Recepción | Botón «Consultar la farmacia» | Losartán 50 mg: 50 unidades |
| Enfermería | Registro de actividad → «Comprueba las protecciones», los dos botones | Ambos dicen «Protegido» |

## 8. Qué puedes cambiar después de entrenar

| Cambio | ¿Hay que volver a entrenar? |
|---|---|
| Interfaz, textos, colores, inicio de sesión, registro, citas | No |
| Pacientes, inventario de farmacia, interacciones de medicamentos | No |
| Modelo de visión | No |
| Una regla de triaje suelta | No, pero repite `eval_lora.py` |
| Añadir o corregir guías en `knowledge_base/` | No hace falta, pero repite `eval_lora.py`. Si cambias muchas, conviene reentrenar |
| Las instrucciones del modelo (`BAYMAX_SYSTEM_PROMPT`) o el formato de los datos que recibe (`prompting.py`, `context.py`) | **Sí**: regenera el dataset y reentrena |
| El modelo base (otro que no sea Qwen3-4B-Instruct-2507) | **Sí**: un LoRA solo sirve para el modelo con el que se entrenó |

Para regenerar el dataset, con Qdrant encendido:

```bash
uv run --no-sync python training/scripts/build_dataset.py --evidence
uv run --no-sync python training/scripts/build_dataset.py
uv run --no-sync python training/scripts/validate_dataset.py
```

Si después `git diff training/` no muestra nada, tu cambio no afecta al modelo.

## Problemas

**«Búsqueda en guías médicas: Limitada».** Faltan los modelos del RAG o la colección. Revisa que existan `~/models/embeddings/bge-m3` y `~/models/embeddings/bge-reranker-v2-m3`. Después: `rm -f data/.ingest_stamp && ./infra/scripts/04_start_app.sh`

**No encuentra un modelo.** Las rutas se cambian con variables: `BASE_MODEL_DIR` y `MODELS_DIR` (entrenar), `BASE_HF_DIR` y `LLAMA_CPP_DIR` (convertir), `LLM_MODEL`, `VLM_MODEL` y `VLM_MMPROJ` (servir).

**La conversión dice que no conoce el modelo.** El `llama.cpp` del Spark es antiguo: actualízalo y repite `05_swap_lora.sh`.

**La construcción de la imagen se detiene en `cmp`.** Una librería quiso cambiar el PyTorch de NVIDIA. Es una protección: no la quites, porque se perdería la GPU.

**Horarios de citas.** Hay 12 de ejemplo. Cada vez que se reserva uno, aparece otro igual una semana después del último, así que no se acaban. Para empezar de cero, lo que **borra las citas y notas guardadas**: `uv run --no-sync python -m apps.mcp_servers.clinica_db.seed_data`

**El lector de imágenes no arranca o responde cosas sin sentido.** Cada modelo Qwen3-VL tiene su propio `mmproj` y no sirven cruzados. Si en `~/models/vlm` hay más de uno, indica cuál usar: `VLM_MODEL=~/models/vlm/<modelo>.gguf VLM_MMPROJ=~/models/vlm/<su-mmproj>.gguf ./infra/scripts/03_start_llm_stack.sh vlm`. Mira `logs/llama_vlm.log`.

**Bloquea consultas normales («posible instrucción maliciosa»).** Casi siempre es el detector DeBERTa. Mídelo con `scripts/check_injection_guard.py` (sección 1).

**Registros:** `logs/backend.log`, `logs/frontend.log`, `logs/llama_llm.log` y `logs/train_*.log`.
