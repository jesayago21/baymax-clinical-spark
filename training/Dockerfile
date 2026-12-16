# Imagen de entrenamiento: se construye una vez y después no hace falta internet.
FROM nvcr.io/nvidia/pytorch:26.10-py3
COPY training/requirements-train.txt /tmp/requirements-train.txt
# El contenedor de NVIDIA trae su propio torch para Blackwell: si pip lo cambiara, se perdería la GPU
RUN python -c "import torch; print(torch.__version__)" > /tmp/torch_before \
 && PIP_CONSTRAINT= pip install --no-cache-dir -r /tmp/requirements-train.txt \
 && python -c "import torch; print(torch.__version__)" > /tmp/torch_after \
 && cmp /tmp/torch_before /tmp/torch_after
ENV USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
