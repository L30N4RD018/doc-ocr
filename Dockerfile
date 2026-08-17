FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# PaddleOCR descarga los modelos aquí la primera vez que arranca.
# En ejecuciones posteriores los encuentra en el volumen y los reutiliza.
# No usar /app/models: ese directorio es el paquete Python del proyecto.
ENV PADDLEX_HOME=/app/.paddlex_home

# ── Sistema ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    curl \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# pip para Python 3.11
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 && \
    python3.11 -m pip install --upgrade pip

# ── Dependencias (cacheadas mientras requirements no cambien) ─────
COPY requirements-gpu.txt requirements.txt ./

RUN python3.11 -m pip install paddlepaddle-gpu==3.1.0 --no-deps \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu123/

RUN python3.11 -m pip install -r requirements-gpu.txt

RUN python3.11 -m pip install -r requirements.txt

# ── Código ────────────────────────────────────────────────────────
WORKDIR /app
COPY . .

ENTRYPOINT ["python3.11", "main.py"]