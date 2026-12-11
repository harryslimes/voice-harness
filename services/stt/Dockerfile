# Parakeet TDT STT via onnx-asr on CPU onnxruntime (aarch64 + x86_64).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "onnx-asr[cpu,hub]==0.12.0" numpy fastapi "uvicorn[standard]"
COPY server.py /app/server.py
WORKDIR /app
EXPOSE 4224
CMD ["python3", "server.py"]
