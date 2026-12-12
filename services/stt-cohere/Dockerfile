# Cohere Transcribe 2 STT on the GPU (transformers, bf16 or FP8 encoder GEMMs).
# Same API as services/stt (Parakeet): POST /transcribe, GET /health.
FROM nvcr.io/nvidia/pytorch:26.07-py3
# torch comes from the base image; only transformers (native cohere_asr_v2 support) and the server.
RUN pip install --no-cache-dir "transformers[audio]==5.27.1" "fastapi" "uvicorn[standard]" \
    && python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
COPY fp8.py server.py /app/
WORKDIR /app
EXPOSE 4230
CMD ["python3", "server.py"]
