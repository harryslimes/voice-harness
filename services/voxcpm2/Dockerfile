# VoxCPM2 (openbmb, 2B, 48 kHz) streaming TTS on GPU.
# Same approach as services/omnivoice: the PyTorch build already on the GB10 host
# (proper GB10 / sm_121 support), voxcpm and torchaudio installed --no-deps so
# pip cannot replace it. VoxCPM2 loads audio with librosa, so no torchcodec.
FROM nvcr.io/nvidia/pytorch:26.07-py3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-deps "torchaudio==2.11.1" "voxcpm==2.0.3" \
    && pip install --no-cache-dir "transformers>=4.36.2" einops librosa soundfile pydantic tqdm \
       huggingface-hub safetensors inflect addict simplejson sortedcontainers fastapi "uvicorn[standard]" \
    && python3 -c "from voxcpm import VoxCPM; print('voxcpm import ok')"
COPY server.py /app/server.py
WORKDIR /app
EXPOSE 4227
CMD ["python3", "server.py"]
