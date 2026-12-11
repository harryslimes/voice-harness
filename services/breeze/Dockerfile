# Breeze TTS 2 (BreezeBlue, 3.5B, 24 kHz) streaming voice-clone TTS on GPU.
# Same base as the other GPU services (the PyTorch build with GB10 / sm_121 support);
# qwen-tts and torchaudio --no-deps so pip cannot replace it. The maker's inference
# code is not on PyPI: fetched at a pinned commit.
# Licence: code Apache-2.0; weights and their outputs research / non-commercial only.
FROM nvcr.io/nvidia/pytorch:26.07-py3
ARG BREEZE_COMMIT=a43d19e718b322e1cb3b2aa66f6d37d7945f4b21
ENV DEBIAN_FRONTEND=noninteractive TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 sox curl \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-deps "torchaudio==2.11.1" "qwen-tts==0.1.1" \
    && pip install --no-cache-dir "transformers==4.57.3" "accelerate==1.12.0" librosa soundfile sox \
       onnxruntime einops huggingface-hub fastapi "uvicorn[standard]"
RUN mkdir -p /opt/breeze && curl -fsSL "https://github.com/breezeblue-ai/breeze-tts/archive/${BREEZE_COMMIT}.tar.gz" \
    | tar xz --strip-components=1 -C /opt/breeze \
    && cd /opt/breeze && python3 -c "import sys; sys.path.insert(0, '.'); import models.fast_streaming, breeze_infer.templates; print('breeze import ok')"
COPY server.py int4.py /app/
WORKDIR /app
EXPOSE 4228
CMD ["python3", "server.py"]
