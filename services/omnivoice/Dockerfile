# OmniVoice (k2-fsa) zero-shot TTS on GPU: voice cloning, voice design, auto voice.
# Uses the PyTorch build already on gx10 (GB10 / CUDA 13). OmniVoice and
# torchaudio go in with --no-deps so pip cannot replace that torch; inference
# only needs the dependencies listed explicitly here.
FROM nvcr.io/nvidia/pytorch:26.07-py3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-deps "torchaudio==2.11.1" "omnivoice==0.2.1" \
    && pip install --no-cache-dir "transformers>=5.3.0" accelerate pydub soundfile librosa \
       fastapi "uvicorn[standard]"
COPY server.py /app/server.py
WORKDIR /app
EXPOSE 4226
CMD ["python3", "server.py"]
