# Kokoro 82M TTS on GPU. Base image matches the PyTorch build already used on
# the GB10 host (CUDA 13); Muse used 25.05, which predates GB10 support.
FROM nvcr.io/nvidia/pytorch:26.07-py3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "kokoro>=0.9.4" soundfile fastapi "uvicorn[standard]" \
    && python3 -m spacy download en_core_web_sm
COPY server.py /app/server.py
WORKDIR /app
EXPOSE 4225
CMD ["python3", "server.py"]
