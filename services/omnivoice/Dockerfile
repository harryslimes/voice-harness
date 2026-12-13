# OmniVoice (k2-fsa) zero-shot TTS on GPU: voice cloning, voice design, auto voice.
# Uses the PyTorch build already on the GB10 host (CUDA 13). OmniVoice and
# torchaudio go in with --no-deps so pip cannot replace that torch; inference
# only needs the dependencies listed explicitly here.
FROM nvcr.io/nvidia/pytorch:26.07-py3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*
# OmniVoice from a pinned GitHub commit: its FlashInfer path (omnivoice_flashinfer, ~2x faster,
# same quality) is not in the PyPI 0.2.1 release, which carries the same version number, hence
# --force-reinstall. FlashInfer JIT-compiles its kernels for sm_121 with the image's nvcc on first
# use; compose keeps them in the flashinfer-cache volume.
ARG OMNIVOICE_COMMIT=e3c7218c3b4ed7271d712a47f88085bda802bada
RUN pip install --no-cache-dir --no-deps "torchaudio==2.11.1" "omnivoice==0.2.1" \
    && pip install --no-cache-dir --no-deps --force-reinstall \
       "git+https://github.com/k2-fsa/OmniVoice@${OMNIVOICE_COMMIT}" \
    && pip install --no-cache-dir --no-deps "flashinfer-python==0.6.15.post1" \
    && pip install --no-cache-dir "transformers>=5.3.0" accelerate pydub soundfile librosa \
       fastapi "uvicorn[standard]" apache-tvm-ffi nvidia-ml-py ninja \
    && python3 -c "from omnivoice.models.omnivoice_flashinfer import apply_flashinfer"
COPY server.py /app/server.py
WORKDIR /app
EXPOSE 4226
CMD ["python3", "server.py"]
