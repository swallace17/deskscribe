FROM python:3.12-slim-bookworm@sha256:34386ef0cb081344d7ec1c103ba398e6e9f64e9ab3a1509accc92a4e24a07258
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.13.1
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra gpu --no-dev --no-cache
COPY server.py worker.py format_transcript.py audio_chunks.py speaker_matching.py long_audio.py model_assets.py smoke_cpu.py download_models.py LICENSE LICENSE.modal-vibevoice THIRD_PARTY_NOTICES.md ./
COPY licenses/ ./licenses/
RUN /app/.venv/bin/python model_assets.py && /app/.venv/bin/python smoke_cpu.py
USER 1000:1000
EXPOSE 8765
CMD ["/app/.venv/bin/uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
