# The CUDA devel base supplies nvcc, which FlashInfer needs to JIT-compile Nemotron's
# kernels. A VibeVoice-only image may use a smaller base, e.g. ubuntu:24.04.
ARG BASE_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266
FROM ghcr.io/astral-sh/uv:0.13.1@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336 AS uv

FROM ${BASE_IMAGE}
ARG BACKENDS=vibevoice,nemotron
ARG NEMO_SPEECH_REV=a837f4e588ca778f46e586a8ad1acf5dc9a244a7
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates ffmpeg git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python \
    HF_HOME=/cache/huggingface HF_HUB_DISABLE_TELEMETRY=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    FLASHINFER_WORKSPACE_BASE=/cache/flashinfer VLLM_CACHE_ROOT=/cache/vllm \
    NEMOTRON_VLLM=/opt/nemotron/bin/vllm DESKSCRIBE_BACKENDS=${BACKENDS}
COPY pyproject.toml uv.lock ./
RUN case ",${BACKENDS}," in *,vibevoice,*) extra=vibevoice ;; *) extra=audio ;; esac \
    && uv sync --locked --python 3.12 --extra "$extra" --no-dev --no-cache
# Nemotron's vLLM runtime is a separate environment, installed as NVIDIA documents it.
RUN case ",${BACKENDS}," in *,nemotron,*) \
        git init -q /opt/nemo-speech \
        && git -C /opt/nemo-speech fetch -q --depth 1 https://github.com/NVIDIA-NeMo/Speech.git "$NEMO_SPEECH_REV" \
        && git -C /opt/nemo-speech checkout -q FETCH_HEAD && rm -rf /opt/nemo-speech/.git \
        && cd /opt/nemo-speech && uv venv -q --python 3.13 /opt/nemotron \
        && UV_PROJECT_ENVIRONMENT=/opt/nemotron uv sync --python 3.13 --extra asr --extra vllm --locked --no-install-project --no-cache \
        && uv pip install --python /opt/nemotron/bin/python --no-deps --no-cache -e . \
            av==19.0.2 opencv-python-headless==5.0.0.93 \
        && /opt/nemotron/bin/python -c "import vllm, nemo.collections.speechlm2.vllm.salm.ctc_serving" ;; \
    esac
COPY server.py worker.py backends.py backend_vibevoice.py backend_nemotron.py format_transcript.py audio_chunks.py speaker_matching.py long_audio.py model_assets.py smoke_cpu.py download_models.py LICENSE LICENSE.modal-vibevoice THIRD_PARTY_NOTICES.md ./
COPY licenses/ ./licenses/
RUN /app/.venv/bin/python model_assets.py && /app/.venv/bin/python smoke_cpu.py
USER 1000:1000
EXPOSE 8765
CMD ["/app/.venv/bin/uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
