"""NVIDIA Nemotron 3.5 Transcribe through a vLLM server started for one recording.

Transformers cannot yet load the NVFP4 checkpoint, the only precision that fits a
32 GiB RTX 5090. vLLM runs from its own environment; stopping it releases the GPU.
"""
from collections import defaultdict
from contextlib import contextmanager
import base64
import io
import json
import logging
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave as wavefile

from long_audio import ChunkTooLarge, SAMPLE_RATE

REPO = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
REVISION = "66c6adc4020179567074d0399cda2a4eeb2bb347"
SERVED_NAME = "nemotron"
# NVIDIA's recommended prompt for speaker attribution with word timestamps.
PROMPT = ("Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal "
          "fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> "
          "<spk:3> on the transcription.")
SPEAKER_TAG = re.compile(r"<spk:(\d+)>", flags=re.IGNORECASE)
CONTROL_TOKEN = re.compile(r"<\|[^<>|]*\|>")
# Settings from the NVFP4 model card's validated single-GPU profile.
VLLM_ENV = {
    "VLLM_PLUGINS": "nemo_speechlm",
    "VLLM_MAX_AUDIO_DECODE_DURATION_S": "3600",
    "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "180",
    "VLLM_USE_V2_MODEL_RUNNER": "0",  # Word timestamps require the V1 model runner.
    "VLLM_DISABLED_KERNELS": "FlashInferFP8ScaledMMLinearKernel",
    "HF_HUB_OFFLINE": "1",
    # FlashInfer's first-run kernel builds otherwise start a compiler per host CPU,
    # several GiB each, and exceed the container's memory limit.
    "MAX_JOBS": "4",
}


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION)


def vllm_executable():
    return os.environ.get("NEMOTRON_VLLM", "/opt/nemotron/bin/vllm")


def preflight():
    if not os.access(vllm_executable(), os.X_OK):
        raise RuntimeError(f"vLLM runtime not found at {vllm_executable()}; build with the nemotron backend")


def vllm_command(model_path, port):
    return [
        vllm_executable(), "serve", model_path, "--served-model-name", SERVED_NAME,
        "--host", "127.0.0.1", "--port", str(port),
        "--trust-remote-code", "--dtype", "bfloat16", "--kv-cache-dtype", "fp8",
        "--gpu-memory-utilization", os.environ.get("NEMOTRON_GPU_MEMORY_UTILIZATION", "0.85"),
        "--max-model-len", "65536", "--max-num-batched-tokens", "4096", "--max-num-seqs", "1",
        "--enable-chunked-prefill", "--no-enable-prefix-caching",
        "--use-replayssm", "--mamba-backend", "flashinfer", "--mamba-cache-mode", "none",
        "--mm-processor-cache-gb", "0", "--no-async-scheduling",
        "--limit-mm-per-prompt", json.dumps({"audio": {"count": 1, "length": 3600 * SAMPLE_RATE}}),
        "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 8}),
        "--reasoning-parser", "nemotron_v3", "--trust-request-mm-kwargs",
        "--middleware", "nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware",
    ] + shlex.split(os.environ.get("NEMOTRON_VLLM_ARGS", ""))


def vllm_env():
    env = {**VLLM_ENV, **os.environ}
    # FlashInfer compiles kernels with the ninja installed beside vLLM.
    env["PATH"] = os.path.dirname(vllm_executable()) + os.pathsep + env.get("PATH", "")
    return env


def _die_with_parent():
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_until_ready(process, base_url):
    deadline = time.monotonic() + int(os.environ.get("NEMOTRON_STARTUP_TIMEOUT_SECONDS", "1800"))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with code {process.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    raise RuntimeError("vLLM did not become ready before NEMOTRON_STARTUP_TIMEOUT_SECONDS")


def _stop(process):
    """vLLM runs engine processes of its own; stop the whole group to release VRAM."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)  # Also catches an engine process left behind.
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def model_path():
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REVISION, local_files_only=True)


@contextmanager
def session():
    port = _free_port()
    started = time.monotonic()
    # vLLM's logs go to stderr because the API discards worker stdout.
    process = subprocess.Popen(vllm_command(model_path(), port), env=vllm_env(),
                               stdout=sys.stderr, start_new_session=True, preexec_fn=_die_with_parent)
    try:
        base_url = f"http://127.0.0.1:{port}"
        _wait_until_ready(process, base_url)
        logging.info("vLLM ready after %.0f seconds", time.monotonic() - started)
        yield (lambda wave: infer(base_url, wave)), (ChunkTooLarge,), lambda: None
    finally:
        _stop(process)


def wav_data_url(wave):
    import numpy as np
    pcm = (np.clip(np.asarray(wave, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wavefile.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


def request_body(wave):
    return {
        "model": SERVED_NAME,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "audio_url", "audio_url": {"url": wav_data_url(wave)}},
        ]}],
        # No max_tokens: generation may use the remaining context, and a loop that
        # exhausts it is reported as "length" so the chunk is retried smaller.
        "temperature": 0, "top_p": 1.0, "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "skip_special_tokens": False,  # Speaker tags are special tokens.
        "spaces_between_special_tokens": False,
        "mm_processor_kwargs": {"capture_ctc_timestamps": True},
    }


def infer(base_url, wave, post=None):
    post = post or _post
    response = post(base_url + "/v1/chat/completions", request_body(wave))
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ChunkTooLarge("Output limit reached")
    if "ctc_timestamps" not in response:
        raise RuntimeError("vLLM returned no ctc_timestamps; check the NeMo timestamp middleware")
    return parse_nemotron(choice["message"]["content"] or "", response["ctc_timestamps"],
                          len(wave) / SAMPLE_RATE)


def _post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    timeout = int(os.environ.get("NEMOTRON_REQUEST_TIMEOUT_SECONDS", str(3 * 3600)))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:1000]
        if error.code == 400 and re.search(r"context length|too long|maximum", detail, re.IGNORECASE):
            raise ChunkTooLarge(detail) from error
        raise RuntimeError(f"vLLM request failed with HTTP {error.code}: {detail}") from error


def parse_nemotron(text, alignment, duration):
    """Turns follow the transcript order; aligned words supply their times.

    The aligner splits each tag's words exactly as ``str.split`` does, in transcript
    order. A tag whose word count disagrees, or that failed alignment, gets times
    interpolated between neighbouring aligned turns rather than losing its text.
    """
    parts = SPEAKER_TAG.split(CONTROL_TOKEN.sub(" ", text))
    if len(parts) == 1:
        turns = [(0, parts[0])]  # The aligner treats an untagged transcript as speaker 0.
    else:
        turns = [(None, parts[0])] + [(int(tag), part) for tag, part in zip(parts[1::2], parts[2::2])]
    turns = [(tag, " ".join(content.split())) for tag, content in turns if content.strip()]
    if not turns:
        raise ValueError("Nemotron returned no speech")

    error = alignment.get("error")
    if error is not None:
        logging.warning("Nemotron word alignment failed (%s); estimating turn times", error)
    words = defaultdict(list)
    for word in [] if error is not None else alignment.get("words") or []:
        speaker = word.get("speaker")
        words[None if speaker is None else int(speaker)].append(word)
    sizes = [len(content.replace("—", " ").split()) for _, content in turns]
    counts = defaultdict(int)
    for (tag, _), size in zip(turns, sizes):
        counts[tag] += size
    aligned = {tag for tag, count in counts.items() if len(words[tag]) == count}
    if error is None and len(aligned) < len(counts):
        logging.warning("Nemotron alignment covered %s of %s speaker tags; estimating the rest",
                        len(aligned), len(counts))

    segments = []
    for (tag, content), size in zip(turns, sizes):
        segment = {"speaker": None if tag is None else str(tag), "text": content}
        if tag in aligned and size:
            taken, words[tag] = words[tag][:size], words[tag][size:]
            start, end = float(taken[0]["start"]), float(taken[-1]["end"])
            if not all(math.isfinite(t) for t in (start, end)):
                raise ValueError("Nemotron returned invalid timestamps")
            segment.update(start=min(max(start, 0), duration), end=min(max(end, start, 0), duration))
        segments.append(segment)
    _estimate_missing_times(segments, duration)
    return segments


def _estimate_missing_times(segments, duration):
    """Share the gap between aligned neighbours in proportion to each turn's text length."""
    i = 0
    while i < len(segments):
        if "start" in segments[i]:
            i += 1
            continue
        j = i
        while j < len(segments) and "start" not in segments[j]:
            j += 1
        begin = segments[i - 1]["end"] if i else 0.0
        finish = segments[j]["start"] if j < len(segments) else duration
        finish = max(begin, finish)
        total = sum(len(s["text"]) for s in segments[i:j])
        cursor = begin
        for segment in segments[i:j]:
            step = (finish - begin) * len(segment["text"]) / total
            segment.update(start=cursor, end=cursor + step, estimated_time=True)
            cursor += step
        i = j
