# deskscribe

Turn a desktop GPU into a self-hosted, speaker-aware transcription engine for
Riffado and other OpenAI-compatible clients. An
RTX 5090 in a Kubernetes cluster transcribes complete multi-hour recordings,
labels speakers, and gives its VRAM back between jobs.

deskscribe is a small integration service: container packaging, an authenticated
API, long-audio orchestration, and speaker matching. The speech models and their
inference runtimes come from their publishers. Choose a model per request:

| Model ID | Model | Runtime | Status |
| --- | --- | --- | --- |
| `vibevoice-asr` | Microsoft [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR), BF16 | Transformers, in the worker process | Validated on an RTX 5090 |
| `nemotron-3.5-transcribe` | NVIDIA [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4), NVFP4 | vLLM, started for each recording | Experimental; validated on one real meeting; over-generates on looped audio |

## Why this exists

A desktop GPU can be useful to a homelab even when the desktop is not a dedicated
server. deskscribe runs transcription on a Kubernetes GPU worker, processes one
recording at a time, and releases the model's GPU memory after each request.
It was developed on a Linux workstation with an RTX 5090 and an RKE2 cluster.
Omarchy and RKE2 are not application requirements; other compatible Linux
Kubernetes environments can use the same container.

Riffado can send a complete Plaud recording to this service and save a transcript
with speaker labels and original-file timestamps. Longer recordings do not need
to be split by hand.

## How it works

1. A client uploads one audio file and a model ID to the authenticated API.
2. The worker decodes it into temporary, disk-backed mono audio.
3. Short recordings use a single model pass. Longer recordings are split near
   speech pauses, targeting 30 minutes with a 35-minute maximum.
4. The selected model transcribes chunks sequentially on the GPU. Capacity
   failures retry smaller chunks instead of accepting a truncated generation.
5. CPU speaker embeddings match voices across chunks. Timestamps are offset
   back to the original recording, and one transcript is returned.
6. The worker exits and releases its GPU allocations. Temporary request files
   are removed; the client is responsible for saving the transcript.

```text
Riffado or another client
          |
   authenticated audio API                 Kubernetes GPU worker
          +----------------------> VibeVoice or Nemotron, sequential chunks
                                             |
                                  CPU speaker matching + stitching
                                             |
          <---------------------- one transcript with speaker labels
```

Speaker IDs are anonymous labels within a recording. This does not identify
people by name or maintain a voice database. Cross-chunk matching is best effort.

## What you get

- `/v1/models` and `/v1/audio/transcriptions` endpoints.
- `json`, `verbose_json`, and `text` responses; labels are embedded in `text`
  because clients such as Riffado may discard segment metadata.
- Long-audio processing with configurable chunk sizes and capacity retries.
- Two speech backends in one image, or one if you build it that way. Only the
  requested model loads, so a 32 GiB GPU never holds both.
- A container built from public inputs, locked Python dependencies, checked CPU
  model downloads, and an image-build inference smoke check.
- A generic Kubernetes base and a standalone example. Your node names, storage,
  credentials, ingress, and GitOps applications belong in your own overlay.

## Choosing a model

VibeVoice-ASR is the validated default. Nemotron 3.5 Transcribe has stronger
published results: first among open-weight models on the Hugging Face Open ASR
English leaderboard, and lower speaker-attribution error than specialized
cascaded systems. NVIDIA measured those numbers on data-center GPUs. On a 32 GiB card only NVIDIA's NVFP4 checkpoint fits,
and it requires vLLM rather than Transformers.

Nemotron trades startup time for that: each recording starts a vLLM server.
On the RTX 5090 that took about 90 seconds with a warm kernel cache, and 18
minutes on the first run while kernels compiled into the persistent cache. It
attributes up to eight speakers, in 13 of its 40 languages.
Compare both on your own recordings before changing Riffado's default. See
[backends](docs/architecture.md#speech-backends) for the details.

## Requirements and quick start

The tested environment is **Linux amd64, an RTX 5090 with 32 GiB VRAM, and
roughly 96 GiB system RAM**. Smaller GPUs are not validated; loading either model
takes substantial VRAM. Nemotron's NVFP4 checkpoint requires a Blackwell GPU and
an NVIDIA driver that supports CUDA 13. Working NVIDIA drivers, Kubernetes GPU
runtime integration, and a device plugin must already be installed.

Build and push an image to a registry your cluster can read:

```sh
git clone https://github.com/swallace17/deskscribe.git
cd deskscribe
export IMAGE=YOUR_REGISTRY/deskscribe:0.2.0
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
```

Then follow the [Kubernetes setup guide](docs/deployment.md). It covers the API
secret, persistent model cache, image selection, GPU node placement, and a test
request. The image contains the runtimes and small CPU models; the much larger
model weights download into your persistent cache on first startup.

There is no dependency on a private base image or a particular homelab. Build
your own image; this guide does not assume a prebuilt public image is available.

## Riffado integration

Configure a custom OpenAI-compatible transcription provider:

| Setting | Value |
| --- | --- |
| Base URL | `http://deskscribe.transcription.svc.cluster.local/v1` |
| API key | The key from your `deskscribe-api` Kubernetes Secret |
| Model | `vibevoice-asr` or `nemotron-3.5-transcribe` |

Use an exact model ID. The integration guide explains Riffado's model-name
routing and preserving speaker labels: [Riffado and Plaud](docs/riffado.md).

## Limits and operating behavior

- Backend limits: **12 hours of audio, 1 GiB upload, six hours of processing**.
  These are admission limits, not a claim that arbitrary 12-hour meetings have
  been validated. Clients and reverse proxies may impose lower limits.
- One active request per API process; concurrent requests receive HTTP 429.
  Run one replica and one Uvicorn worker for a single GPU.
- No durable queue, saved chunk checkpoints, automatic gaming detection, or
  automatic recovery after node shutdown. Interrupting a request requires a
  retry from the beginning. A client disconnect is not a cancellation command.
- GPU allocations are released after each recording, but a running Kubernetes
  pod still reserves one GPU resource, including when the API is idle.
- Kubernetes GPU allocation does not stop a desktop game from using the same
  physical GPU. Stop the worker before GPU-heavy gaming. SIGSTOP or freezing
  a process would not release its VRAM.

See [architecture and tradeoffs](docs/architecture.md) for the full processing
flow, speaker-matching policy, and the proposed shared-GPU queueing work.

## Validation

The VibeVoice integration passed its automated CPU tests and real inference on
the RTX 5090. A 32-minute dense fixture completed in one pass with two speakers
and a 21.5 GiB peak PyTorch allocation. A two-hour fixture with speech at the
beginning, middle, and end retained two speaker labels and timestamps beyond two
hours when saved through Riffado.

These were controlled fixtures based on a repeated public sample. The sparse
two-hour test is not a dense two-hour benchmark, and these checks do not establish
accuracy for arbitrary meetings. [Validation details](docs/development.md).

Nemotron also runs on the RTX 5090, with a 30.9 GiB peak including the desktop.
It transcribed short clips correctly. On a 40-minute file made by looping one
clip, it wrote the content about 2.5 times over, while VibeVoice was exact. On a
real 69-minute meeting it did not repeat itself, finished in under a third of
VibeVoice's time, and kept two speakers where VibeVoice's chunk matching split
one into two. [Validation details](docs/development.md#both-backends-on-the-cuda-13-image).

## Development and ownership

```sh
uv sync --locked --extra test
uv run --no-sync python -m unittest discover -v
```

CPU tests do not need a GPU, model weights, or the CUDA dependency set. See
[development](docs/development.md) for GPU smoke checks and container builds.

This repository is the source of truth for the reusable service. A deployment
repository should pin its Kubernetes base to a commit and its application image
to a digest. It should contain only environment-specific configuration; do not
keep a second copy of the Python implementation there.

Integration code is MIT licensed. See [third-party notices](THIRD_PARTY_NOTICES.md)
for Microsoft VibeVoice, NVIDIA Nemotron and NeMo Speech, vLLM, the
modal-vibevoice reference implementation, Silero VAD, and WeSpeaker/sherpa-onnx
attribution.
