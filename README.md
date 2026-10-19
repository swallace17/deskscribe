# VibeVoice on Kubernetes

Self-host speaker-aware transcription on an NVIDIA GPU worker, with an
OpenAI-compatible audio API and automatic handling of multi-hour recordings.
Built around Microsoft's [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR),
with Riffado/Plaud integration as the original use case.

This is a small integration service: container packaging, an authenticated API,
long-audio orchestration, and speaker matching. The underlying speech model and
inference implementation come from Microsoft.

## Why this exists

A desktop GPU can be useful to a homelab even when the desktop is not a dedicated
server. This project runs transcription on a Kubernetes GPU worker, processes
one recording at a time, and releases the model's GPU memory after each request.
It was developed on a Linux workstation with an RTX 5090 and an RKE2 cluster.
Omarchy and RKE2 are not application requirements; other compatible Linux
Kubernetes environments can use the same container.

Riffado can send a complete Plaud recording to this service and save a transcript
with speaker labels and original-file timestamps. Longer recordings do not need
to be split by hand.

## How it works

1. A client uploads one audio file to the authenticated API.
2. The worker decodes it into temporary, disk-backed mono audio.
3. Short recordings use a single VibeVoice pass. Longer recordings are split
   near speech pauses, targeting 30 minutes with a 35-minute maximum.
4. VibeVoice transcribes chunks sequentially on the GPU. Capacity failures retry
   smaller chunks instead of accepting a truncated generation.
5. CPU speaker embeddings match voices across chunks. Timestamps are offset
   back to the original recording, and one transcript is returned.
6. The worker exits and releases its GPU allocations. Temporary request files
   are removed; the client is responsible for saving the transcript.

```text
Riffado or another client
          |
   authenticated audio API                 Kubernetes GPU worker
          +----------------------> VibeVoice ASR, sequential chunks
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
- A container built from public inputs, locked Python dependencies, checked CPU
  model downloads, and an image-build inference smoke check.
- A generic Kubernetes base and a standalone example. Your node names, storage,
  credentials, ingress, and GitOps applications belong in your own overlay.

## Requirements and quick start

The tested environment is **Linux amd64, an RTX 5090 with 32 GiB VRAM, and
roughly 96 GiB system RAM**. Smaller GPUs are not validated; loading the model
alone takes substantial VRAM. Working NVIDIA drivers, Kubernetes GPU runtime
integration, and a device plugin must already be installed.

Build and push an image to a registry your cluster can read:

```sh
git clone https://github.com/swallace17/vibevoice-k8s.git
cd vibevoice-k8s
export IMAGE=YOUR_REGISTRY/vibevoice-k8s:0.1.0
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
```

Then follow the [Kubernetes setup guide](docs/deployment.md). It covers the API
secret, persistent model cache, image selection, GPU node placement, and a test
request. The image contains the runtime and small CPU models; the much larger
VibeVoice weights download into your persistent cache on first startup.

There is no dependency on a private base image or a particular homelab. Build
your own image; this guide does not assume a prebuilt public image is available.

## Riffado integration

Configure a custom OpenAI-compatible transcription provider:

| Setting | Value |
| --- | --- |
| Base URL | `http://vibevoice.transcription.svc.cluster.local/v1` |
| API key | The key from your `vibevoice-api` Kubernetes Secret |
| Model | `vibevoice-asr` |

Use the exact model name. The integration guide explains Riffado's model-name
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

The integration passed 13 automated CPU tests and real inference on the RTX
5090. A 32-minute dense fixture completed in one pass with two speakers and a
21.5 GiB peak PyTorch allocation. A two-hour fixture with speech at the beginning,
middle, and end retained two speaker labels and timestamps beyond two hours
when saved through Riffado.

These were controlled fixtures based on a repeated public sample. The sparse
two-hour test is not a dense two-hour benchmark, and these checks do not establish
accuracy for arbitrary meetings. [Validation details](docs/development.md).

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
for Microsoft VibeVoice, the modal-vibevoice reference implementation, Silero VAD,
and WeSpeaker/sherpa-onnx attribution.
