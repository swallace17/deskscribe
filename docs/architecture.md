# Architecture and tradeoffs

## The boundary of this project

Microsoft supplies VibeVoice-ASR and its model implementation. NVIDIA supplies
Nemotron 3.5 Transcribe and the NeMo Speech plugin that serves it through vLLM.
This repository adds a synchronous API and the orchestration needed to run them
as a practical GPU-backed transcription service. It does not replace the upstream
models or require changes to your recording device.

The API process stays lightweight. Each request starts a child process that
loads the requested model, processes the recording, writes the result, and exits.
Loading once per recording adds latency, but avoids keeping model weights in
desktop VRAM throughout the day. A lock prevents overlapping requests in one API
process. This lock is not a distributed queue or a lock against unrelated GPU
programs.

## Speech backends

`backends.py` registers each model ID with a backend module. A backend downloads
its pinned weights, checks its runtime, and opens a session that transcribes one
chunk at a time. Chunk planning, retries, speaker matching, and formatting are
shared. The image build records its installed backends in `DESKSCRIBE_BACKENDS`;
`/v1/models` lists only those.

**VibeVoice-ASR** runs in the worker process with Microsoft's Transformers
implementation in BF16. It returns timed, speaker-labelled segments as JSON.

**Nemotron 3.5 Transcribe** uses NVIDIA's NVFP4 checkpoint, about 21.5 GB. The
BF16 checkpoint needs about 68 GB, so NVFP4 is the only precision that fits a
32 GiB card. Transformers cannot load that checkpoint. Its own on-the-fly NVFP4
quantization skips the fused MoE expert weights, which hold most of the model's
34B parameters. vLLM 0.32 with the NeMo Speech plugin is NVIDIA's supported
runtime for it.

The two runtimes need incompatible Torch and Transformers versions, so vLLM lives
in a separate environment at `/opt/nemotron`. For each recording, the worker
starts `vllm serve` on a localhost port, waits for it to become healthy, sends
each chunk as a 16 kHz WAV, and then stops the server's process group. That
returns its VRAM, matching the VibeVoice lifecycle. If the worker dies, the
kernel signals the server to stop. The server uses the NVFP4 model card's
validated profile, with one sequence and a configurable memory fraction.

Nemotron writes `<spk:N>` tags and the NeMo middleware returns per-word times
for each tag. The backend keeps the transcript's turn order and takes each turn's
start and end from its words. If alignment fails for a tag, its turns keep their
text, and their times are interpolated between the neighbouring aligned turns.
The segment is marked `estimated_time`, and the response counts such segments in
`estimated_timestamp_segments`. Nemotron attributes up to eight speakers, in 13
languages; it does not support word timestamps for Thai.

First startup compiles FlashInfer kernels with the image's CUDA 13 `nvcc`. The
compiled kernels and vLLM's compile cache are kept on the model-cache volume so
later recordings skip that step. Startup still loads about 21.5 GB of weights
and captures CUDA graphs on every request.

## Long recordings

The worker validates the source duration, decodes audio to a temporary 16 kHz
mono float file, and reads it through a memory map. A complete multi-hour waveform
does not need to stay in RAM. Per-chunk audio is resampled to the rate the model
expects.

Recordings of at most 35 minutes use one pass by default. Longer recordings use
CPU Silero VAD to find speech ranges, then choose contiguous chunks near pauses.
The default target is 30 minutes; the cap is 35 minutes. Long silences can be
trimmed from inference without changing original-file timestamps. If continuous
speech offers no suitable pause, a cut at the cap is necessary and can reduce
recognition quality around that boundary.

Both models document single passes of up to 60 minutes in a 64K-token context.
That does not guarantee every recording of that duration fits on a 32 GiB
workstation GPU. Chunk sizes are a per-backend deployment choice:
`VIBEVOICE_CHUNK_TARGET_SECONDS` and `VIBEVOICE_CHUNK_MAX_SECONDS`, or the
`NEMOTRON_` equivalents. The worker retries smaller sections when generation
exhausts its context or, for VibeVoice, on GPU OOM during chunk inference. It
cannot recover by chunking if the model itself fails to load into VRAM.

Generated output must parse completely, have valid timestamps, and avoid
exhausting its output token budget. A failed section fails the request;
the service does not return the already-completed sections as a successful
partial result. This does not guarantee that the model recognizes every word.

## Consistent speaker labels

Each chunk initially has local speaker IDs. Those IDs alone have no identity
relationship across chunks. For multi-chunk output, the service uses public
WeSpeaker CAM++ embeddings on the CPU to compare voices.

It samples sufficiently long, isolated turns, limits embedding work per local
speaker, rejects embedding outliers, and clusters voice vectors using cosine
distance and complete linkage. Two distinct local speakers from the same chunk
cannot be merged by the cross-chunk matcher. Brief or unsuitable samples retain
separate labels. This conservative policy can produce extra labels instead of
claiming an uncertain match.

The formatter assigns human-readable labels by first appearance and embeds
original-file timestamps and labels in the transcript text. Embeddings are
request-local and are not saved in a persistent voice database. Similar voices,
noise, overlapping speech, or local diarization mistakes can still confuse IDs.

## Data and lifecycle

The model weights, VibeVoice's Qwen tokenizer, and Nemotron's compiled kernels
use one persistent cache volume. Only the Qwen tokenizer is needed separately;
do not download Qwen language-model weights for this service. Public CPU VAD
and speaker models are included in the image with fixed download hashes. First
startup requires network access to seed an empty HF cache. A seeded cache can be used offline with the appropriate HF
settings; verify it before relying on an offline deployment.

Audio, decoded PCM, and result files live in a request-specific temporary
directory. The API deletes them after processing. It does not provide a transcript
archive; Riffado or another client saves the returned text. The service is
self-hosted, but transcripts and speaker embeddings should still be treated as
sensitive application data in your deployment.

## Shared GPUs and future work

Current pause/resume means scaling the worker down or up. A node shutdown or
paused worker interrupts an active request, and the next attempt starts over.
Stopping a process with SIGSTOP would retain GPU memory; terminating the GPU
worker is what releases its allocations.

A future design could combine an observer on the GPU workstation, a coordinator
elsewhere, and priorities for gaming, transcription, and photo ML. A pre-launch
hook can wait for GPU release before starting a game; observing an already-running
game is necessarily reactive. A gaming reservation pod can occupy the logical
Kubernetes GPU slot without loading a model.

That design needs durable job metadata, retry deduplication, completed-chunk
checkpoints, and integration that delivers results back to the client after an
HTTP request is gone. Those components are not implemented here. Kubernetes
queueing systems such as Kueue can admit GPU jobs, but cannot provide those
application behaviors on their own.

## Reference implementation

The long-audio approach is inspired by and adapts code from
[JacobLinCool/modal-vibevoice](https://github.com/JacobLinCool/modal-vibevoice).
This project uses a local sequential GPU runtime, CPU matching, and an
OpenAI-compatible API; it does not require Modal or a hosted GPU service. The
retained MIT notice and reference revision are in [third-party notices](../THIRD_PARTY_NOTICES.md).
