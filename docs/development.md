# Development and validation

## Local CPU tests

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked --extra test
uv run --no-sync python -m unittest discover -v
```

The CPU test extra includes the lightweight numerical dependencies needed for
chunk planning and speaker-clustering tests. It does not install PyTorch/CUDA or
vLLM, download model weights, or run real speech recognition. The lock file also
records the optional VibeVoice dependency set.

The automated tests cover transcript formatting, complete JSON parsing,
preservation of labels in the client-visible text, model routing, continuous
two-hour chunk coverage, absolute timestamps, capacity retries, final-chunk
failure, silence handling, swapped local speaker IDs, same-chunk cannot-link
constraints, and conservative handling of brief speaker samples. Nemotron tests
cover turn reconstruction from speaker tags and word timestamps, estimated times
for unaligned speakers, the vLLM request body, capacity errors, and starting and
stopping a stand-in `vllm` executable.

## GPU environment and model cache

On a compatible Linux amd64 NVIDIA machine:

```sh
uv sync --locked --extra vibevoice --extra test
uv run --no-sync python model_assets.py
uv run --no-sync python smoke_cpu.py
HF_HOME=/path/to/persistent/hf-cache DESKSCRIBE_BACKENDS=vibevoice \
  uv run --no-sync python download_models.py
```

For Nemotron, also create the vLLM environment as the Dockerfile does, from the
pinned NeMo Speech revision, and point `NEMOTRON_VLLM` at its `vllm` executable.
Put CUDA 13's `nvcc` on `PATH` for FlashInfer's first kernel compilation, and
set `FLASHINFER_WORKSPACE_BASE` and `VLLM_CACHE_ROOT` to persistent directories.

The CPU smoke check runs both VAD and speaker embedding inference and checks
clustering. It deliberately runs during image builds: importing Python metadata
alone did not catch a missing native ONNX runtime library in an earlier package
combination. `sherpa-onnx-core` is an explicit dependency for that reason.

A real worker invocation produces a result JSON file:

```sh
HF_HOME=/path/to/persistent/hf-cache \
  uv run --no-sync python worker.py vibevoice /path/to/audio.mp3 /tmp/result.json
```

Replace `vibevoice` with `nemotron` to use the other backend.

The API normally creates and deletes the worker's temporary directory. For a
manual CLI invocation, the decoded `.f32` scratch file sits beside the result;
remove both when finished. Tests should use recordings you are allowed to
process and should not commit audio or transcripts to this repository.

## Build and CI

The Dockerfile uses a public CUDA base, locked environments, and uncached uv
installation to avoid baking a second copy of the dependency download cache
into its layers. Two GPU stacks still make the runtime image large. CPU model
assets are downloaded with SHA-256 checks and are covered by the image smoke
check. The build imports vLLM and the NeMo timestamp middleware to catch a broken
Nemotron environment. Model weights remain in the deployment's persistent cache.

GitHub Actions runs CPU tests on pushes and pull requests. A separate manually
triggered workflow builds a Linux image and publishes a commit-tagged package
(`sha-<commit>-amd64` or `-arm64`) to GHCR. Its `platform` input picks amd64 or
arm64 and builds on a native runner. VibeVoice's torch build is amd64-only, so
an arm64 image (for example a DGX Spark) must use `backends: nemotron`. Its
`backends` input selects the installed backends; a hosted
runner may run out of disk building both. It uses GitHub-hosted runners; public pull requests are not
sent to a private GPU workstation. New GHCR packages may need their visibility
changed before anonymous users can pull them. The documentation's manual build
path works without a public prebuilt package.

## Reference validation

These measurements describe controlled tests of the VibeVoice integration on
an RTX 5090 workstation with 32 GiB VRAM and about 96 GiB system RAM. The existing
desktop also occupied GPU memory. They are not general model accuracy scores.

| Fixture | What was checked | Observed result |
| --- | --- | --- |
| Public 69-second conversation | GPU inference and Riffado text persistence | Two speakers; about 17 seconds through the Kubernetes integration |
| Repeated conversation, 21 minutes | Dense audio across a chunk boundary | Two chunks with the initial 15-minute target; about 194 seconds; 19.9 GiB peak PyTorch allocation |
| Repeated conversation, 32 minutes | A larger single pass | Reached the final 31:59 timestamp with two speakers; 21.5 GiB peak PyTorch allocation |
| Conversation at start, middle, and end of a two-hour file | Multi-hour timestamps, returning speakers, and Riffado persistence | Four speech chunks; two global speakers; saved timestamps through 02:00:04; about 60 seconds through HTTPS ingress |

The two-hour file contains long silences, so its 60-second processing time must
not be presented as the throughput of a dense two-hour meeting. Repeating one
conversation also does not establish performance on many speakers, overlapping
speech, distant microphones, or arbitrary languages. Larger input admission
limits have not all been exercised at their maximum.

### Both backends on the CUDA 13 image

Both models later ran on the same workstation through Kubernetes, from the CUDA
13 image with the backend refactor. The fixtures were a public 97.6-second clip
of eight synthetic voices, ending in deliberate overlap, and that clip looped.
Peak VRAM includes about 2.2 GiB held by the desktop.

| Fixture | VibeVoice-ASR | Nemotron 3.5 Transcribe |
| --- | --- | --- |
| 97.6-second clip | 18 seconds; 8 speakers; 23.0 GiB peak VRAM | 35 seconds after startup; 6 speakers, two voices mislabeled; out-of-order word times in the overlap; 30.9 GiB peak VRAM |
| Clip looped 3 times, 4.9 minutes | 44 seconds; each phrase found 3 times | 43 seconds; each phrase found 3 times |
| Clip looped 25 times, 40.7 minutes | 565 seconds in 2 chunks; each phrase found 25 times; 13 speakers after matching | 268 seconds; each phrase found 63 times; 20 speakers |

Nemotron's vLLM startup took 1,104 seconds while FlashInfer compiled kernels into
the empty cache, and 92 seconds with the cache warm. vLLM reported
`quantization=modelopt_mixed`, 20.5 GiB of weights, and 2.4 GiB of KV-cache
memory at the default 0.85 memory fraction. Its first dense 30-minute chunk
reached the context limit and was split and retried as designed.

On the 40-minute loop, Nemotron wrote the looped content about 2.5 times over,
and the aligner squeezed the extra words into out-of-order times. Ten-minute
chunks reduced this only slightly, to 53 repetitions of each phrase. A looped
clip is unlike a real recording.

A real 68.9-minute, two-person Plaud recording did not reproduce the problem.
Each model used three chunks with no retries:

| | VibeVoice-ASR | Nemotron 3.5 Transcribe |
| --- | --- | --- |
| Processing time | 582 seconds | 167 seconds, including 96 seconds of startup |
| Words | 10,816, steady across chunks | 11,570, steady across chunks; no repeated passages |
| Speakers | 3, plus 45 unattributed words: the final chunk's main speaker was not matched to the earlier chunks | 2 |
| Turns | 370 long turns; brief replies folded into the other speaker's turn | 859 turns, including brief replies; 7 small timestamp reversals of up to 18 seconds |

Both models made occasional word errors of their own. One recording is not an
accuracy measurement; compare more of your own recordings before changing a
default.

## Dependency and release policy

VibeVoice source, both model revisions, Torch/CUDA, Transformers, the NeMo
Speech revision (whose lock file pins vLLM), and CPU asset hashes are pinned in
source or a lock file. Keep those pins deliberate.
When changing dependencies, run CPU tests, rebuild the image to exercise native
libraries, and validate real GPU inference before updating a deployment image.

Tag reusable source releases separately from deployment updates. Consumers
should pin the base revision and image digest in their own repositories. Keep
API keys, model caches, private storage paths, node names, and recordings out
of public project files and CI logs.
