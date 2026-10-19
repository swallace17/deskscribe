# Development and validation

## Local CPU tests

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked --extra test
uv run --no-sync python -m unittest discover -v
```

The CPU test extra includes the lightweight numerical dependencies needed for
chunk planning and speaker-clustering tests. It does not install PyTorch/CUDA,
download VibeVoice weights, or run real speech recognition. The lock file also
records the optional GPU dependency set.

The 13 automated tests cover transcript formatting, complete JSON parsing,
preservation of labels in the client-visible text, continuous two-hour chunk
coverage, absolute timestamps, capacity retries, final-chunk failure, silence
handling, swapped local speaker IDs, same-chunk cannot-link constraints, and
conservative handling of brief speaker samples.

## GPU environment and model cache

On a compatible Linux amd64 NVIDIA machine:

```sh
uv sync --locked --extra gpu --extra test
uv run --no-sync python model_assets.py
uv run --no-sync python smoke_cpu.py
HF_HOME=/path/to/persistent/hf-cache uv run --no-sync python download_models.py
```

The CPU smoke check runs both VAD and speaker embedding inference and checks
clustering. It deliberately runs during image builds: importing Python metadata
alone did not catch a missing native ONNX runtime library in an earlier package
combination. `sherpa-onnx-core` is an explicit dependency for that reason.

A real worker invocation produces a result JSON file:

```sh
HF_HOME=/path/to/persistent/hf-cache \
  uv run --no-sync python worker.py /path/to/audio.mp3 /tmp/result.json
```

The API normally creates and deletes the worker's temporary directory. For a
manual CLI invocation, the decoded `.f32` scratch file sits beside the result;
remove both when finished. Tests should use recordings you are allowed to
process and should not commit audio or transcripts to this repository.

## Build and CI

The Dockerfile uses a public Python base, a locked environment, and uncached uv
installation to avoid baking a second copy of the dependency download cache
into its layers. GPU libraries still make the runtime image large. CPU model
assets are downloaded with SHA-256 checks and are covered by the image smoke
check. VibeVoice weights remain in the deployment's persistent cache.

GitHub Actions runs CPU tests on pushes and pull requests. A separate manually
triggered workflow builds a Linux amd64 image and publishes a commit-tagged
package to GHCR. It uses GitHub-hosted runners; public pull requests are not
sent to a private GPU workstation. New GHCR packages may need their visibility
changed before anonymous users can pull them. The documentation's manual build
path works without a public prebuilt package.

## Reference validation

These measurements describe controlled tests of the extracted integration on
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

## Dependency and release policy

VibeVoice source, the main model revision, Torch/CUDA, Transformers, and CPU
asset hashes are pinned in source or the lock file. Keep those pins deliberate.
When changing dependencies, run CPU tests, rebuild the image to exercise native
libraries, and validate real GPU inference before updating a deployment image.

Tag reusable source releases separately from deployment updates. Consumers
should pin the base revision and image digest in their own repositories. Keep
API keys, model caches, private storage paths, node names, and recordings out
of public project files and CI logs.
