# Third-party notices

This project packages and integrates existing speech models. It is not an
implementation of a new speech model and is not affiliated with Microsoft or
NVIDIA.

- **Microsoft VibeVoice-ASR:** model and inference implementation. Source revision
  `16fb2cb1217c9934a886e1948ffb06120caa2df5`; model revision
  `d0c9efdb8d614685062c04425d91e01b6f37d944`. See
  [VibeVoice](https://github.com/microsoft/VibeVoice) and
  [model card](https://huggingface.co/microsoft/VibeVoice-ASR).
  MIT notice: [licenses/VibeVoice-MIT.txt](licenses/VibeVoice-MIT.txt).
- **NVIDIA Nemotron 3.5 Transcribe:** NVFP4 model revision
  `66c6adc4020179567074d0399cda2a4eeb2bb347`, licensed under OpenMDW-1.1. See the
  [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4)
  and the license and notices distributed with the weights. The weights download
  at deployment time and are not included in the image.
- **NVIDIA NeMo Speech:** the vLLM plugin and word-timestamp middleware for
  Nemotron, installed from source revision
  `a837f4e588ca778f46e586a8ad1acf5dc9a244a7`.
  [Source](https://github.com/NVIDIA-NeMo/Speech); Apache-2.0, see
  [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).
- **vLLM:** Nemotron's inference server, version 0.32.0 as pinned by the NeMo
  Speech lock file. [Source](https://github.com/vllm-project/vllm); Apache-2.0.
- **JacobLinCool/modal-vibevoice:** `audio_chunks.py` adapts its VAD/chunking code;
  cross-chunk speaker matching adapts its embedding and clustering approach.
  Reference revision `c0f11910552e3a4b5803bfc4eaecf6bb9f408170`.
  [Source](https://github.com/JacobLinCool/modal-vibevoice);
  retained MIT notice: [LICENSE.modal-vibevoice](LICENSE.modal-vibevoice).
  Changes include correct Silero context windows, complete-linkage clustering,
  bounded embedding extraction, capacity retries, and the API integration.
- **Silero VAD:** CPU speech detection, v5.1.2 ONNX export.
  [Source](https://github.com/snakers4/silero-vad);
  MIT notice: [licenses/Silero-VAD-MIT.txt](licenses/Silero-VAD-MIT.txt).
- **WeSpeaker CAM++ / sherpa-onnx:** speaker embeddings use the public
  `wespeaker_en_voxceleb_CAM++.onnx` export distributed by
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), executed through its CPU
  runtime. [WeSpeaker](https://github.com/wenet-e2e/wespeaker) and sherpa-onnx use
  Apache-2.0; see [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

`model_assets.py` records the exact CPU model download URLs and SHA-256 hashes.
The VibeVoice and Nemotron weights download into a persistent cache at deployment
time; the two small CPU models are included in the container. Python dependencies and
Debian packages retain their upstream licenses and notices. The root MIT license
covers this project's integration code, not a relicensing of those components.
