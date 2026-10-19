"""One recording per process; sequential chunks bound GPU use for long meetings."""
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from audio_chunks import SileroVAD, chunk_by_vad, vad_speech_ranges
from format_transcript import format_transcript, parse_vibevoice
from long_audio import ChunkTooLarge, SAMPLE_RATE, transcribe_chunks
from model_assets import MODEL_DIR

MODEL_REVISION = "d0c9efdb8d614685062c04425d91e01b6f37d944"
MAX_DURATION = 12 * 3600
CHUNK_TARGET = int(os.environ.get("VIBEVOICE_CHUNK_TARGET_SECONDS", "1800"))
CHUNK_MAX = int(os.environ.get("VIBEVOICE_CHUNK_MAX_SECONDS", "2100"))


def main():
    import librosa
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from speaker_matching import SpeakerEmbedder, match_speakers
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing an accidental CPU job")
    torch.set_num_threads(4)
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", sys.argv[1],
    ], check=True, capture_output=True, text=True, timeout=30)
    duration = float(probe.stdout.strip())
    if not 0 < duration <= MAX_DURATION:
        raise RuntimeError("Recordings must be between zero and 12 hours; no audio was truncated")
    # Disk-backed mono PCM avoids loading an entire multi-hour recording into RAM.
    pcm = Path(sys.argv[2]).with_suffix(".f32")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", sys.argv[1], "-vn",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", str(pcm)],
                   check=True, timeout=1800)
    audio = np.memmap(pcm, dtype="<f4", mode="r")
    duration = len(audio) / SAMPLE_RATE
    if not 0 < duration <= MAX_DURATION:
        raise RuntimeError("Decoded audio exceeds the 12-hour limit")
    if not 60 <= CHUNK_TARGET <= CHUNK_MAX <= 3300:
        raise RuntimeError("Chunk settings must satisfy 60 <= target <= maximum <= 3300 seconds")
    if duration > CHUNK_MAX:
        speech = vad_speech_ranges(audio, SAMPLE_RATE, SileroVAD(str(MODEL_DIR / "silero.onnx")))
        ranges = chunk_by_vad(len(audio), SAMPLE_RATE, speech, target_s=CHUNK_TARGET, max_s=CHUNK_MAX)
    else:
        # Keep the previously validated short-recording path intact.
        speech, ranges = [(0, len(audio))], [(0, len(audio))]
    logging.info("Processing %.1f minutes in %s planned chunks", duration / 60, len(ranges))
    model_path = snapshot_download("microsoft/VibeVoice-ASR", revision=MODEL_REVISION,
                                   local_files_only=True)
    processor = VibeVoiceASRProcessor.from_pretrained(
        model_path, language_model_pretrained_name="Qwen/Qwen2.5-7B")
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True).to("cuda").eval()

    def infer(wave):
        wave_24k = librosa.resample(np.asarray(wave), orig_sr=SAMPLE_RATE, target_sr=24000)
        inputs = processor(audio=[wave_24k], sampling_rate=24000, return_tensors="pt",
                           padding=True, add_generation_prompt=True)
        inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[1]
        output_limit = min(32768, 65536 - input_length)
        if output_limit < 1024:
            raise ChunkTooLarge("Insufficient output context")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=output_limit, do_sample=False,
                pad_token_id=processor.pad_id, eos_token_id=processor.tokenizer.eos_token_id)
        generated = output[0, input_length:]
        if len(generated) >= output_limit and generated[-1].item() != processor.tokenizer.eos_token_id:
            raise ChunkTooLarge("Output limit reached")
        return parse_vibevoice(processor.decode(generated, skip_special_tokens=True), len(wave) / SAMPLE_RATE)

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()

    segments, completed = transcribe_chunks(audio, ranges, speech, infer,
        capacity_errors=(torch.OutOfMemoryError, ChunkTooLarge), cleanup=cleanup)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, processor
    cleanup()  # CPU speaker matching does not need the GPU model resident.
    matching = {}
    if len(completed) > 1:
        matching = match_speakers(audio, segments, SpeakerEmbedder(MODEL_DIR / "campplus.onnx"))
    language = sys.argv[3] if len(sys.argv) > 3 else ""
    response = format_transcript({"segments": segments, "language": language or "en"})
    response.update(duration=duration, chunks=completed, speaker_matching=matching)
    Path(sys.argv[2]).write_text(json.dumps(response, allow_nan=False))
    logging.info("Completed %.1f minutes, %s chunks, %s turns; peak GPU %.1f GiB; matching %s",
                 duration / 60, len(completed), len(response["segments"]), peak, matching)


if __name__ == "__main__":
    main()
