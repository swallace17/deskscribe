"""One recording per process; sequential chunks bound GPU use for long meetings."""
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from audio_chunks import SileroVAD, chunk_by_vad, vad_speech_ranges
from backends import BACKENDS
from format_transcript import format_transcript
from long_audio import SAMPLE_RATE, transcribe_chunks
from model_assets import MODEL_DIR

MAX_DURATION = 12 * 3600


def main():
    import numpy as np
    from speaker_matching import SpeakerEmbedder, match_speakers

    backend = BACKENDS[sys.argv[1]]
    source, result_path = sys.argv[2], Path(sys.argv[3])
    language = sys.argv[4] if len(sys.argv) > 4 else ""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    runtime = backend.load()
    runtime.preflight()
    chunk_target, chunk_max = backend.chunk_limits()
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", source,
    ], check=True, capture_output=True, text=True, timeout=30)
    duration = float(probe.stdout.strip())
    if not 0 < duration <= MAX_DURATION:
        raise RuntimeError("Recordings must be between zero and 12 hours; no audio was truncated")
    # Disk-backed mono PCM avoids loading an entire multi-hour recording into RAM.
    pcm = result_path.with_suffix(".f32")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", source, "-vn",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", str(pcm)],
                   check=True, timeout=1800)
    audio = np.memmap(pcm, dtype="<f4", mode="r")
    duration = len(audio) / SAMPLE_RATE
    if not 0 < duration <= MAX_DURATION:
        raise RuntimeError("Decoded audio exceeds the 12-hour limit")
    if duration > chunk_max:
        speech = vad_speech_ranges(audio, SAMPLE_RATE, SileroVAD(str(MODEL_DIR / "silero.onnx")))
        ranges = chunk_by_vad(len(audio), SAMPLE_RATE, speech, target_s=chunk_target, max_s=chunk_max)
    else:
        # Keep the previously validated short-recording path intact.
        speech, ranges = [(0, len(audio))], [(0, len(audio))]
    logging.info("Processing %.1f minutes in %s planned chunks with %s",
                 duration / 60, len(ranges), backend.model_id)
    with runtime.session() as (infer, capacity_errors, cleanup):
        segments, completed = transcribe_chunks(audio, ranges, speech, infer,
            capacity_errors=capacity_errors, cleanup=cleanup)
    matching = {}
    if len(completed) > 1:
        matching = match_speakers(audio, segments, SpeakerEmbedder(MODEL_DIR / "campplus.onnx"))
    response = format_transcript({"segments": segments, "language": language or "en"})
    response.update(duration=duration, chunks=completed, speaker_matching=matching)
    estimated = sum(1 for s in segments if s.get("estimated_time"))
    if estimated:
        response["estimated_timestamp_segments"] = estimated
    result_path.write_text(json.dumps(response, allow_nan=False))
    logging.info("Completed %.1f minutes, %s chunks, %s turns; matching %s",
                 duration / 60, len(completed), len(response["segments"]), matching)


if __name__ == "__main__":
    main()
