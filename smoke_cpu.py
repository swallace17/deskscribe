"""Image-build check: both CPU inference engines and their shared libraries load."""
import numpy as np
from audio_chunks import SileroVAD
from model_assets import MODEL_DIR
from speaker_matching import SpeakerEmbedder, cluster_speakers


def main():
    vad = SileroVAD(str(MODEL_DIR / "silero.onnx"))
    assert len(vad.speech_probs(np.zeros(16000, dtype=np.float32))) > 0
    # Exercise inference, not just Python package imports.
    audio = np.random.default_rng(42).normal(0, .01, 32000).astype(np.float32)
    embedding = SpeakerEmbedder(MODEL_DIR / "campplus.onnx").embed(audio)
    assert len(embedding) > 0 and np.isfinite(embedding).all()
    mapping = cluster_speakers({(0, "A"): embedding, (1, "B"): embedding})
    assert mapping[(0, "A")] == mapping[(1, "B")]
    print("CPU VAD and speaker matching smoke check passed")


if __name__ == "__main__":
    main()
