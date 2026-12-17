"""Small public CPU models, downloaded at image build time with fixed hashes."""
from pathlib import Path
import hashlib
import urllib.request

ASSETS = {
    # Pinned to a Hugging Face revision: sherpa-onnx replaced the file behind its
    # GitHub release URL on 2026-12-07 with a different, unexplained export.
    "campplus.onnx": (
        "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/"
        "3b5eb92b942ace929e479b6987108d291438547f/wespeaker_en_voxceleb_CAM%2B%2B.onnx",
        "c46fad10b5f81e1aa4a60c162714208577093655076c5450f8c469e522ec54ef"),
    "silero.onnx": (
        "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx",
        "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"),
}
MODEL_DIR = Path(__file__).with_name("models")


def download():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        path = MODEL_DIR / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            path.unlink()
            raise RuntimeError(f"Checksum mismatch: {name}")


if __name__ == "__main__":
    download()
