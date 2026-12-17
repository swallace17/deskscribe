"""Speech-model backends. One image may include several; one model loads per request."""
import importlib
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str
    model_id: str
    module: str
    env_prefix: str

    def chunk_limits(self):
        target = int(os.environ.get(f"{self.env_prefix}_CHUNK_TARGET_SECONDS", "1800"))
        maximum = int(os.environ.get(f"{self.env_prefix}_CHUNK_MAX_SECONDS", "2100"))
        if not 60 <= target <= maximum <= 3300:
            raise RuntimeError("Chunk settings must satisfy 60 <= target <= maximum <= 3300 seconds")
        return target, maximum

    def load(self):
        return importlib.import_module(self.module)


BACKENDS = {backend.name: backend for backend in (
    Backend("vibevoice", "vibevoice-asr", "backend_vibevoice", "VIBEVOICE"),
    Backend("nemotron", "nemotron-3.5-transcribe", "backend_nemotron", "NEMOTRON"),
)}


def enabled_backends():
    """The image build records which backend runtimes it installed."""
    names = os.environ.get("DESKSCRIBE_BACKENDS", ",".join(BACKENDS))
    selected = [name.strip() for name in names.split(",") if name.strip()]
    unknown = set(selected) - set(BACKENDS)
    if unknown or not selected:
        raise RuntimeError(f"DESKSCRIBE_BACKENDS must list some of: {', '.join(BACKENDS)}")
    return [BACKENDS[name] for name in selected]


def backend_for_model(model_id):
    return next((b for b in enabled_backends() if b.model_id == model_id), None)
