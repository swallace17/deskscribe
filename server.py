"""Authenticated OpenAI-compatible endpoint for Riffado's custom provider."""
import asyncio
import json
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backends import backend_for_model, enabled_backends

app = FastAPI(title="deskscribe transcription API")
auth = HTTPBearer(auto_error=False)
gpu_lock = asyncio.Lock()


def authenticated(credentials: HTTPAuthorizationCredentials | None = Depends(auth)):
    expected = os.environ.get("TRANSCRIPTION_API_KEY", "")
    if not expected:
        raise HTTPException(503, "Service API key is not configured")
    if credentials is None or not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(401, "Invalid API key")


@app.get("/health")
def health():
    return {"status": "running", "busy": gpu_lock.locked()}


@app.get("/v1/models", dependencies=[Depends(authenticated)])
def models():
    return {"object": "list", "data": [
        {"id": backend.model_id, "object": "model", "owned_by": "local"} for backend in enabled_backends()]}


def run_worker(backend, audio_path, output_path, language):
    try:
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("worker.py")), backend.name,
             str(audio_path), str(output_path), language or ""],
            timeout=6 * 3600, check=True, stdout=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Transcription exceeded six hours of processing time") from exc
    except subprocess.CalledProcessError as exc:
        logging.error("%s worker exited with code %s", backend.model_id, exc.returncode)
        raise HTTPException(502, "Transcription failed; inspect the service logs") from exc
    return json.loads(output_path.read_text())


@app.post("/v1/audio/transcriptions", dependencies=[Depends(authenticated)])
async def transcribe(
    file: UploadFile = File(...), model: str = Form(...),
    language: str | None = Form(None), response_format: str = Form("verbose_json"),
):
    backend = backend_for_model(model)
    if backend is None:
        offered = ", ".join(b.model_id for b in enabled_backends())
        raise HTTPException(400, f"Use one of these models: {offered}")
    if response_format not in {"json", "verbose_json", "text"}:
        raise HTTPException(400, "Use json, verbose_json, or text")
    # Reject concurrent jobs instead of allowing an unbounded desktop GPU queue.
    if gpu_lock.locked():
        raise HTTPException(429, "Transcription is busy; retry later")
    async with gpu_lock:
        with tempfile.TemporaryDirectory(prefix="deskscribe-") as tmp:
            audio_path = Path(tmp) / "audio"
            output_path = Path(tmp) / "result.json"
            size = 0
            with audio_path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 1024 * 1024 * 1024:
                        raise HTTPException(413, "Maximum audio upload is 1 GiB")
                    output.write(chunk)
            if not size:
                raise HTTPException(400, "Audio upload is empty")
            # Shield the worker so disconnects cannot release the GPU lock early.
            job = asyncio.create_task(asyncio.to_thread(run_worker, backend, audio_path, output_path, language))
            try:
                result = await asyncio.shield(job)
            except asyncio.CancelledError:
                await job
                raise
    if response_format == "text":
        return PlainTextResponse(result["text"])
    return result if response_format == "verbose_json" else {"text": result["text"]}
