import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from format_transcript import format_transcript, parse_vibevoice
from server import app

MODEL = "vibevoice-asr"


class SpeakerTranscriptTests(unittest.TestCase):
    def test_speaker_changes_inside_segment_and_after_twenty_minutes(self):
        result = format_transcript({"language": "en", "segments": [
            {"start": 0, "end": 2, "words": [
                {"word": "Hello.", "start": 0, "end": 1, "speaker": "A"},
                {"word": "Hi!", "start": 1, "end": 2, "speaker": "B"},
            ]},
            {"start": 1800, "end": 1802, "text": "Still me.", "speaker": "A"},
            {"start": 1803, "end": 1804, "text": "Uncertain."},
        ]})
        self.assertEqual(result["text"],
            "[00:00:00] Speaker 1\nHello.\n\n"
            "[00:00:01] Speaker 2\nHi!\n\n"
            "[00:30:00] Speaker 1\nStill me.\n\n"
            "[00:30:03] Unknown speaker\nUncertain.")

    def test_unassigned_word_does_not_inherit_segment_majority_speaker(self):
        result = format_transcript({"segments": [{"start": 0, "end": 1,
            "speaker": "A", "words": [{"word": "uncertain"}]}]})
        self.assertIn("Unknown speaker", result["text"])

    def test_api_preserves_labels_in_riffado_text_field(self):
        result = {"text": "[00:00:01] Speaker 1\nHello.", "language": "en",
                  "segments": [{"speaker": "Speaker 1", "text": "Hello."}]}
        with tempfile.TemporaryDirectory() as tmp:
            token = Path(tmp) / "token"
            token.write_text("test-only")
            with patch.dict(os.environ, {"TRANSCRIPTION_API_KEY": "test-key",
                                          "HF_TOKEN_FILE": str(token)}), \
                 patch("server.run_worker", return_value=result), \
                 TestClient(app) as client:
                self.assertEqual(client.get("/v1/models").status_code, 401)
                headers = {"Authorization": "Bearer test-key"}
                self.assertEqual([m["id"] for m in client.get("/v1/models", headers=headers).json()["data"]],
                                 [MODEL, "nemotron-3.5-transcribe"])
                response = client.post("/v1/audio/transcriptions", headers=headers,
                    data={"model": MODEL, "response_format": "verbose_json"},
                    files={"file": ("meeting.mp3", b"mock-audio", "audio/mpeg")})
                self.assertEqual(response.status_code, 200)
                # This is the field Riffado persists; segment metadata alone is insufficient.
                self.assertEqual(response.json()["text"], result["text"])

    def test_models_route_to_backends_and_disabled_models_are_refused(self):
        result = {"text": "Hi.", "language": "en", "segments": []}
        headers = {"Authorization": "Bearer test-key"}
        upload = {"file": ("meeting.mp3", b"mock-audio", "audio/mpeg")}
        with patch.dict(os.environ, {"TRANSCRIPTION_API_KEY": "test-key",
                                      "DESKSCRIBE_BACKENDS": "nemotron"}), \
             patch("server.run_worker", return_value=result) as worker, \
             TestClient(app) as client:
            models = client.get("/v1/models", headers=headers).json()["data"]
            self.assertEqual([m["id"] for m in models], ["nemotron-3.5-transcribe"])
            response = client.post("/v1/audio/transcriptions", headers=headers, files=upload,
                                   data={"model": "nemotron-3.5-transcribe", "response_format": "text"})
            self.assertEqual(response.text, "Hi.")
            self.assertEqual(worker.call_args.args[0].name, "nemotron")
            response = client.post("/v1/audio/transcriptions", headers=headers, files=upload,
                                   data={"model": MODEL})
            self.assertEqual(response.status_code, 400)
            self.assertIn("nemotron-3.5-transcribe", response.json()["detail"])

    def test_vibevoice_json_with_quoted_brackets_preserves_speakers(self):
        segments = parse_vibevoice('[{"Start time":0,"End time":1,"Speaker ID":0,"Content":"Use [brackets]."},'
                                   '{"Start time":1,"End time":2,"Speaker ID":1,"Content":"Okay."}]', 2)
        text = format_transcript({"segments": segments})["text"]
        self.assertIn("Speaker 1\nUse [brackets].", text)
        self.assertIn("Speaker 2\nOkay.", text)

    def test_incomplete_model_output_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_vibevoice('[{"Start time":0,', 10)


if __name__ == "__main__":
    unittest.main()
