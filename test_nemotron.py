import base64
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
import backend_nemotron
from backend_nemotron import infer, parse_nemotron, request_body
from format_transcript import format_transcript
from long_audio import ChunkTooLarge, SAMPLE_RATE


def words(*items):
    return [{"word": w, "speaker": s, "start": a, "end": b} for w, s, a, b in items]


class NemotronParsingTests(unittest.TestCase):
    def test_turns_keep_transcript_order_and_take_times_from_their_words(self):
        text = "<spk:0> Hello there. <spk:1> Hi— how are you? <spk:0> Fine.<|im_end|>"
        alignment = {"error": None, "words": words(
            ("Hello", 0, .5, .8), ("there.", 0, .8, 1.2), ("Fine.", 0, 4.0, 4.4),
            ("Hi", 1, 1.5, 1.7), ("how", 1, 1.8, 2.0), ("are", 1, 2.0, 2.2), ("you?", 1, 2.2, 2.6))}
        segments = parse_nemotron(text, alignment, 5)
        self.assertEqual([(s["speaker"], s["text"], s["start"], s["end"]) for s in segments], [
            ("0", "Hello there.", .5, 1.2), ("1", "Hi— how are you?", 1.5, 2.6), ("0", "Fine.", 4.0, 4.4)])
        self.assertFalse(any(s.get("estimated_time") for s in segments))
        self.assertEqual(format_transcript({"segments": segments})["text"],
            "[00:00:00] Speaker 1\nHello there.\n\n[00:00:01] Speaker 2\nHi— how are you?\n\n"
            "[00:00:04] Speaker 1\nFine.")

    def test_unaligned_speaker_keeps_text_with_times_between_neighbours(self):
        text = "<spk:0> One two. <spk:1> Lost words here. <spk:0> Three."
        alignment = {"error": None, "words": words(
            ("One", 0, 1, 1.5), ("two.", 0, 1.5, 2), ("Three.", 0, 6, 7))}
        segments = parse_nemotron(text, alignment, 10)
        self.assertEqual(segments[1]["text"], "Lost words here.")
        self.assertEqual((segments[1]["start"], segments[1]["end"]), (2, 6))
        self.assertTrue(segments[1]["estimated_time"])
        self.assertNotIn("estimated_time", segments[2])

    def test_failed_alignment_spreads_turns_across_the_chunk(self):
        segments = parse_nemotron("<spk:0> abcd <spk:1> efghijkl", {"error": "alignment_failed"}, 12)
        self.assertEqual([(s["start"], s["end"]) for s in segments], [(0, 4), (4, 12)])
        self.assertTrue(all(s["estimated_time"] for s in segments))

    def test_untagged_transcript_is_one_speaker_and_leading_text_is_unknown(self):
        single = parse_nemotron("Just me.", {"error": None, "words": words(
            ("Just", 0, 0, .2), ("me.", 0, .2, .5))}, 1)
        self.assertEqual([(s["speaker"], s["end"]) for s in single], [("0", .5)])
        leading = parse_nemotron("Before. <spk:0> After.", {"error": "alignment_failed"}, 2)
        self.assertIsNone(leading[0]["speaker"])
        self.assertIn("Unknown speaker", format_transcript({"segments": leading})["text"])

    def test_empty_transcript_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_nemotron("<spk:0> <|im_end|>", {"error": None, "words": []}, 1)


class NemotronRequestTests(unittest.TestCase):
    def test_request_keeps_speaker_tags_and_sends_16khz_wav(self):
        body = request_body(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.assertFalse(body["skip_special_tokens"])
        self.assertTrue(body["mm_processor_kwargs"]["capture_ctc_timestamps"])
        self.assertNotIn("max_tokens", body)
        url = body["messages"][0]["content"][1]["audio_url"]["url"]
        with wave.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as audio:
            self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getnframes()),
                             (SAMPLE_RATE, 1, SAMPLE_RATE))

    def test_exhausted_output_is_a_capacity_error_for_a_smaller_retry(self):
        response = {"choices": [{"finish_reason": "length", "message": {"content": "<spk:0> la la"}}],
                    "ctc_timestamps": {"error": None, "words": []}}
        with self.assertRaises(ChunkTooLarge):
            infer("http://vllm", np.zeros(SAMPLE_RATE), post=lambda url, body: response)

    def test_missing_timestamp_middleware_fails_loudly(self):
        response = {"choices": [{"finish_reason": "stop", "message": {"content": "<spk:0> Hi."}}]}
        with self.assertRaises(RuntimeError):
            infer("http://vllm", np.zeros(SAMPLE_RATE), post=lambda url, body: response)


FAKE_VLLM = """#!PYTHON
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
open(os.environ["FAKE_VLLM_PIDFILE"], "w").write(str(os.getpid()))
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply({})
    def do_POST(self):
        json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply({"choices": [{"finish_reason": "stop", "message": {"content": "<spk:0> Hello."}}],
                    "ctc_timestamps": {"error": None, "words": [
                        {"word": "Hello.", "speaker": 0, "start": 0.1, "end": 0.4}]}})
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


class NemotronServerLifecycleTests(unittest.TestCase):
    def test_per_recording_server_answers_then_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable, pidfile = Path(tmp) / "vllm", Path(tmp) / "pid"
            executable.write_text(FAKE_VLLM.replace("PYTHON", sys.executable))
            executable.chmod(0o755)
            with patch.dict(os.environ, {"NEMOTRON_VLLM": str(executable),
                                          "FAKE_VLLM_PIDFILE": str(pidfile)}), \
                 patch("backend_nemotron.model_path", return_value=tmp):
                backend_nemotron.preflight()
                with backend_nemotron.session() as (infer_chunk, capacity_errors, cleanup):
                    segments = infer_chunk(np.zeros(SAMPLE_RATE, dtype=np.float32))
                    pid = int(pidfile.read_text())
            self.assertEqual([(s["speaker"], s["text"], s["start"]) for s in segments], [("0", "Hello.", .1)])
            self.assertEqual(capacity_errors, (ChunkTooLarge,))
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_server_finds_tools_installed_beside_vllm(self):
        with patch.dict(os.environ, {"NEMOTRON_VLLM": "/opt/nemotron/bin/vllm", "PATH": "/usr/bin"}):
            env = backend_nemotron.vllm_env()
        self.assertEqual(env["PATH"], "/opt/nemotron/bin" + os.pathsep + "/usr/bin")
        self.assertEqual(env["VLLM_PLUGINS"], "nemo_speechlm")

    def test_server_that_exits_during_startup_fails_the_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "vllm"
            executable.write_text("#!/bin/sh\nexit 3\n")
            executable.chmod(0o755)
            with patch.dict(os.environ, {"NEMOTRON_VLLM": str(executable)}), \
                 patch("backend_nemotron.model_path", return_value=tmp), \
                 self.assertRaisesRegex(RuntimeError, "code 3"):
                with backend_nemotron.session():
                    pass


if __name__ == "__main__":
    unittest.main()
