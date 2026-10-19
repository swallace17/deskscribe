import unittest
import numpy as np
from audio_chunks import chunk_by_vad
from format_transcript import format_transcript
from long_audio import ChunkTooLarge, SAMPLE_RATE, transcribe_chunks
from speaker_matching import cluster_speakers, match_speakers


class VirtualAudio:
    def __getitem__(self, item):
        return range(item.start, item.stop)


class LongAudioTests(unittest.TestCase):
    def test_two_hours_have_full_contiguous_coverage_and_absolute_timestamps(self):
        total = 2 * 3600 * SAMPLE_RATE
        ranges = chunk_by_vad(total, SAMPLE_RATE, [(0, total)], 1800, 2100)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], total)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))
        self.assertTrue(all(e - s <= 2100 * SAMPLE_RATE for s, e in ranges))
        seen = []
        def infer(wave):
            seen.append((wave.start, wave.stop))
            return [{"start": 0, "end": len(wave) / SAMPLE_RATE,
                     "speaker": "0", "text": "A complete section."}]
        segments, chunks = transcribe_chunks(VirtualAudio(), ranges, [(0, total)], infer)
        self.assertEqual(seen, ranges)
        self.assertEqual(segments[-1]["end"], 7200)
        self.assertEqual(len(chunks), len(ranges))
        self.assertTrue(any(s["start"] >= 3600 for s in segments))

    def test_chunker_prefers_a_silence_gap_without_losing_audio(self):
        ranges = chunk_by_vad(3000, 1, [(0, 890), (910, 3000)], 900, 1200)
        self.assertEqual(ranges[0], (0, 900))
        self.assertEqual(sum(e - s for s, e in ranges), 3000)

    def test_capacity_failure_retries_smaller_chunks_with_correct_offsets(self):
        total = 120 * SAMPLE_RATE
        attempts, cleanup = [], []
        def infer(wave):
            attempts.append(len(wave))
            if len(wave) > 60 * SAMPLE_RATE:
                raise ChunkTooLarge("mock GPU OOM")
            return [{"start": 0, "end": len(wave) / SAMPLE_RATE,
                     "speaker": "0", "text": "Complete."}]
        segments, chunks = transcribe_chunks(VirtualAudio(), [(0, total)], [(0, total)], infer,
                                            cleanup=lambda: cleanup.append(True))
        self.assertEqual(len(cleanup), 1)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([(s["start"], s["end"]) for s in segments], [(0, 60), (60, 120)])

    def test_failure_in_final_chunk_does_not_return_a_partial_transcript(self):
        total = 120 * SAMPLE_RATE
        def infer(wave):
            if wave.start:
                raise ValueError("Malformed output")
            return [{"start": 0, "end": 60, "speaker": "0", "text": "First half."}]
        with self.assertRaises(ValueError):
            transcribe_chunks(VirtualAudio(), [(0, total//2), (total//2, total)], [(0, total)], infer)

    def test_silence_is_skipped_and_does_not_shift_speech(self):
        total = 7200 * SAMPLE_RATE
        speech_start = 7100 * SAMPLE_RATE
        def infer(wave):
            return [{"start": .3, "end": .5, "speaker": "A", "text": "Here."}]
        segments, chunks = transcribe_chunks(VirtualAudio(), [(0, total//2), (total//2, total)],
            [(speech_start, speech_start + SAMPLE_RATE)], infer)
        self.assertEqual(len(chunks), 1)
        self.assertAlmostEqual(segments[0]["start"], 7100)

    def test_swapped_local_speaker_numbers_match_by_voice(self):
        audio = np.repeat(np.array([1, -1, -1, 1], dtype=np.float32), 4 * SAMPLE_RATE)
        segments = [dict(start=i*4, end=(i+1)*4, chunk=i//2,
                         speaker=str([0, 1, 7, 4][i]), text=str(i)) for i in range(4)]
        class Embedder:
            def embed(self, wave):
                return np.array([1, 0]) if wave.mean() > 0 else np.array([0, 1])
        match_speakers(audio, segments, Embedder())
        self.assertEqual(segments[0]["speaker"], segments[3]["speaker"])
        self.assertEqual(segments[1]["speaker"], segments[2]["speaker"])
        self.assertNotEqual(segments[0]["speaker"], segments[1]["speaker"])
        text = format_transcript({"segments": segments})["text"]
        self.assertIn("Speaker 1\n3", text)
        self.assertIn("Speaker 2\n1 2", text)

    def test_same_chunk_speakers_cannot_merge_even_via_another_chunk(self):
        mapping = cluster_speakers({(0, "A"): np.array([1., 0]),
            (0, "B"): np.array([1., .01]), (1, "X"): np.array([1., .005])})
        self.assertNotEqual(mapping[(0, "A")], mapping[(0, "B")])

    def test_brief_speakers_keep_distinct_ids_instead_of_guessing(self):
        segments = [dict(start=0, end=.5, speaker="0", chunk=0, text="Yes."),
                    dict(start=1, end=1.5, speaker="0", chunk=1, text="No.")]
        class Embedder:
            def embed(self, wave):
                raise AssertionError("Brief audio should not be embedded")
        stats = match_speakers(np.zeros(2 * SAMPLE_RATE), segments, Embedder())
        self.assertEqual(stats["unmatched_local_speakers"], 2)
        self.assertNotEqual(segments[0]["speaker"], segments[1]["speaker"])


if __name__ == "__main__":
    unittest.main()
