"""Sequential chunk orchestration with absolute timestamps and bounded retries."""
import logging
from audio_chunks import chunk_by_vad

SAMPLE_RATE = 16000


class ChunkTooLarge(RuntimeError):
    pass


def speech_bounds(start, end, speech_ranges):
    speech = [(max(start, s), min(end, e)) for s, e in speech_ranges if s < end and e > start]
    if not speech:
        return None
    pad = int(.3 * SAMPLE_RATE)
    return max(start, speech[0][0] - pad), min(end, speech[-1][1] + pad)


def transcribe_chunks(audio, ranges, speech_ranges, infer, capacity_errors=(ChunkTooLarge,), cleanup=lambda: None):
    """A failed chunk is bisected; output is returned only after every chunk succeeds."""
    segments, completed = [], []

    def process(start, end):
        bounds = speech_bounds(start, end, speech_ranges)
        if bounds is None:
            return
        begin, finish = bounds
        retry = False
        try:
            result = infer(audio[begin:finish])
        except capacity_errors:
            retry = True
        # Leave the exception scope first so failed CUDA tensors can be freed.
        if retry:
            cleanup()
            if finish - begin < 60 * SAMPLE_RATE:
                raise ChunkTooLarge("Insufficient GPU/context capacity even for a short chunk")
            pieces = chunk_by_vad(finish - begin, SAMPLE_RATE,
                [(max(0, s - begin), min(finish - begin, e - begin)) for s, e in speech_ranges
                 if s < finish and e > begin],
                target_s=(finish - begin) / SAMPLE_RATE / 2,
                max_s=(finish - begin) / SAMPLE_RATE / 2)
            logging.warning("Splitting oversized %.1fs chunk into %s parts", (finish - begin) / SAMPLE_RATE, len(pieces))
            for s, e in pieces:
                process(begin + s, begin + e)
            return
        chunk = len(completed)
        for item in result:
            segments.append({**item, "start": item["start"] + begin / SAMPLE_RATE,
                             "end": item["end"] + begin / SAMPLE_RATE, "chunk": chunk})
        completed.append({"start": begin / SAMPLE_RATE, "end": finish / SAMPLE_RATE})
        logging.info("Finished chunk %s at %.1f minutes", chunk + 1, finish / SAMPLE_RATE / 60)

    for start, end in ranges:
        process(start, end)
    return segments, completed
