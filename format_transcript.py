"""Embed speaker labels in text: Riffado discards ordinary segment metadata."""


def format_transcript(result):
    speakers = {}
    turns = []
    for segment in result.get("segments", []):
        words = segment.get("words") or []
        # Fall back to segment text when alignment did not produce usable words.
        units = words if words and any(w.get("word", "").strip() for w in words) else [
            {"word": segment.get("text", ""), **{
                k: segment[k] for k in ("speaker", "start", "end") if k in segment
            }}
        ]
        for unit in units:
            text = unit.get("word", "").strip()
            if not text:
                continue
            # An unassigned word remains unknown rather than inheriting a possibly
            # wrong segment speaker across a speaker boundary.
            raw = unit.get("speaker")
            if raw is None:
                label = "Unknown speaker"
            else:
                label = speakers.setdefault(raw, f"Speaker {len(speakers) + 1}")
            start = float(unit.get("start", segment.get("start", 0)))
            end = float(unit.get("end", segment.get("end", start)))
            if turns and turns[-1]["speaker"] == label:
                turns[-1]["text"] += " " + text
                turns[-1]["end"] = end
            else:
                turns.append({"speaker": label, "start": start, "end": end, "text": text})
    for i, turn in enumerate(turns):
        turn["id"] = str(i)
    def timestamp(seconds):
        s = max(0, int(seconds))
        return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"
    text = "\n\n".join(
        f"[{timestamp(t['start'])}] {t['speaker']}\n{t['text']}" for t in turns
    )
    return {"text": text, "segments": turns, "language": result.get("language", "en")}


def parse_vibevoice(text, duration):
    """Parse the generated JSON without accepting partial or malformed transcripts."""
    import json
    import math
    # raw_decode handles brackets inside quoted speech correctly.
    start = text.find("[")
    if start < 0:
        raise ValueError("VibeVoice did not return a segment array")
    items, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(items, list) or not items:
        raise ValueError("VibeVoice returned no speech segments")
    segments = []
    for item in items:
        begin = float(item.get("Start time", item.get("Start", item.get("start_time", -1))))
        end = float(item.get("End time", item.get("End", item.get("end_time", -1))))
        speaker = item.get("Speaker ID", item.get("Speaker", item.get("speaker_id")))
        content = item.get("Content", item.get("text"))
        if not all(math.isfinite(t) for t in (begin, end)) or not 0 <= begin <= end <= duration + 2:
            raise ValueError("VibeVoice returned invalid timestamps")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("VibeVoice returned an empty speech segment")
        segments.append({"start": begin, "end": min(end, duration),
                         "speaker": None if speaker is None else str(speaker), "text": content})
    return segments
