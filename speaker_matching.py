"""Cross-chunk CAM++ matching, adapted from JacobLinCool/modal-vibevoice (MIT).

Embeddings stay in memory for this recording only; uncertain matches receive
separate labels. No voice database or personal identity inference is involved.
"""
from collections import defaultdict
import numpy as np


class SpeakerEmbedder:
    def __init__(self, model_path):
        import sherpa_onnx
        self.model = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(model_path), num_threads=2, provider="cpu", debug=False))
        if not self.model.dim:
            raise RuntimeError("Speaker embedding model did not load")

    def embed(self, waveform):
        stream = self.model.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=np.asarray(waveform, dtype=np.float32))
        stream.input_finished()
        if not self.model.is_ready(stream):
            raise ValueError("Insufficient speech for a speaker embedding")
        return np.asarray(self.model.compute(stream), dtype=np.float32)


def normalized(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Invalid speaker embedding")
    return vector / norm


def cluster_speakers(vectors, threshold=0.3):
    """Complete linkage prevents indirect merges of two speakers from one chunk."""
    keys = list(vectors)
    if not keys:
        return {}
    if len(keys) == 1:
        return {keys[0]: "global-0"}
    from sklearn.cluster import AgglomerativeClustering
    matrix = np.stack([normalized(vectors[k]) for k in keys])
    distance = np.clip(1 - matrix @ matrix.T, 0, 2)
    np.fill_diagonal(distance, 0)
    for i, (chunk, _) in enumerate(keys):
        for j, (other_chunk, _) in enumerate(keys):
            if i != j and chunk == other_chunk:
                distance[i, j] = 1e6
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed",
        linkage="complete", distance_threshold=threshold).fit_predict(distance)
    return {key: f"global-{label}" for key, label in zip(keys, labels)}


def match_speakers(audio_16k, segments, embedder):
    grouped = defaultdict(list)
    for segment in segments:
        if segment.get("speaker") is not None:
            grouped[(segment["chunk"], segment["speaker"])].append(segment)
    vectors = {}
    for key, turns in grouped.items():
        # Long, isolated turns are less likely to contain mixed voices. Bound
        # CPU work per local speaker, regardless of recording length.
        clips = []
        for turn in sorted(turns, key=lambda s: s["end"] - s["start"], reverse=True):
            start, end = turn["start"] + .15, turn["end"] - .15
            if end - start < 1.5:
                continue
            # Exclude overlapping diarization turns from other local speakers.
            if any(s["chunk"] == key[0] and s.get("speaker") != key[1]
                   and s["start"] < end and s["end"] > start for s in segments):
                continue
            wave = audio_16k[int(start * 16000):int(min(end, start + 20) * 16000)]
            clips.append(normalized(embedder.embed(wave)))
            if len(clips) >= 8:
                break
        if not clips:
            continue  # Preserve a unique local ID; never guess from text/order.
        array = np.stack(clips)
        center = normalized(array.mean(axis=0))
        distances = 1 - array @ center
        median = np.median(distances)
        mad = np.median(np.abs(distances - median))
        if len(array) >= 3 and mad > 1e-6:
            array = array[distances <= median + 3 * mad]
        vectors[key] = normalized(array.mean(axis=0))
    mapping = cluster_speakers(vectors)
    for segment in segments:
        local = segment.get("speaker")
        if local is not None:
            key = (segment["chunk"], local)
            segment["speaker"] = mapping.get(key, f"chunk-{key[0]}-speaker-{local}")
    return {"matched_local_speakers": len(vectors),
            "unmatched_local_speakers": len(grouped) - len(vectors)}
