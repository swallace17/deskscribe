"""Seed the persistent HF cache without downloading Qwen's language-model weights."""
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from worker import MODEL_REVISION

if __name__ == "__main__":
    snapshot_download("microsoft/VibeVoice-ASR", revision=MODEL_REVISION)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
    print("VibeVoice weights and Qwen tokenizer are cached")
