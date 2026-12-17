"""Microsoft VibeVoice-ASR in-process through its upstream Transformers implementation."""
from contextlib import contextmanager
import gc
import logging

from format_transcript import parse_vibevoice
from long_audio import ChunkTooLarge, SAMPLE_RATE

REPO = "microsoft/VibeVoice-ASR"
REVISION = "d0c9efdb8d614685062c04425d91e01b6f37d944"
TOKENIZER = "Qwen/Qwen2.5-7B"


def download():
    """Seed the persistent HF cache without downloading Qwen's language-model weights."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    snapshot_download(REPO, revision=REVISION)
    AutoTokenizer.from_pretrained(TOKENIZER)


def preflight():
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing an accidental CPU job")


@contextmanager
def session():
    import librosa
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    model_path = snapshot_download(REPO, revision=REVISION, local_files_only=True)
    processor = VibeVoiceASRProcessor.from_pretrained(
        model_path, language_model_pretrained_name=TOKENIZER)
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True).to("cuda").eval()

    def infer(wave):
        wave_24k = librosa.resample(np.asarray(wave), orig_sr=SAMPLE_RATE, target_sr=24000)
        inputs = processor(audio=[wave_24k], sampling_rate=24000, return_tensors="pt",
                           padding=True, add_generation_prompt=True)
        inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[1]
        output_limit = min(32768, 65536 - input_length)
        if output_limit < 1024:
            raise ChunkTooLarge("Insufficient output context")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=output_limit, do_sample=False,
                pad_token_id=processor.pad_id, eos_token_id=processor.tokenizer.eos_token_id)
        generated = output[0, input_length:]
        if len(generated) >= output_limit and generated[-1].item() != processor.tokenizer.eos_token_id:
            raise ChunkTooLarge("Output limit reached")
        return parse_vibevoice(processor.decode(generated, skip_special_tokens=True), len(wave) / SAMPLE_RATE)

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()

    try:
        yield infer, (torch.OutOfMemoryError, ChunkTooLarge), cleanup
    finally:
        logging.info("Peak GPU allocation %.1f GiB", torch.cuda.max_memory_allocated() / 2**30)
        del model, processor
        cleanup()  # CPU speaker matching does not need the GPU model resident.
