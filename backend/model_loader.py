from functools import lru_cache
from .config import load_asset

@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    cfg = load_asset("config/shared_vlm_config.json")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the original BF16 research configuration.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16.")
    processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg["model_id"], revision=cfg["model_revision"], torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.eval()
    return torch, model, processor, process_vision_info
