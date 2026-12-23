import gc
import torch
from diffusers import AutoPipelineForText2Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# Pre-trained model IDs fetched from Hugging Face Hub
VLM_LLM_MODEL_ID = "Qwen/Qwen3.5-2B"
IMAGE_MODEL_ID = "stabilityai/sdxl-turbo"

# Shared variables caches to avoid reloading weights every call
_vlm_model = None
_vlm_processor = None
_sd_pipe = None


def get_device() -> str:
    """Returns 'cuda' when a GPU is available, otherwise falls back to 'cpu' with a warning."""
    if torch.cuda.is_available():
        return "cuda"
    print("WARNING: CUDA GPU not detected! In Colab, go to Runtime -> Change runtime type -> T4 GPU.")
    return "cpu"


def get_qwen_vlm():
    """Loads and caches Qwen/Qwen3.5-2B for both text planning and image judging."""
    global _vlm_model, _vlm_processor
    if _vlm_model is None or _vlm_processor is None:
        device = get_device()
        # Use float16 on CUDA to fit comfortably alongside SDXL-Turbo on a 15 GB T4 GPU, CPU stays on float32 for compatibility
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading {VLM_LLM_MODEL_ID} onto {device} ({dtype})...")
        # Handles text tokenization and image preprocessing for Qwen
        _vlm_processor = AutoProcessor.from_pretrained(VLM_LLM_MODEL_ID)
        # Load Qwen weights and put it on GPU when CUDA is available
        _vlm_model = AutoModelForImageTextToText.from_pretrained(
            VLM_LLM_MODEL_ID,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        # Set eval mode since the model is only used for zero-shot inference
        _vlm_model.eval()
    return _vlm_model, _vlm_processor


def get_sdxl_turbo():
    """Loads and caches stabilityai/sdxl-turbo for 4-step local rendering."""
    global _sd_pipe
    if _sd_pipe is None:
        device = get_device()
        print(f"Loading {IMAGE_MODEL_ID} onto {device}...")
        if device == "cuda":
            # Pull pre-converted float16 weights
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                IMAGE_MODEL_ID,
                torch_dtype=torch.float16,
                variant="fp16",
            ).to("cuda")
        else:
            # CPU fallback uses full float32
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                IMAGE_MODEL_ID,
                torch_dtype=torch.float32,
            )
        # Turn off per step progress bars so batch logs stay readable
        _sd_pipe.set_progress_bar_config(disable=True)
    return _sd_pipe


def unload_all_models():
    """Frees GPU VRAM if needed."""
    global _vlm_model, _vlm_processor, _sd_pipe
    _vlm_model = None
    _vlm_processor = None
    _sd_pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()