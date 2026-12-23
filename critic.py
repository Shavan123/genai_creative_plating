import torch
from transformers import CLIPModel, CLIPProcessor

_model = None
_proc = None

#Function that adds clip score 
def clip_score(image, text: str) -> float:
    global _model, _proc
    if _model is None:
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda").eval()
        _proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    inputs = _proc(text=[text], images=image, return_tensors="pt",
                   padding=True, truncation=True).to("cuda")
    with torch.no_grad():
        return _model(**inputs).logits_per_image.item()
