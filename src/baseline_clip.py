"""Baseline: zero-shot vision-language model (CLIP), no training on our data.

Receives exactly the same crops as the trained model. Only the model differs.
"""
import numpy as np
import torch
from tqdm import tqdm

from src.dataset import load_crop

# (closed/off prompt, open/on prompt) per object class
PROMPTS = {
    "door": ("a photo of a closed door", "a photo of an open door"),
    "container": ("a photo of a closed drawer or chest", "a photo of an open drawer or chest"),
    "coffin_lid": ("a photo of a closed coffin", "a photo of an open coffin"),
    "flashlight": ("a photo of a flashlight that is turned off", "a photo of a flashlight that is turned on"),
}


@torch.no_grad()
def predict_clip(records, cfg, device="cpu", batch_size=32):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(cfg["clip_model"]).to(device).eval()
    processor = CLIPProcessor.from_pretrained(cfg["clip_model"])

    text_feats = {}
    for cls, prompts in PROMPTS.items():
        inputs = processor(text=list(prompts), return_tensors="pt", padding=True).to(device)
        f = model.get_text_features(**inputs)
        text_feats[cls] = f / f.norm(dim=-1, keepdim=True)

    preds = []
    for i in tqdm(range(0, len(records), batch_size), desc="CLIP zero-shot"):
        batch = records[i : i + batch_size]
        crops = [load_crop(r, cfg["crop_margin"]) for r in batch]
        inputs = processor(images=crops, return_tensors="pt").to(device)
        img_f = model.get_image_features(**inputs)
        img_f = img_f / img_f.norm(dim=-1, keepdim=True)
        for r, f in zip(batch, img_f):
            logits = f @ text_feats[r["object_class"]].T
            preds.append(int(torch.argmax(logits).item()))
    return np.array(preds)
