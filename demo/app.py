"""Interactive demo: upload a photo/crop of an object, get its state from both models + the agent's action.

    pip install gradio
    python -m demo.app --ckpt outputs/resnet18_none_seed0.pt
Then open the local URL printed in the terminal.
"""
import argparse

import gradio as gr
import torch
import yaml
from transformers import CLIPModel, CLIPProcessor

from src.agent import decide
from src.baseline_clip import PROMPTS
from src.dataset import ID_TO_STATE
from src.train_classifier import build_model, build_transform

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/config.yaml")
ap.add_argument("--ckpt", required=True, help="trained ResNet-18 checkpoint (.pt)")
ap.add_argument("--share", action="store_true")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
device = "cuda" if torch.cuda.is_available() else "cpu"

clip = CLIPModel.from_pretrained(cfg["clip_model"]).to(device).eval()
clip_proc = CLIPProcessor.from_pretrained(cfg["clip_model"])
resnet = build_model()
resnet.load_state_dict(torch.load(args.ckpt, map_location=device))
resnet.to(device).eval()
tf = build_transform("none", cfg["image_size"], False)


@torch.no_grad()
def run(image, object_class):
    if image is None:
        return "Upload an image first.", {}, {}
    img = image.convert("RGB")
    inputs = clip_proc(text=list(PROMPTS[object_class]), images=img, return_tensors="pt", padding=True).to(device)
    clip_p = clip(**inputs).logits_per_image.softmax(-1)[0].cpu().tolist()
    res_p = torch.softmax(resnet(tf(img).unsqueeze(0).to(device)), -1)[0].cpu().tolist()
    state = ID_TO_STATE[int(torch.tensor(res_p).argmax())]
    action = decide(object_class, state)
    pretty = lambda p: {ID_TO_STATE[i]: float(v) for i, v in enumerate(p)}
    return f"Agent action: {action}  (perceived state: {state})", pretty(clip_p), pretty(res_p)


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="pil", label="Object photo / crop"),
            gr.Dropdown(list(PROMPTS), value="door", label="Object class")],
    outputs=[gr.Textbox(label="Agent decision (uses the trained model)"),
             gr.Label(label="CLIP zero-shot (baseline)"),
             gr.Label(label="ResNet-18 fine-tuned (proposed)")],
    title="Escape Room: object-state recognition",
    description="Upload a frame or crop of a door, container, coffin lid or flashlight.",
)
demo.launch(share=args.share)
