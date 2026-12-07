# Object-State Recognition for a VR Escape Room (Computer Vision 4-COV-10-413)

**Research question.** Does a small model fine-tuned on automatically labelled frames from the game
recognise the state of interactive objects (door open/closed, drawer/chest open/closed, coffin lid,
flashlight on/off) better than a zero-shot vision-language model, when tested on **unseen rooms**
and **unseen (dark) lighting**? A rule-based agent then turns perceived states into actions.

> Status: code skeleton. All numbers in the paper must come from real runs of this repo.

## Experimental protocol
| Item | Choice |
|---|---|
| Data | Frames rendered from the Unity game; labels and 2D boxes come from the game itself |
| Baseline | CLIP ViT-B/32, zero-shot, class-specific text prompts (`src/baseline_clip.py`) |
| Proposed | ImageNet-pretrained ResNet-18 fine-tuned on object crops (`src/train_classifier.py`) |
| Ablation | Same model + lighting augmentation (`--aug lighting`) |
| Controlled comparison | Both methods get the **same ground-truth crops** and the **same test frames**; only the model differs |
| Held-out data | Split by **room** (config `splits`); test rooms are never used for training or model selection |
| Shift | Training uses only `normal` lighting; test rooms include `dark` frames |
| Metrics | Accuracy, macro-F1 (overall, per class, per lighting, per room), confusion matrix |
| Agent metric | Route success: fraction of random k=5 observation routes where every action is correct (proxy, not a live run) |
| Failure analysis | `outputs/failures_*.csv` lists every wrong prediction |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Collect data (Unity Editor on a PC)
1. Copy `unity/StateTarget.cs` and `unity/DatasetCapture.cs` into the project's `Assets/Scripts/`.
2. Add `StateTarget` to each door pivot / drawer / coffin lid / flashlight. Set `objectClass` and `roomName`
   (room names must match `configs/config.yaml`). Pose the object closed -> right-click the component ->
   *Capture closed pose*; pose it open -> *Capture open pose*.
3. Add a second `Camera` (not the VR rig) and an empty object with `DatasetCapture`. Assign the camera.
4. Press Play with `lightingLabel = normal`, `lightScale = 1`. Run again with `lightingLabel = dark`,
   `lightScale = 0.15`, pointing `outDir` to the same folder (annotations are appended).
5. Copy `CaptureOutput/frames` to `data/frames` and `annotations.jsonl` to `data/annotations.jsonl`.

Smoke test without Unity (synthetic toy data, **never report these numbers**):
```bash
python tools/make_dummy_data.py
```

## 2. Run experiments
```bash
python -m src.evaluate --method clip                                   # baseline
python -m src.train_classifier --aug none                              # proposed
python -m src.evaluate --method resnet --ckpt outputs/resnet18_none_seed0.pt --tag resnet_none
python -m src.train_classifier --aug lighting                          # ablation
python -m src.evaluate --method resnet --ckpt outputs/resnet18_lighting_seed0.pt --tag resnet_lighting
python -m src.summarize                                                # markdown results table
```
Repeat training with `--seed 1`, `--seed 2` and report mean and spread.

## 3. Demo
```bash
python -m demo.app --ckpt outputs/resnet18_none_seed0.pt
```
Opens a local web page: upload a door/container/coffin/flashlight image, see both models' predictions and the agent's action.

## Repository layout
```
configs/config.yaml        splits, classes, hyper-parameters
src/dataset.py             loading, room-based split, cropping
src/baseline_clip.py       zero-shot baseline
src/train_classifier.py    proposed model + training
src/evaluate.py            metrics, breakdowns, failure list, agent proxy
src/agent.py               decision rules + route simulation
src/summarize.py           results table
tools/make_dummy_data.py   synthetic smoke-test data
demo/app.py                Gradio demo
unity/                     data-capture scripts for the Unity Editor
```

## Team contributions
- Member 1: ... (e.g. Unity capture and dataset)
- Member 2: ... (e.g. models and training)
- Member 3: ... (e.g. baseline, evaluation, agent, paper)

## Reused work
- Unity escape-room game (from the AR/VR Systems and Applications course; authors: ...)
- CLIP (Radford et al., 2021), ResNet (He et al., 2016), PyTorch, torchvision, Hugging Face Transformers

## AI assistance disclosure
Claude (Anthropic) was used to draft the repository code, the Unity capture scripts and the README
structure, and to discuss the experimental design. All experiments were run, and all results verified,
by the team. (Edit this section to match what the team actually did.)
