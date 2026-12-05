"""Proposed method: fine-tune an ImageNet-pretrained ResNet-18 on object crops.

Usage:
    python -m src.train_classifier --aug none      # main comparison
    python -m src.train_classifier --aug lighting  # ablation: lighting augmentation
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

from src.dataset import StateCropDataset, load_records, split_records

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transform(aug, size, train):
    ops = []
    if train and aug in ("basic", "lighting"):
        ops += [transforms.RandomResizedCrop(size, scale=(0.8, 1.0))]
    else:
        ops += [transforms.Resize((size, size))]
    if train and aug in ("basic", "lighting"):
        ops += [transforms.RandomHorizontalFlip()]
    if train and aug == "lighting":
        ops += [transforms.ColorJitter(brightness=(0.2, 1.5), contrast=0.4, saturation=0.3)]
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_resnet(records, cfg, ckpt_path, device="cpu"):
    model = build_model()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()
    ds = StateCropDataset(records, cfg["crop_margin"], build_transform("none", cfg["image_size"], False))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=cfg["train"]["num_workers"])
    preds = []
    for x, _ in tqdm(loader, desc="ResNet-18 predict"):
        preds += model(x.to(device)).argmax(1).cpu().tolist()
    return np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--aug", default="none", choices=["none", "basic", "lighting"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tcfg = cfg["train"]
    seed = tcfg["seed"] if args.seed is None else args.seed
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_records(cfg["annotations"], cfg["data_dir"])
    split = split_records(records, cfg)
    print({k: len(v) for k, v in split.items()})
    if not split["train"] or not split["val"]:
        raise SystemExit("Empty train/val split - check room names in configs/config.yaml")

    size = cfg["image_size"]
    train_ds = StateCropDataset(split["train"], cfg["crop_margin"], build_transform(args.aug, size, True))
    val_ds = StateCropDataset(split["val"], cfg["crop_margin"], build_transform("none", size, False))
    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=tcfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=tcfg["num_workers"])

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"resnet18_{args.aug}_seed{seed}.pt"
    best, history = -1.0, []
    for epoch in range(tcfg["epochs"]):
        model.train()
        for x, y in tqdm(train_loader, desc=f"epoch {epoch + 1}/{tcfg['epochs']}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                total += len(y)
        val_acc = correct / total
        history.append({"epoch": epoch + 1, "val_acc": val_acc})
        print(f"epoch {epoch + 1}: val_acc={val_acc:.4f}")
        if val_acc > best:  # model selection uses VAL rooms only, never test rooms
            best = val_acc
            torch.save(model.state_dict(), ckpt)
    json.dump({"best_val_acc": best, "history": history, "aug": args.aug, "seed": seed},
              open(out_dir / f"train_log_{args.aug}_seed{seed}.json", "w"), indent=2)
    print("saved", ckpt)


if __name__ == "__main__":
    main()
