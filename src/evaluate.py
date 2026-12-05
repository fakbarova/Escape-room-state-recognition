"""Evaluate a method on the held-out test rooms.

    python -m src.evaluate --method clip
    python -m src.evaluate --method resnet --ckpt outputs/resnet18_none_seed0.pt --tag none
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.agent import simulate_routes
from src.dataset import ID_TO_STATE, load_records, split_records


def metrics(y, p):
    y, p = np.array(y), np.array(p)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
    }


def grouped(records, preds, key):
    groups = defaultdict(lambda: ([], []))
    for r, p in zip(records, preds):
        groups[r[key]][0].append(r["label"])
        groups[r[key]][1].append(int(p))
    return {k: metrics(*v) for k, v in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--method", required=True, choices=["clip", "resnet"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tag", default=None, help="name used in output files")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    records = split_records(load_records(cfg["annotations"], cfg["data_dir"]), cfg)[args.split]
    if not records:
        raise SystemExit("Empty split - check room names in configs/config.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.method == "clip":
        from src.baseline_clip import predict_clip
        preds = predict_clip(records, cfg, device)
        tag = args.tag or "clip_zeroshot"
    else:
        from src.train_classifier import predict_resnet
        if not args.ckpt:
            raise SystemExit("--ckpt is required for --method resnet")
        preds = predict_resnet(records, cfg, args.ckpt, device)
        tag = args.tag or "resnet"

    y = [r["label"] for r in records]
    result = {
        "method": tag,
        "split": args.split,
        "overall": metrics(y, preds),
        "by_lighting": grouped(records, preds, "lighting"),
        "by_class": grouped(records, preds, "object_class"),
        "by_room": grouped(records, preds, "room"),
        "confusion_matrix(rows=true closed/open, cols=pred)": confusion_matrix(y, preds, labels=[0, 1]).tolist(),
        "agent_route_proxy": simulate_routes(records, preds, ID_TO_STATE),
    }

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out / f"results_{tag}_{args.split}.json", "w"), indent=2)

    with open(out / f"failures_{tag}_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "object_class", "room", "lighting", "true_state", "pred_state"])
        for r, p in zip(records, preds):
            if int(p) != r["label"]:
                w.writerow([r["image"], r["object_class"], r["room"], r["lighting"], r["state"], ID_TO_STATE[int(p)]])

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
