"""Dataset loading, room-based splitting and object cropping.

Annotation format (one JSON object per line in data/annotations.jsonl):
{"image": "frames/000001.png", "object_class": "door", "state": "open",
 "bbox": [x1, y1, x2, y2], "room": "Room_3_Storage", "lighting": "normal",
 "instance": "DoorPivot_Room_3"}

State names: "open"/"closed" (flashlight may use "on"/"off"; on -> open).
"""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

STATE_ALIASES = {"on": "open", "off": "closed"}
STATE_TO_ID = {"closed": 0, "open": 1}
ID_TO_STATE = {v: k for k, v in STATE_TO_ID.items()}


def normalize_state(state):
    state = state.strip().lower()
    return STATE_ALIASES.get(state, state)


def load_records(annotations_path, data_dir):
    records = []
    with open(annotations_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["state"] = normalize_state(r["state"])
            r["label"] = STATE_TO_ID[r["state"]]
            r["image_path"] = str(Path(data_dir) / r["image"])
            records.append(r)
    return records


def split_records(records, cfg):
    """Split by ROOM (not by random frame) so test scenes are truly unseen."""
    s = cfg["splits"]
    train_rooms, val_rooms, test_rooms = set(s["train_rooms"]), set(s["val_rooms"]), set(s["test_rooms"])
    if (train_rooms & val_rooms) or (train_rooms & test_rooms) or (val_rooms & test_rooms):
        raise ValueError("train/val/test rooms must not overlap")
    train_light = set(s["train_lightings"])
    split = {
        "train": [r for r in records if r["room"] in train_rooms and r["lighting"] in train_light],
        "val": [r for r in records if r["room"] in val_rooms and r["lighting"] in train_light],
        "test": [r for r in records if r["room"] in test_rooms],
    }
    return split


def crop_object(img, bbox, margin):
    w, h = img.size
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - margin * bw))
    y1 = max(0, int(y1 - margin * bh))
    x2 = min(w, int(x2 + margin * bw))
    y2 = min(h, int(y2 + margin * bh))
    return img.crop((x1, y1, x2, y2))


def load_crop(record, margin):
    img = Image.open(record["image_path"]).convert("RGB")
    return crop_object(img, record["bbox"], margin)


class StateCropDataset(Dataset):
    def __init__(self, records, margin, transform):
        self.records = records
        self.margin = margin
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        crop = load_crop(r, self.margin)
        return self.transform(crop), r["label"]
