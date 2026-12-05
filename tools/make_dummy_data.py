"""Generate a SYNTHETIC toy dataset to smoke-test the pipeline before real Unity data exists.

Do NOT report results from this data. It only checks that the code runs end to end.
    python tools/make_dummy_data.py
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOMS = ["Room_1_Start", "Room_2_Kitchen", "Room_3_Storage", "Room_4_Bedroom", "Room_5_Basement",
         "Room_6_Library", "Room_7_LivingRoom", "Room_8_Abondened", "Room_9_Junction"]
CLASSES = ["door", "container"]
random.seed(0)
np.random.seed(0)

out = Path("data")
(out / "frames").mkdir(parents=True, exist_ok=True)
lines, idx = [], 0
for room in ROOMS:
    base = random.randint(80, 140)
    for lighting in ["normal", "dark"]:
        for _ in range(40):
            cls = random.choice(CLASSES)
            state = random.choice(["open", "closed"])
            scale = 1.0 if lighting == "normal" else 0.3
            img = Image.new("RGB", (320, 240), tuple(int(base * scale) for _ in range(3)))
            d = ImageDraw.Draw(img)
            w, h = random.randint(50, 90), random.randint(90, 150)
            x, y = random.randint(10, 320 - w - 10), random.randint(10, 240 - h - 10)
            body = (130, 85, 40) if cls == "door" else (90, 90, 140)
            body = tuple(int(c * scale) for c in body)
            d.rectangle([x, y, x + w, y + h], fill=body)
            if state == "open":
                d.rectangle([x + 8, y + 8, x + w - 8, y + h - 8], fill=(10, 10, 10))
            arr = np.array(img).astype(np.int16) + np.random.randint(-10, 10, (240, 320, 3))
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            name = f"frames/{idx:06d}.png"
            img.save(out / name)
            lines.append(json.dumps({"image": name, "object_class": cls, "state": state,
                                     "bbox": [x, y, x + w, y + h], "room": room,
                                     "lighting": lighting, "instance": f"dummy_{cls}"}))
            idx += 1
(out / "annotations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {idx} dummy frames")
