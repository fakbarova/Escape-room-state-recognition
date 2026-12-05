"""Print a markdown comparison table from outputs/results_*_test.json."""
import json
from pathlib import Path

import yaml

cfg = yaml.safe_load(open("configs/config.yaml"))
files = sorted(Path(cfg["output_dir"]).glob("results_*_test.json"))
if not files:
    raise SystemExit("No results found. Run src.evaluate first.")
results = [json.load(open(f)) for f in files]

lights = sorted({k for r in results for k in r["by_lighting"]})
print("| Method | Acc (all) | Macro-F1 | " + " | ".join(f"Acc ({l})" for l in lights) + " | Route success (k=5) |")
print("|---|---|---|" + "---|" * len(lights) + "---|")
for r in results:
    cells = [f"{r['by_lighting'][l]['accuracy']:.3f}" if l in r["by_lighting"] else "-" for l in lights]
    print(f"| {r['method']} | {r['overall']['accuracy']:.3f} | {r['overall']['macro_f1']:.3f} | "
          + " | ".join(cells) + f" | {r['agent_route_proxy']['route_success']:.3f} |")
