#!/usr/bin/env python3
import json
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--images-dir", default="/opt/data/batik", help="Images root (contains subfolders)")
parser.add_argument("--features-dir", default="/opt/data/batik-dc-ae", help="Features root")
parser.add_argument("--out", default="/opt/data/batik-dc-ae/dataset.json", help="Output dataset.json path")
parser.add_argument("--default-label", type=int, default=0, help="Fallback label if parent folder can't be parsed as int")
args = parser.parse_args()

images_root = Path(args.images_dir)
features_root = Path(args.features_dir)
out_path = Path(args.out)

supported_feat = {'.npy'}

labels = []
label_map = {}
next_label = 0
missing_images = []

# optional: build image basename map to require pairing (skip this block to include all features)
images_map = {p.relative_to(images_root).with_suffix('').as_posix(): p.relative_to(images_root).as_posix()
              for p in images_root.rglob("*") if p.is_file()}

for p in sorted(features_root.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in supported_feat:
        continue
    rel = p.relative_to(features_root).as_posix()
    parent = Path(rel).parent.name
    try:
        lbl = int(parent.lstrip("0")) if parent.lstrip("0") != "" else int(parent)
    except Exception:
        if parent not in label_map:
            label_map[parent] = next_label
            next_label += 1
        lbl = label_map[parent]
    # optional image existence check by basename:
    # base = Path(rel).with_suffix('').as_posix()
    # if base not in images_map:
    #     missing_images.append(rel)
    #     continue
    labels.append([rel, int(lbl)])

print(f"Found {len(labels)} entries. (skipped {len(missing_images)} missing images)")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump({"labels": labels}, f, indent=2)
print("Wrote dataset.json to", out_path)