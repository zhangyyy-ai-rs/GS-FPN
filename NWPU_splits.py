import glob
import json
import os
import random
import shutil
from collections import Counter

ROOT = "/workstation1/zhangy/wjj2/NWPU-VHR-10"
NAMES = [
    "airplane",
    "baseball diamond",
    "basketball court",
    "bridge",
    "ground track field",
    "harbor",
    "ship",
    "storage tank",
    "tennis court",
    "vehicle",
]

samples = []
for orig_split in ("train", "valid", "test"):
    for img_path in glob.glob(os.path.join(ROOT, orig_split, "images", "*")):
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(ROOT, orig_split, "labels", stem + ".txt")
        assert os.path.isfile(lbl_path), f"Missing label for {img_path}"
        img_id = int(fname.split("_")[0])
        cls_counts = Counter()
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_counts[int(parts[0])] += 1
        is_pos = sum(cls_counts.values()) > 0
        samples.append({
            "id": img_id,
            "img_name": fname,
            "lbl_name": stem + ".txt",
            "img_path": img_path,
            "lbl_path": lbl_path,
            "is_pos": is_pos,
            "cls_counts": dict(cls_counts),
        })

samples.sort(key=lambda x: (x["id"], x["img_name"]))
pos_samples = [s for s in samples if s["is_pos"]]
neg_samples = [s for s in samples if not s["is_pos"]]

assert len(samples) == 800, f"Expected 800 samples, got {len(samples)}"
assert len(pos_samples) == 650, f"Expected 650 positive samples, got {len(pos_samples)}"
assert len(neg_samples) == 150, f"Expected 150 negative samples, got {len(neg_samples)}"

SPLIT_QUOTAS = {
    "train": (447, 103),  # 550
    "val": (81, 19),      # 100
    "test": (122, 28),    # 150
}

splits_root = os.path.join(ROOT, "splits")
if os.path.exists(splits_root):
    shutil.rmtree(splits_root)
os.makedirs(splits_root, exist_ok=True)

summary = {}

for seed in (0, 1, 2):
    rng = random.Random(seed)
    pos_shuf = list(pos_samples)
    neg_shuf = list(neg_samples)
    rng.shuffle(pos_shuf)
    rng.shuffle(neg_shuf)

    p_idx = 0
    n_idx = 0
    seed_dir = os.path.join(splits_root, f"seed{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    seed_info = {}

    for split_name in ("train", "val", "test"):
        n_pos, n_neg = SPLIT_QUOTAS[split_name]
        chosen = pos_shuf[p_idx : p_idx + n_pos] + neg_shuf[n_idx : n_idx + n_neg]
        p_idx += n_pos
        n_idx += n_neg
        chosen.sort(key=lambda x: x["id"])

        img_dir = os.path.join(seed_dir, split_name, "images")
        lbl_dir = os.path.join(seed_dir, split_name, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        list_txt = os.path.join(seed_dir, f"{split_name}.txt")
        cls_total = Counter()
        with open(list_txt, "w", encoding="utf-8") as lf:
            for item in chosen:
                dst_img = os.path.join(img_dir, item["img_name"])
                dst_lbl = os.path.join(lbl_dir, item["lbl_name"])
                os.symlink(os.path.relpath(item["img_path"], img_dir), dst_img)
                os.symlink(os.path.relpath(item["lbl_path"], lbl_dir), dst_lbl)
                lf.write(dst_img + "\n")
                for k, v in item["cls_counts"].items():
                    cls_total[k] += v

        seed_info[split_name] = {
            "total": len(chosen),
            "pos": n_pos,
            "neg": n_neg,
            "boxes": sum(cls_total.values()),
            "per_class": {NAMES[i]: cls_total.get(i, 0) for i in range(10)},
        }

    assert p_idx == 650 and n_idx == 150

    yaml_content = (
        f"path: {seed_dir}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n\n"
        f"nc: 10\n"
        f"names:\n"
        + "".join(f"- {name}\n" for name in NAMES)
    )
    with open(os.path.join(seed_dir, "data.yaml"), "w", encoding="utf-8") as yf:
        yf.write(yaml_content)
    with open(os.path.join(ROOT, f"data_seed{seed}.yaml"), "w", encoding="utf-8") as yf:
        yf.write(yaml_content)

    summary[f"seed{seed}"] = seed_info

with open(os.path.join(splits_root, "split_summary.json"), "w", encoding="utf-8") as sf:
    json.dump(summary, sf, indent=2, ensure_ascii=False)

for seed_key, info in summary.items():
    print(f"=== {seed_key} ===")
    for sp, st in info.items():
        print(f"  {sp}: total={st['total']} (pos={st['pos']}, neg={st['neg']}), boxes={st['boxes']}")
        print(f"    per_class: {list(st['per_class'].values())}")