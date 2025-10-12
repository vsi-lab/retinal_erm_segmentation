# data_utils/split_train_val_test.py
import argparse
import json
import os
from datetime import datetime
from pathlib import Path


def list_frames(case_dir):
    frames_dir = os.path.join(case_dir, "frames_cropped")
    if not os.path.isdir(frames_dir):
        return []
    return sorted([str(p) for p in Path(frames_dir).glob("*.jpg")])

def write_list(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for x in items:
            f.write(x + "\n")

def run(run_root, splits_cfg):
    splits_dir = os.path.join(run_root, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    # We split by case based on splits_cfg; within each case, all its frames belong to that split.
    for split_name, case_ids in splits_cfg.items():
        items = []
        for case_id in case_ids or []:
            case_path = os.path.join(run_root, case_id, "frames_cropped")
            for p in sorted(Path(case_path).glob("*.jpg")):
                items.append(str(p))
        write_list(os.path.join(splits_dir, f"{split_name}.txt"), items)

    # Write a meta.json for bookkeeping
    meta = {
        "run_root": os.path.abspath(run_root),
        "splits": splits_cfg,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(splits_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="work_root/run_id")
    ap.add_argument("--splits_json", default=None, help="Optional path to a JSON overrides for splits")
    args = ap.parse_args()

    if args.splits_json:
        import json
        with open(args.splits_json,"r") as f:
            splits_cfg = json.load(f)
    else:
        raise SystemExit("This module is intended to be called via pipeline.py which passes the config splits.")

if __name__ == "__main__":
    main()