import argparse
import csv
import json
import os
from pathlib import Path

"""
Writes a tags.csv which in another INPUT for TRAINING
- image name
- Surgery phase
- Different classes presence columns
- total classes
- ?
"""


def load_json(p: Path):
    with open(p, "r") as f:
        return json.load(f)

def collect_all_tags(ann_dir: Path):
    """First pass: discover all unique tag names to build stable CSV columns."""
    tag_names = set()
    for jp in sorted(ann_dir.glob("*.json")):
        try:
            data = load_json(jp)
        except Exception:
            continue
        for t in data.get("tags", []) or []:
            name = t.get("name")
            if name:
                tag_names.add(name)
    return sorted(tag_names)

def load_class_titles_from_meta(meta_path: Path):
    """
    Read class titles from Supervisely meta.json -> returns list[str].
    Example fields are in the provided meta.json (classes[].title).
    """
    meta = load_json(meta_path)
    classes = meta.get("classes", []) or []
    titles = []
    for c in classes:
        title = (c.get("title") or "").strip()
        if title:
            titles.append(title)
    # stable order, unique
    seen = set()
    ordered_unique = []
    for t in titles:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            ordered_unique.append(t)
    return ordered_unique

def normalize_col_name(title: str) -> str:
    # spaces to underscores, lowercased
    return title.strip().lower().replace(" ", "_")

def parse_one(ann_path: Path, tag_names, class_titles):
    data = load_json(ann_path)

    # image_name: strip trailing ".json"
    stem = ann_path.name
    image_name = stem[:-5] if stem.endswith(".json") else stem

    # tag columns
    tag_values = {k: "" for k in tag_names}
    for t in data.get("tags", []) or []:
        name = t.get("name")
        value = t.get("value", "")
        if name in tag_values:
            tag_values[name] = str(value)

    # class presence
    objects = data.get("objects", []) or []
    object_count = len(objects)
    class_set = set()
    for obj in objects:
        ct = (obj.get("classTitle") or "").strip().lower()
        if ct:
            class_set.add(ct)

    class_presence = {}
    for title in class_titles:
        col = f"{normalize_col_name(title)}_present"
        class_presence[col] = "1" if title.lower() in class_set else "0"

    row = {
        "image_name": image_name,
        **tag_values,
        **class_presence,
        "object_count": object_count,
        "updated_at": "",   # left blank (not reliably present in all files)
        "created_at": "",
    }
    return row

def run(case_root: str, out_csv: str, classes_override=None):
    case_root = Path(case_root)
    ann_dir = case_root / "supervisely_export" / "ann"
    meta_path = case_root / "supervisely_export" / "meta.json"

    if not ann_dir.is_dir():
        raise FileNotFoundError(f"Supervisely ann/ folder not found: {ann_dir}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Supervisely meta.json not found: {meta_path}")

    # discover tag columns
    tag_names = collect_all_tags(ann_dir)

    # classes: either override from CLI or read from meta.json
    if classes_override and len(classes_override) > 0:
        class_titles = classes_override
    else:
        class_titles = load_class_titles_from_meta(meta_path)

    # header
    class_cols = [f"{normalize_col_name(c)}_present" for c in class_titles]
    header = ["image_name"] + tag_names + class_cols + ["object_count", "updated_at", "created_at"]

    rows = []
    for jp in sorted(ann_dir.glob("*.json")):
        try:
            rows.append(parse_one(jp, tag_names, class_titles))
        except Exception:
            # keep going on malformed files
            continue

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def main():
    ap = argparse.ArgumentParser(description="Generate a tags CSV from Supervisely ann/*.json using class titles from meta.json")
    ap.add_argument("--case_root", required=True, help="Path to {work_root}/{run_id}/{case_id}")
    ap.add_argument("--out_csv", required=True, help="Output CSV path (e.g., {case_root}/metadata/tags.csv)")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="Optional override list of class titles to mark as *_present columns; if omitted, read from meta.json")
    args = ap.parse_args()
    run(args.case_root, args.out_csv, classes_override=args.classes)

if __name__ == "__main__":
    main()
