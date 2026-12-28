"""Evaluate finished models on the held-out test split (images/test), once, with no selection.

The validation set (images/val, 1,535 images) was used to pick the centralized checkpoint (best.pt)
and the training recipe, so numbers on it are not an independent result. This script runs each
model once on the test split, which no run has used, and writes one CSV row per model.

  python src/federated/eval_test.py --data-root /content/unified_traffic_dataset_v6 \
      --out results.csv  name1=path/to/model.pt  name2=path/to/final_model.pt ...

A model file can be an Ultralytics checkpoint (best.pt / last.pt) or a federated final_model.pt
(same format). Missing files are reported and skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

CLASSES = ("car", "motorcycle", "bus", "truck")


def test_composition(data_root: Path) -> dict:
    """Images per source and boxes per class in the test split (from dataset_metadata.csv)."""
    meta = data_root / "dataset_metadata.csv"
    rows = [r for r in csv.DictReader(open(meta, encoding="utf-8")) if r["split"] == "test"]
    sources = Counter(r["source"] for r in rows)
    boxes = {c: sum(int(r.get(f"num_{c}") or 0) for r in rows) for c in CLASSES}
    return {"images": len(rows), "sources": dict(sources), "boxes": boxes}


def test_fingerprint(data_root: Path) -> str:
    """SHA-256 over every test image and label (name + bytes): equal value = identical test set."""
    h = hashlib.sha256()
    for sub in ("images", "labels"):
        d = data_root / sub / "test"
        for f in sorted(d.iterdir()) if d.is_dir() else []:
            h.update(f"{sub}/{f.name}\0".encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def write_test_yaml(data_root: Path, out: Path) -> Path:
    out.write_text(
        f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/test\n"
        "nc: 4\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )
    return out


def evaluate(path: str, data_yaml: Path, imgsz: int, batch: int, device) -> dict:
    from ultralytics import YOLO

    m = YOLO(path).val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, device=device,
                       conf=0.001, iou=0.7,
                       plots=False, verbose=False, project="/tmp/eval_test", name="run", exist_ok=True)
    box = m.box
    row = {"map50": float(box.map50), "map50_95": float(box.map),
           "precision": float(box.mp), "recall": float(box.mr)}
    per_class = dict(zip(box.ap_class_index.tolist(), box.ap50.tolist()))
    for i, c in enumerate(CLASSES):  # empty = class has no box in the test split
        row[f"ap50_{c}"] = float(per_class[i]) if i in per_class else ""
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True, help="CSV to write (rows are appended per model)")
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("models", nargs="+", help="name=path pairs")
    a = p.parse_args()

    data_root = Path(a.data_root)
    n_test = len(os.listdir(data_root / "images" / "test")) if (data_root / "images" / "test").is_dir() else 0
    if n_test == 0:
        raise SystemExit(f"No test images in {data_root / 'images' / 'test'}")
    if not (data_root / "dataset_metadata.csv").exists():
        raise SystemExit(f"Missing {data_root / 'dataset_metadata.csv'}: cannot check the test split")
    comp = test_composition(data_root)
    if comp["images"] != n_test:
        raise SystemExit(f"Test split mismatch: {comp['images']} test rows in dataset_metadata.csv, "
                         f"{n_test} files in images/test")
    fingerprint = test_fingerprint(data_root)
    print(f"test split: {n_test} images (matches metadata) | {comp} | sha256 {fingerprint[:16]}")
    data_yaml = write_test_yaml(data_root, Path("/tmp/eval_test_data.yaml"))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import ultralytics
    fields = ["model", "path", "file_mtime", "test_images", "test_sources", "test_boxes", "test_sha256", "imgsz", "batch",
              "conf", "iou", "ultralytics", "map50", "map50_95", "precision", "recall",
              *[f"ap50_{c}" for c in CLASSES]]
    # same images, class map (CLASSES) and settings for every model; conf/iou = Ultralytics val defaults
    common = {"test_images": n_test, "test_sources": json.dumps(comp.get("sources", {})),
              "test_boxes": json.dumps(comp.get("boxes", {})), "test_sha256": fingerprint, "imgsz": a.imgsz, "batch": a.batch,
              "conf": 0.001, "iou": 0.7, "ultralytics": ultralytics.__version__}
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for spec in a.models:
            name, _, path = spec.partition("=")
            if not path or not os.path.exists(path):
                print(f"SKIP {name}: file not found ({path})")
                continue
            r = evaluate(path, data_yaml, a.imgsz, a.batch, a.device)
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
            w.writerow({"model": name, "path": path, "file_mtime": mtime, **common, **r})
            f.flush()
            print(f"{name}: mAP50 {r['map50']:.4f} | mAP50-95 {r['map50_95']:.4f}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
