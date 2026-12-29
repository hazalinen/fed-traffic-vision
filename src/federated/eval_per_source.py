"""Client-level evaluation: every model on each data source's part of the validation set.

The fixed validation set (images/val) mixes the data sources (UA-DETRAC, MIO-TCD, COCO; VisDrone has
no validation images). This script splits it by the `source` column of dataset_metadata.csv and runs
each model once on every part, so a local model, the federated model and the centralized model can be
compared on each client's own kind of data. No training, no selection: FL models are the round-60
final_model.pt, local models their last.pt.

  python src/federated/eval_per_source.py --data-root /content/unified_traffic_dataset_v6 \
      --out per_source.csv  name1=path/to/model.pt  name2=path/to/final_model.pt ...

VisDrone: the official VisDrone2019-DET-val split was never used for training (only DET-train was).
Export it with the same filters as the training data and pass it with --extra-root:

  python -m src.data.prepare_visdrone --max-train 0 --max-val 100000 --out-dir /content/visdrone_eval

Writes one CSV row per (model, source). Missing model files are reported and skipped.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

CLASSES = ("car", "motorcycle", "bus", "truck")


def write_source_yamls(data_root: Path, work: Path, tag: str = "") -> dict[str, tuple[Path, int]]:
    """One image-list file + data yaml per source in the val split. Returns {source: (yaml, n_images)}."""
    rows = [r for r in csv.DictReader(open(data_root / "dataset_metadata.csv", encoding="utf-8"))
            if r["split"] == "val"]
    by_source: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        img = data_root / "images" / "val" / r["filename"]
        if img.exists():
            by_source[r["source"]].append(img.as_posix())
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    for src, imgs in sorted(by_source.items()):
        src = f"{src}{tag}"
        lst = work / f"val_{src}.txt"
        lst.write_text("".join(f"{p}\n" for p in sorted(imgs)), encoding="utf-8")
        yml = work / f"val_{src}.yaml"
        yml.write_text(f"path: {data_root.as_posix()}\ntrain: {lst.as_posix()}\nval: {lst.as_posix()}\n"
                       "nc: 4\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
                       encoding="utf-8")
        out[src] = (yml, len(imgs))
    return out


def evaluate(model, data_yaml: Path, imgsz: int, batch: int, device) -> dict:
    m = model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, device=device,
                  conf=0.001, iou=0.7, plots=False, verbose=False,
                  project="/tmp/eval_per_source", name="run", exist_ok=True)
    box = m.box
    row = {"map50": float(box.map50), "map50_95": float(box.map),
           "precision": float(box.mp), "recall": float(box.mr)}
    per_class = dict(zip(box.ap_class_index.tolist(), box.ap50.tolist()))
    for i, c in enumerate(CLASSES):  # empty = class has no box in this part
        row[f"ap50_{c}"] = float(per_class[i]) if i in per_class else ""
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True, help="CSV to write (rows appended)")
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--extra-root", action="append", default=[],
                   help="another dataset dir (dataset_metadata.csv + images/val), e.g. the VisDrone val export")
    p.add_argument("models", nargs="+", help="name=path pairs")
    a = p.parse_args()

    data_root = Path(a.data_root)
    if not (data_root / "dataset_metadata.csv").exists():
        raise SystemExit(f"Missing {data_root / 'dataset_metadata.csv'}")
    sources = write_source_yamls(data_root, Path("/tmp/eval_per_source_data"))
    for extra in a.extra_root:
        for src, v in write_source_yamls(Path(extra), Path("/tmp/eval_per_source_data"), tag="_official_val").items():
            sources[src] = v
    if not sources:
        raise SystemExit("No validation images found")
    print("val split by source:", {s: n for s, (_, n) in sources.items()},
          "| total", sum(n for _, n in sources.values()))

    import ultralytics
    from ultralytics import YOLO

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "path", "file_mtime", "source", "images", "imgsz", "batch", "conf", "iou",
              "ultralytics", "map50", "map50_95", "precision", "recall", *[f"ap50_{c}" for c in CLASSES]]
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
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
            model = YOLO(path)
            line = []
            for src, (yml, n) in sources.items():
                r = evaluate(model, yml, a.imgsz, a.batch, a.device)
                w.writerow({"model": name, "path": path, "file_mtime": mtime, "source": src, "images": n,
                            "imgsz": a.imgsz, "batch": a.batch, "conf": 0.001, "iou": 0.7,
                            "ultralytics": ultralytics.__version__, **r})
                f.flush()
                line.append(f"{src} {r['map50']:.4f}")
            print(f"{name}: mAP50 " + " | ".join(line))


if __name__ == "__main__":
    main()
