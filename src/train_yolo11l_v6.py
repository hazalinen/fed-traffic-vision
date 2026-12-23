"""Notebook 06 (YOLO11l @ 800px, v6 data, 60 epochs) as a plain script for a local GPU machine.

Same recipe as notebooks/06_yolo11l_v6_moredata.ipynb, without Colab / Google Drive.

Data (pick one):
  --dataset-zip  unified_traffic_dataset_v6.zip   (the ready v6 zip from Drive: Datasets/)
  --dataset-dir  an already extracted v6 folder (must contain images/ and labels/)
  --pool-zip     unified_traffic_pool.zip [+ --visdrone-zip]  -> builds v6 from scratch like notebook 06

Examples:
  python src/train_yolo11l_v6.py --dataset-zip ~/Downloads/unified_traffic_dataset_v6.zip
  python src/train_yolo11l_v6.py --dataset-dir ./unified_traffic_dataset_v6 --eval-only

Run again after an interruption: training continues from runs/<name>/weights/last.pt.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
VAL_IMAGES = 1535


def write_data_yaml(dataset_dir: Path) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text(
        "# Scaled 4-Source Traffic Dataset v6 (more COCO + VisDrone, same val)\n"
        f"path: {dataset_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 4\n"
        "names:\n  0: car\n  1: motorcycle\n  2: bus\n  3: truck\n",
        encoding="utf-8",
    )
    return yaml_path


def build_v6(dataset_dir: Path, pool_zip: Path, visdrone_zip: Path | None, cache_dir: Path) -> None:
    """Same steps as notebook 06, cell 'Adım 3'."""
    print(f"[1/3] Extracting 3-source pool: {pool_zip}")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pool_zip) as zf:
        zf.extractall(dataset_dir)

    print("[2/3] COCO 2017 train -> 8,000 images")
    subprocess.run([
        sys.executable, str(REPO_ROOT / "src/data/prepare_coco_subset.py"),
        "--out-dir", str(dataset_dir), "--cache-dir", str(cache_dir / "coco"),
        "--max-train", "8000", "--max-val", "0", "--seed", "42",
        "--skip-existing", "--append-metadata",
    ], check=True)

    vis_cache = cache_dir / "visdrone"
    vis_cache.mkdir(parents=True, exist_ok=True)
    if visdrone_zip is not None and not (vis_cache / visdrone_zip.name).exists():
        shutil.copy2(visdrone_zip, vis_cache / "VisDrone2019-DET-train.zip")
    print("[3/3] Quality-filtered VisDrone2019 -> up to 6,000 images")
    subprocess.run([
        sys.executable, str(REPO_ROOT / "src/data/prepare_visdrone.py"),
        "--out-dir", str(dataset_dir), "--cache-dir", str(vis_cache),
        "--max-train", "6000", "--max-val", "0",
        "--min-side", "14", "--min-area", "220", "--max-occlusion", "1", "--min-vehicles", "2",
        "--append-metadata",
    ], check=True)


def prepare_dataset(args) -> Path:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    if (dataset_dir / "images" / "val").is_dir():
        print(f"Dataset ready: {dataset_dir}")
    elif args.dataset_zip:
        print(f"Extracting {args.dataset_zip} -> {dataset_dir}")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Path(args.dataset_zip).expanduser()) as zf:
            zf.extractall(dataset_dir)
    elif args.pool_zip:
        build_v6(dataset_dir, Path(args.pool_zip).expanduser(),
                 Path(args.visdrone_zip).expanduser() if args.visdrone_zip else None,
                 Path(args.cache_dir).expanduser())
    else:
        sys.exit(f"No dataset at {dataset_dir}. Give --dataset-zip, an extracted --dataset-dir, or --pool-zip.")

    n_val = sum(1 for _ in (dataset_dir / "images" / "val").iterdir())
    n_train = sum(1 for _ in (dataset_dir / "images" / "train").iterdir())
    print(f"train images: {n_train:,} (expected 20,696) | val images: {n_val:,}")
    if n_val != VAL_IMAGES:
        sys.exit(f"Expected {VAL_IMAGES} val images, found {n_val}; results would not be comparable.")
    # The zip's data.yaml points at /content/...; rewrite it for this machine.
    write_data_yaml(dataset_dir)
    return dataset_dir


def train(args, data_yaml: Path) -> Path:
    import torch
    from ultralytics import YOLO

    run_dir = Path(args.project).resolve() / args.name
    last = run_dir / "weights" / "last.pt"
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0.0
    batch = args.batch or (16 if vram >= 22.0 else 8)
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print(f"YOLO11l | imgsz={args.imgsz} | batch={batch} | epochs={args.epochs} | VRAM={vram:.1f} GB | device={device}")

    if last.exists():
        print(f"Resuming from {last}")
        YOLO(str(last)).train(resume=True, device=device, workers=args.workers)
    else:
        YOLO("yolo11l.pt").train(          # COCO-pretrained start, same recipe as notebook 06
            data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=batch, nbs=64,
            device=device, workers=args.workers, optimizer="auto", cos_lr=True,
            cls=0.8, box=7.5, mosaic=1.0, mixup=0.15, copy_paste=0.25, scale=0.6, hsv_v=0.50,
            close_mosaic=10, patience=15, amp=True, save=True, plots=True, seed=42,
            project=str(Path(args.project).resolve()), name=args.name, exist_ok=True, verbose=True,
        )
    best = run_dir / "weights" / "best.pt"
    print(f"Training done. Best model: {best}")
    return best


def evaluate(best: Path, data_yaml: Path, out_dir: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    model = YOLO(str(best))
    for tta, fname in ((False, "per_class_metrics.json"), (True, "per_class_metrics_tta.json")):
        tag = "TTA" if tta else "Standart"
        m = model.val(data=str(data_yaml), imgsz=imgsz, augment=tta, plots=True,
                      project=str(out_dir), name=f"val_{tag.lower()}", exist_ok=True)
        per_class = {}
        print(f"\n=== {tag} ===\n{'class':<12} | {'P':>7} | {'R':>7} | {'mAP50':>7} | {'mAP50-95':>8}")
        for i, cid in enumerate(m.box.ap_class_index):
            name = CLASS_NAMES.get(int(cid), str(cid))
            per_class[name] = {"precision": float(m.box.p[i]), "recall": float(m.box.r[i]),
                               "mAP50": float(m.box.ap50[i]), "mAP50_95": float(m.box.ap[i])}
            v = per_class[name]
            print(f"{name:<12} | {v['precision']:>7.4f} | {v['recall']:>7.4f} | {v['mAP50']:>7.4f} | {v['mAP50_95']:>8.4f}")
        overall = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                   "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
        print(f"{'ALL':<12} | {overall['precision']:>7.4f} | {overall['recall']:>7.4f} | "
              f"{overall['mAP50']:>7.4f} | {overall['mAP50_95']:>8.4f}")
        (out_dir / fname).write_text(json.dumps(
            {"mode": tag, "overall": overall, "per_class": per_class,
             "reference_notebook_06": {"Standart": {"mAP50": 0.9259, "mAP50_95": 0.7324},
                                       "TTA": {"mAP50": 0.9285, "mAP50_95": 0.7346}}[tag]},
            indent=2), encoding="utf-8")
    print(f"\nMetrics saved in {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", default="unified_traffic_dataset_v6")
    p.add_argument("--dataset-zip")
    p.add_argument("--pool-zip")
    p.add_argument("--visdrone-zip")
    p.add_argument("--cache-dir", default="data_cache")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="yolo11l_v6_moredata_60ep")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=0, help="0 = 16 if VRAM >= 22 GB else 8 (as in notebook 06)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default=None, help="GPU id, e.g. 0; default: first GPU")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-error-analysis", action="store_true")
    args = p.parse_args()

    dataset_dir = prepare_dataset(args)
    data_yaml = dataset_dir / "data.yaml"
    run_dir = Path(args.project).resolve() / args.name
    best = run_dir / "weights" / "best.pt" if args.eval_only else train(args, data_yaml)
    if not best.exists():
        sys.exit(f"Not found: {best}")
    evaluate(best, data_yaml, run_dir, args.imgsz)
    if not args.skip_error_analysis:
        subprocess.run([
            sys.executable, str(REPO_ROOT / "src/analyze_errors_and_domains.py"),
            "--weights", str(best), "--dataset-dir", str(dataset_dir),
            "--out-dir", str(run_dir / "error_analysis"), "--batch", "8",
        ], check=True)


if __name__ == "__main__":
    main()
