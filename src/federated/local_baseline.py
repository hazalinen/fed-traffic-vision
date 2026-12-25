"""Local-only baseline: every client trains its own detector on its own data, no communication.

The third reference next to centralized training (notebook 06) and federated training: what
does a camera gain by joining federated training? Same model and recipe as the FL runs
(``pyproject.toml`` defaults = notebook 06): YOLO11l, 800 px, SGD lr 0.01, same loss gains and
augmentation. ``--epochs`` should equal the number of FL rounds x local epochs, so each client
makes the same number of passes over its data as in the FL run. Every local model is validated
on the same fixed 1,535-image validation set.

Restart-safe: a finished client is skipped, an interrupted one continues from its last.pt.

    python src/federated/local_baseline.py --data-root /data --out-dir runs/local --epochs 50
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CLIENTS = ["ua_detrac", "mio_tcd", "coco2017", "visdrone2019"]
NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
RECIPE = dict(optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, cos_lr=True, cls=0.8, box=7.5, mosaic=1.0,
              mixup=0.15, copy_paste=0.25, scale=0.6, hsv_v=0.5, close_mosaic=10, patience=0, amp=True)
# patience=0: no early stopping. The global val set mixes all four sources, so a model trained on one
# source scores best at epoch 1 (mostly COCO-pretrained knowledge) and early stopping would end the run
# there. Every client trains the full number of epochs and the last epoch's model is the local model.


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True, help="Dataset root with clients/ (prepare_clients.py)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--clients", nargs="*", default=CLIENTS)
    ap.add_argument("--base-weights", default="yolo11l.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    clients_dir = args.data_root / "clients"
    out = args.out_dir.resolve()
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for c in args.clients:
        train_list = clients_dir / f"{c}_train.txt"
        if not train_list.exists():
            raise FileNotFoundError(f"{train_list} missing: run prepare_clients.py first")
        data_yaml = clients_dir / f"local_{c}.yaml"
        data_yaml.write_text(f"train: {c}_train.txt\nval: ../images/val\nnc: 4\nnames: {NAMES}\n", encoding="utf-8")

        run = out / c
        args_yaml = run / "args.yaml"
        if args_yaml.exists() and "patience: 0" not in args_yaml.read_text():
            old = run.with_name(f"{c}_earlystop")
            print(f"[{c}] earlier run used early stopping, moving it to {old.name} and starting again")
            if old.exists():
                shutil.rmtree(old)
            run.rename(old)
            summary.pop(c, None)
        if (run / "DONE").exists():
            print(f"[{c}] already finished, skipping")
            continue
        last = run / "weights" / "last.pt"
        print(f"\n===== {c} =====")
        if last.exists():
            YOLO(str(last)).train(resume=True)
        else:
            YOLO(args.base_weights).train(
                data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                device=args.device, seed=args.seed, project=str(out), name=c, exist_ok=True, plots=True, **RECIPE)

        summary[c] = {}
        for tag in ("last", "best"):  # last = the model after all epochs (the local model); best = best val epoch
            m = YOLO(str(run / "weights" / f"{tag}.pt")).val(
                data=str(clients_dir / "global_val.yaml"), imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                device=args.device, plots=False, verbose=False)
            summary[c][tag] = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                               "per_class_mAP50": {NAMES[int(k)]: float(m.box.ap50[i])
                                                   for i, k in enumerate(m.box.ap_class_index)}}
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2))
        (run / "DONE").write_text("ok")
        print(f"[{c}] global val (last epoch): mAP50 {summary[c]['last']['mAP50']:.4f} | "
              f"mAP50-95 {summary[c]['last']['mAP50_95']:.4f}  (best epoch: {summary[c]['best']['mAP50']:.4f})")

    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
