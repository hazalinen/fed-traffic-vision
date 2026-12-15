"""Split the unified 4-source dataset into 4 federated clients (one per data source).

No images are copied. For every client this writes, under <data-root>/clients/:
  <client>_train.txt   image list (paths relative to the clients/ folder)
  <client>.yaml        Ultralytics data file used by that client's SuperNode
and also:
  val_small.txt        small validation list for the clients' own end-of-round check
  global_val.yaml      the fixed 1,535-image validation set, used by the server
  summary.csv          images and objects per class for each client (Non-IID table)

All paths are relative, so the same files work in Colab (/content/...) and in
Docker (/data). Usage:
  python src/federated/prepare_clients.py --data-root /content/unified_traffic_dataset_4source
  python src/federated/prepare_clients.py --data-root ... --max-train-per-client 200   # quick test
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

CLIENTS = ["ua_detrac", "mio_tcd", "coco2017", "visdrone2019"]
CLASS_COLS = ["num_car", "num_motorcycle", "num_bus", "num_truck"]
NAMES_YAML = "nc: 4\nnames:\n  0: car\n  1: motorcycle\n  2: bus\n  3: truck\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder with images/, labels/ and dataset_metadata.csv")
    p.add_argument("--max-train-per-client", type=int, default=0, help="0 = all images (use e.g. 200 for a smoke test)")
    p.add_argument("--val-small", type=int, default=200, help="images in val_small.txt")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(args.data_root).resolve()
    out = root / "clients"
    out.mkdir(exist_ok=True)
    rng = random.Random(args.seed)

    rows = list(csv.DictReader(open(root / "dataset_metadata.csv", encoding="utf-8")))
    train_by_client: dict[str, list[dict]] = defaultdict(list)
    val_rows: list[dict] = []
    missing = 0
    for r in rows:
        img = root / "images" / r["split"] / r["filename"]
        if r["split"] not in ("train", "val"):
            continue
        if not img.exists():
            missing += 1
            continue
        if r["split"] == "train":
            train_by_client[r["source"]].append(r)
        else:
            val_rows.append(r)

    unknown = set(train_by_client) - set(CLIENTS)
    if unknown:
        raise SystemExit(f"Unknown sources in metadata: {sorted(unknown)}")

    summary = []
    for client in CLIENTS:
        items = sorted(train_by_client.get(client, []), key=lambda r: r["filename"])
        if not items:
            raise SystemExit(f"No training images for client '{client}'")
        if args.max_train_per_client and len(items) > args.max_train_per_client:
            items = sorted(rng.sample(items, args.max_train_per_client), key=lambda r: r["filename"])
        (out / f"{client}_train.txt").write_text(
            "".join(f"./../images/train/{r['filename']}\n" for r in items), encoding="utf-8")
        (out / f"{client}.yaml").write_text(
            f"# Federated client: {client}\ntrain: {client}_train.txt\nval: val_small.txt\n{NAMES_YAML}",
            encoding="utf-8")
        counts = {c: sum(int(r.get(c) or 0) for r in items) for c in CLASS_COLS}
        summary.append({"client": client, "images": len(items), **counts})

    small = sorted(rng.sample(val_rows, min(args.val_small, len(val_rows))), key=lambda r: r["filename"])
    (out / "val_small.txt").write_text(
        "".join(f"./../images/val/{r['filename']}\n" for r in small), encoding="utf-8")
    (out / "global_val.yaml").write_text(
        f"# Fixed global validation set ({len(val_rows)} images), used by the server\n"
        f"train: ../images/val\nval: ../images/val\n{NAMES_YAML}", encoding="utf-8")

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["client", "images", *CLASS_COLS])
        w.writeheader()
        w.writerows(summary)

    print(f"Wrote client files to {out}")
    print(f"{'client':<14}{'images':>8}" + "".join(f"{c[4:]:>12}" for c in CLASS_COLS))
    for s in summary:
        print(f"{s['client']:<14}{s['images']:>8}" + "".join(f"{s[c]:>12}" for c in CLASS_COLS))
    print(f"global val: {len(val_rows)} images | val_small: {len(small)} | missing image files skipped: {missing}")


if __name__ == "__main__":
    main()
