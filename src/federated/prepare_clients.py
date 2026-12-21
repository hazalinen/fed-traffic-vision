"""Split the unified dataset into one federated client per data source.

Each source in ``dataset_metadata.csv`` becomes one Non-IID client:
``ua_detrac``, ``mio_tcd``, ``coco2017`` and ``visdrone2019``. Every client
gets its own small YOLO dataset folder::

    <out-dir>/<client>/images/train/*.jpg   (symlinks, or copies with --copy)
    <out-dir>/<client>/labels/train/*.txt
    <out-dir>/<client>/images/val/...        (a small local val set, see below)
    <out-dir>/<client>/data.yaml

Nothing in the original dataset is changed. The global validation set
(``<dataset-dir>/images/val``, 1,535 frames) stays where it is and is used by
the server to score the global model each round.

Local val: Ultralytics always validates after the last local epoch, so each
client needs a val split. A client uses its own source's val frames when the
global val set has some (capped at --local-val-max); a source with no val
frames (VisDrone) gets a fixed random sample of the global val set instead.
This local score is only a sanity check; the reported numbers come from the
server-side evaluation on the full global val set.

Usage:
    python -m src.federated.prepare_clients \
        --dataset-dir /content/unified_traffic_dataset_v6 \
        --out-dir /content/fl_clients
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

DEFAULT_CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}


def read_class_names(dataset_dir: Path) -> dict[int, str]:
    data_yaml = dataset_dir / "data.yaml"
    if data_yaml.exists():
        with open(data_yaml, "r", encoding="utf-8") as f:
            names = (yaml.safe_load(f) or {}).get("names")
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return dict(enumerate(names))
    return dict(DEFAULT_CLASS_NAMES)


def _link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def _fill_split(rows: list[dict], dataset_dir: Path, split_src: str, client_dir: Path, split_dst: str,
                copy: bool) -> tuple[int, Counter]:
    """Link the images/labels of ``rows`` into ``client_dir``; return (#images, box counts per class id)."""
    img_out = client_dir / "images" / split_dst
    lbl_out = client_dir / "labels" / split_dst
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n_imgs, boxes = 0, Counter()
    for r in rows:
        img = dataset_dir / "images" / split_src / r["filename"]
        lbl = dataset_dir / "labels" / split_src / (Path(r["filename"]).stem + ".txt")
        if not img.exists():
            continue
        _link_or_copy(img, img_out / img.name, copy)
        if lbl.exists():
            _link_or_copy(lbl, lbl_out / lbl.name, copy)
            with open(lbl, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        boxes[int(float(parts[0]))] += 1
        n_imgs += 1
    return n_imgs, boxes


def prepare_clients(dataset_dir: Path, out_dir: Path, clients: list[str] | None = None, local_val_max: int = 200,
                    seed: int = 42, copy: bool = False) -> dict:
    meta_path = dataset_dir / "dataset_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found; the client split needs the 'source' column.")
    with open(meta_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_split_source: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_split_source[r["split"]][r["source"]].append(r)

    train_sources = sorted(by_split_source["train"])
    if clients:
        missing = [c for c in clients if c not in train_sources]
        if missing:
            raise ValueError(f"Unknown client(s) {missing}; train sources are {train_sources}")
        train_sources = list(clients)

    names = read_class_names(dataset_dir)
    all_val = sorted((r for src_rows in by_split_source["val"].values() for r in src_rows), key=lambda r: r["filename"])
    rng = random.Random(seed)

    if out_dir.exists():
        for c in train_sources:  # rebuild only the clients we are writing
            shutil.rmtree(out_dir / c, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"dataset_dir": str(dataset_dir), "clients": {}}
    for c in train_sources:
        cdir = out_dir / c
        n_train, train_boxes = _fill_split(by_split_source["train"][c], dataset_dir, "train", cdir, "train", copy)
        own_val = sorted(by_split_source["val"].get(c, []), key=lambda r: r["filename"])
        if own_val:
            val_rows = own_val if len(own_val) <= local_val_max else rng.sample(own_val, local_val_max)
            val_kind = "own_source"
        else:
            val_rows = all_val if len(all_val) <= local_val_max else rng.sample(all_val, local_val_max)
            val_kind = "global_sample"
        n_val, _ = _fill_split(val_rows, dataset_dir, "val", cdir, "val", copy)
        data = {"path": str(cdir.resolve()), "train": "images/train", "val": "images/val",
                "nc": len(names), "names": names}
        with open(cdir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        summary["clients"][c] = {
            "train_images": n_train,
            "train_boxes": {names.get(k, str(k)): int(v) for k, v in sorted(train_boxes.items())},
            "local_val_images": n_val,
            "local_val": val_kind,
            "data_yaml": str((cdir / "data.yaml").resolve()),
        }

    summary["total_train_images"] = sum(v["train_images"] for v in summary["clients"].values())
    with open(out_dir / "clients_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True, help="Unified dataset with dataset_metadata.csv")
    ap.add_argument("--out-dir", type=Path, required=True, help="Where the per-client folders are written")
    ap.add_argument("--clients", nargs="*", default=None, help="Subset of sources (default: every train source)")
    ap.add_argument("--local-val-max", type=int, default=200, help="Max local val frames per client")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking (e.g. to move a client "
                    "folder to another machine)")
    args = ap.parse_args(argv)

    summary = prepare_clients(args.dataset_dir, args.out_dir, args.clients, args.local_val_max, args.seed, args.copy)
    total = summary["total_train_images"]
    print(f"{'Client':<14} {'train':>7} {'share':>6} {'local val':>10}  boxes")
    for c, info in summary["clients"].items():
        share = info["train_images"] / total if total else 0.0
        print(f"{c:<14} {info['train_images']:>7,} {share:>6.1%} {info['local_val_images']:>5} "
              f"({info['local_val']:<13}) {info['train_boxes']}")
    print(f"Total train images: {total:,} -> {args.out_dir}/clients_summary.json")


if __name__ == "__main__":
    main()
