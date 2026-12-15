"""Split the unified 4-source dataset into 4 federated clients (one per data source).

No images are copied. For every client this writes, under <data-root>/clients/:
  <client>_train.txt   image list (paths relative to the clients/ folder)
  <client>.yaml        Ultralytics data file used by that client's SuperNode
and also:
  val_small.txt        small validation list for the clients' own end-of-round check
  global_val.yaml      the fixed 1,535-image validation set, used by the server
  summary.csv          images and objects per class for each client (Non-IID table)

Options for the experiments:
  --mix 0..1           degree of Non-IID. 0 = one client per data source (default),
                       1 = IID (images shuffled across clients), in between = that
                       fraction of every client's images is pooled and dealt out at random.
                       Client sizes stay the same, only the content changes.
  --split-client X     split client X into X_a and X_b (random halves) -> 5 clients,
                       needed for Krum (n >= 2f + 3). The 4-client files stay as they are.
  --corrupt-clients X  write poisoned copies of client X's training data for the
                       robustness experiments (images are copied, labels changed):
                         <X>_label-flip.yaml   car<->truck, motorcycle<->bus (malicious)
                         <X>_label-noise.yaml  --noise-rate of the boxes get a random
                                               wrong class (faulty / low-quality client)

All paths are relative, so the same files work in Colab (/content/...) and in
Docker (/data). Usage:
  python src/federated/prepare_clients.py --data-root /content/unified_traffic_dataset_4source
  python src/federated/prepare_clients.py --data-root ... --max-train-per-client 200   # quick test
  python src/federated/prepare_clients.py --data-root ... --mix 1                      # IID split
  python src/federated/prepare_clients.py --data-root ... --max-train-per-client 500 \
      --split-client mio_tcd --corrupt-clients mio_tcd_b                               # 5 clients, 1 attacker
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

CLIENTS = ["ua_detrac", "mio_tcd", "coco2017", "visdrone2019"]
CLASS_COLS = ["num_car", "num_motorcycle", "num_bus", "num_truck"]
NAMES_YAML = "nc: 4\nnames:\n  0: car\n  1: motorcycle\n  2: bus\n  3: truck\n"
FLIP = {0: 3, 3: 0, 1: 2, 2: 1}  # car<->truck, motorcycle<->bus


def mix_clients(by_client: dict[str, list[dict]], mix: float, rng: random.Random) -> dict[str, list[dict]]:
    """Move a fraction `mix` of every client's images into a pool and deal the pool out at random.

    Every client keeps its size. mix=0 -> unchanged (by source), mix=1 -> IID.
    """
    if mix <= 0:
        return by_client
    kept, pool, take = {}, [], {}
    for c, items in by_client.items():
        items = items[:]
        rng.shuffle(items)
        k = round(len(items) * mix)
        take[c] = k
        pool += items[:k]
        kept[c] = items[k:]
    rng.shuffle(pool)
    out, i = {}, 0
    for c in by_client:
        out[c] = kept[c] + pool[i:i + take[c]]
        i += take[c]
    return out


def write_corrupt(root: Path, out: Path, client: str, items: list[dict], mode: str,
                  noise_rate: float, rng: random.Random) -> int:
    """Copy the client's images and write changed labels; return the number of changed boxes."""
    base = out / "corrupt" / f"{client}_{mode}"
    if base.exists():
        shutil.rmtree(base)
    (base / "images" / "train").mkdir(parents=True)
    (base / "labels" / "train").mkdir(parents=True)
    changed = 0
    for r in items:
        name = r["filename"]
        shutil.copy2(root / "images" / "train" / name, base / "images" / "train" / name)
        src = root / "labels" / "train" / (Path(name).stem + ".txt")
        lines = src.read_text(encoding="utf-8").splitlines() if src.exists() else []
        new = []
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            cls = int(parts[0])
            if mode == "label-flip":
                parts[0] = str(FLIP.get(cls, cls))
            elif rng.random() < noise_rate:
                parts[0] = str(rng.choice([c for c in range(4) if c != cls]))
            changed += parts[0] != str(cls)
            new.append(" ".join(parts))
        (base / "labels" / "train" / (Path(name).stem + ".txt")).write_text(
            "".join(l + "\n" for l in new), encoding="utf-8")
    (out / f"{client}_{mode}.yaml").write_text(
        f"# Poisoned copy of client {client} ({mode}), robustness experiments only\n"
        f"train: corrupt/{client}_{mode}/images/train\nval: val_small.txt\n{NAMES_YAML}",
        encoding="utf-8")
    return changed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder with images/, labels/ and dataset_metadata.csv")
    p.add_argument("--max-train-per-client", type=int, default=0, help="0 = all images (use e.g. 200 for a smoke test)")
    p.add_argument("--val-small", type=int, default=200, help="images in val_small.txt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mix", type=float, default=0.0, help="0 = by source (Non-IID), 1 = IID")
    p.add_argument("--split-client", default="", help="split this client into <name>_a and <name>_b")
    p.add_argument("--corrupt-clients", default="", help="comma-separated clients to write poisoned copies for")
    p.add_argument("--noise-rate", type=float, default=0.5, help="share of boxes relabelled for label-noise")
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

    if not 0.0 <= args.mix <= 1.0:
        raise SystemExit("--mix must be between 0 and 1")
    by_client: dict[str, list[dict]] = {}
    for client in CLIENTS:
        items = sorted(train_by_client.get(client, []), key=lambda r: r["filename"])
        if not items:
            raise SystemExit(f"No training images for client '{client}'")
        if args.max_train_per_client and len(items) > args.max_train_per_client:
            items = sorted(rng.sample(items, args.max_train_per_client), key=lambda r: r["filename"])
        by_client[client] = items
    by_client = mix_clients(by_client, args.mix, rng)

    if args.split_client:
        c = args.split_client
        if c not in by_client:
            raise SystemExit(f"--split-client: unknown client '{c}'")
        items = by_client[c][:]
        rng.shuffle(items)
        half = len(items) // 2
        by_client[f"{c}_a"], by_client[f"{c}_b"] = items[:half], items[half:]

    summary = []
    for client, items in by_client.items():
        items = sorted(items, key=lambda r: r["filename"])
        (out / f"{client}_train.txt").write_text(
            "".join(f"./../images/train/{r['filename']}\n" for r in items), encoding="utf-8")
        (out / f"{client}.yaml").write_text(
            f"# Federated client: {client}\ntrain: {client}_train.txt\nval: val_small.txt\n{NAMES_YAML}",
            encoding="utf-8")
        counts = {c: sum(int(r.get(c) or 0) for r in items) for c in CLASS_COLS}
        summary.append({"client": client, "images": len(items), **counts})
        by_client[client] = items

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

    for c in [x.strip() for x in args.corrupt_clients.split(",") if x.strip()]:
        if c not in by_client:
            raise SystemExit(f"--corrupt-clients: unknown client '{c}'")
        for mode in ("label-flip", "label-noise"):
            n = write_corrupt(root, out, c, by_client[c], mode, args.noise_rate, rng)
            print(f"poisoned copy: {c}_{mode}.yaml ({len(by_client[c])} images, {n} boxes relabelled)")

    print(f"Wrote client files to {out}  (mix={args.mix})")
    print(f"{'client':<14}{'images':>8}" + "".join(f"{c[4:]:>12}" for c in CLASS_COLS))
    for s in summary:
        print(f"{s['client']:<14}{s['images']:>8}" + "".join(f"{s[c]:>12}" for c in CLASS_COLS))
    print(f"global val: {len(val_rows)} images | val_small: {len(small)} | missing image files skipped: {missing}")


if __name__ == "__main__":
    main()
