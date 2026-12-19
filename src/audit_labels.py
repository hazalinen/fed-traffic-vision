"""Find suspicious training labels by comparing ground truth with a strong model's predictions.

Nothing in the dataset is changed: the script only writes reports.

For each selected training image it runs the model and flags three kinds of disagreement:

* ``missing_label``  : the model is confident about an object that has no label box (likely a forgotten label).
* ``extra_label``    : a label box that the model does not see at all (likely a wrong, stray or badly drawn box).
* ``class_mismatch`` : model and label agree on the box but not on the class (e.g. motorcycle vs bicycle,
  car vs truck).

Outputs (in ``--out-dir``):

* ``issues.csv``         one row per flagged box
* ``images.csv``         one row per image with at least one issue, sorted by a suspicion score
* ``summary.json``       counts per issue type, class and source
* ``gallery/*.jpg``      the most suspicious images drawn with labels (green) and model boxes (orange),
  flagged boxes highlighted in red / magenta / yellow

Example:
    python src/audit_labels.py --weights best.pt --dataset-dir unified_traffic_dataset_v6 \\
        --focus-class motorcycle --limit 500 --out-dir label_audit_test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze_errors_and_domains import CLASS_NAMES, compute_iou_matrix, read_gt_boxes_xyxy

NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}


def cname(cid) -> str:
    return CLASS_NAMES.get(int(cid), str(int(cid)))

# BGR colours for the gallery
GREEN = (60, 200, 60)        # label box
ORANGE = (0, 165, 255)       # model box
RED = (40, 40, 230)          # missing_label (model box with no label)
MAGENTA = (220, 60, 220)     # extra_label (label box the model does not see)
YELLOW = (0, 230, 230)       # class_mismatch


def select_images(dataset_dir: Path, split: str, focus_class: str | None, sources: list[str] | None) -> list[dict]:
    """Pick image rows from dataset_metadata.csv (falls back to all images of the split)."""
    meta_path = dataset_dir / "dataset_metadata.csv"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
    else:
        rows = [
            {"filename": p.name, "split": split, "source": "unknown"}
            for p in sorted((dataset_dir / "images" / split).glob("*"))
        ]
    if sources:
        rows = [r for r in rows if r.get("source") in sources]
    if focus_class:
        col = f"num_{focus_class}"
        if rows and col in rows[0]:
            rows = [r for r in rows if int(r.get(col) or 0) > 0]
        else:  # no counts in metadata: read the label files
            cid = str(NAME_TO_ID[focus_class])
            keep = []
            for r in rows:
                lp = dataset_dir / "labels" / split / (Path(r["filename"]).stem + ".txt")
                if lp.exists() and any(line.split()[:1] == [cid] for line in lp.read_text(encoding="utf-8").splitlines()):
                    keep.append(r)
            rows = keep
    return rows


def audit_image(
    gt_cls: np.ndarray,
    gt_boxes: np.ndarray,
    p_boxes: np.ndarray,
    p_conf: np.ndarray,
    p_cls: np.ndarray,
    conf_missing: float,
    conf_seen: float,
    iou_match: float,
    iou_free: float,
) -> list[dict]:
    """Return the flagged boxes of one image.

    conf_missing: model boxes at or above this score with no label nearby are ``missing_label``.
    conf_seen:    a label counts as "seen" if a model box at or above this score overlaps it by ``iou_match``.
    iou_free:     a model box overlapping every label by less than this is considered unlabeled.
    """
    issues: list[dict] = []
    iou = compute_iou_matrix(gt_boxes, p_boxes) if len(gt_boxes) and len(p_boxes) else np.zeros((len(gt_boxes), len(p_boxes)), np.float32)

    # Labels: seen by the model? same class?
    seen_mask = p_conf >= conf_seen
    for gi in range(len(gt_boxes)):
        cand = np.where(seen_mask & (iou[gi] >= iou_match))[0] if iou.shape[1] else np.array([], dtype=int)
        if len(cand) == 0:
            best = float(iou[gi].max()) if iou.shape[1] else 0.0
            issues.append(
                {"type": "extra_label", "gt_class": cname(gt_cls[gi]), "pred_class": "", "conf": 0.0,
                 "iou": round(best, 3), "box": gt_boxes[gi], "score": 1.0}
            )
            continue
        same = cand[p_cls[cand] == gt_cls[gi]]
        if len(same) == 0:
            pj = cand[np.argmax(p_conf[cand])]
            if p_conf[pj] >= conf_missing:
                issues.append(
                    {"type": "class_mismatch", "gt_class": cname(gt_cls[gi]),
                     "pred_class": cname(p_cls[pj]), "conf": round(float(p_conf[pj]), 3),
                     "iou": round(float(iou[gi, pj]), 3), "box": gt_boxes[gi], "score": float(p_conf[pj])}
                )

    # Model boxes: confident but with no label around them?
    for pj in np.where(p_conf >= conf_missing)[0]:
        best = float(iou[:, pj].max()) if len(gt_boxes) else 0.0
        if best < iou_free:
            issues.append(
                {"type": "missing_label", "gt_class": "", "pred_class": cname(p_cls[pj]),
                 "conf": round(float(p_conf[pj]), 3), "iou": round(best, 3), "box": p_boxes[pj],
                 "score": float(p_conf[pj])}
            )
    return issues


def nms_keep(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.7) -> np.ndarray:
    """Class-agnostic NMS indices (removes duplicate model boxes before drawing / missing-label checks)."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ious = compute_iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return np.array(keep, dtype=np.int64)


def draw_gallery_image(img, gt_cls, gt_boxes, p_boxes, p_conf, p_cls, issues, conf_draw: float, title: str):
    import cv2

    canvas = img.copy()
    h, w = canvas.shape[:2]
    scale = 1.0
    if max(h, w) < 900:
        scale = 900.0 / max(h, w)
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    th = 2
    font = cv2.FONT_HERSHEY_SIMPLEX

    def rect(box, color, thick, label=None):
        x1, y1, x2, y2 = (np.asarray(box) * scale).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
        if label:
            (tw, tht), _ = cv2.getTextSize(label, font, 0.5, 1)
            y = max(tht + 4, y1)
            cv2.rectangle(canvas, (x1, y - tht - 4), (x1 + tw + 4, y), color, -1)
            cv2.putText(canvas, label, (x1 + 2, y - 3), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    for c, b in zip(gt_cls, gt_boxes):
        rect(b, GREEN, th)
    for b, s, c in zip(p_boxes, p_conf, p_cls):
        if s >= conf_draw:
            rect(b, ORANGE, 1)
    colors = {"missing_label": RED, "extra_label": MAGENTA, "class_mismatch": YELLOW}
    for it in issues:
        if it["type"] == "missing_label":
            lab = f"EKSIK? {it['pred_class']} {it['conf']:.2f}"
        elif it["type"] == "extra_label":
            lab = f"FAZLA? {it['gt_class']}"
        else:
            lab = f"{it['gt_class']}->{it['pred_class']} {it['conf']:.2f}"
        rect(it["box"], colors[it["type"]], th + 1, lab)

    bar = np.full((34, canvas.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(bar, title[:120], (8, 23), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def run(args: argparse.Namespace) -> None:
    import cv2
    from ultralytics import YOLO

    dataset_dir: Path = args.dataset_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = select_images(dataset_dir, args.split, args.focus_class, args.sources)
    if args.limit and len(rows) > args.limit:
        rng = np.random.default_rng(args.seed)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=args.limit, replace=False))]
    if not rows:
        raise RuntimeError("No images selected; check --split / --focus-class / --sources.")
    print(f"Selected {len(rows)} {args.split} images (focus={args.focus_class}, sources={args.sources or 'all'})")

    model = YOLO(str(args.weights))
    img_paths = [str(dataset_dir / "images" / args.split / r["filename"]) for r in rows]

    t0 = time.time()
    all_issues: list[dict] = []
    image_rows: list[dict] = []
    per_image_cache: dict[int, tuple] = {}
    n_gt_total = 0
    for start in range(0, len(img_paths), args.batch):
        batch = img_paths[start : start + args.batch]
        preds = model.predict(source=batch, imgsz=args.imgsz, conf=min(args.conf_seen, 0.05), iou=0.6,
                              max_det=300, augment=args.augment, classes=list(CLASS_NAMES), verbose=False, device=args.device or None)
        for k, res in enumerate(preds):
            idx = start + k
            row = rows[idx]
            h, w = res.orig_shape
            gt_cls, gt_boxes = read_gt_boxes_xyxy(dataset_dir / "labels" / args.split / (Path(row["filename"]).stem + ".txt"), w, h)
            n_gt_total += len(gt_cls)
            if res.boxes is not None and len(res.boxes):
                pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                ps = res.boxes.conf.cpu().numpy().astype(np.float32)
                pc = res.boxes.cls.cpu().numpy().astype(np.int32)
                keep = nms_keep(pb, ps, 0.7)
                pb, ps, pc = pb[keep], ps[keep], pc[keep]
            else:
                pb, ps, pc = np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)

            issues = audit_image(gt_cls, gt_boxes, pb, ps, pc, args.conf_missing, args.conf_seen, args.iou_match, args.iou_free)
            if args.focus_class and args.only_focus_issues:
                issues = [i for i in issues if args.focus_class in (i["gt_class"], i["pred_class"])]
            if not issues:
                continue
            for it in issues:
                x1, y1, x2, y2 = (float(v) for v in it["box"])
                all_issues.append(
                    {"filename": row["filename"], "source": row.get("source", ""), "type": it["type"],
                     "gt_class": it["gt_class"], "pred_class": it["pred_class"], "conf": it["conf"], "iou": it["iou"],
                     "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                     "box_w": round(x2 - x1, 1), "box_h": round(y2 - y1, 1)}
                )
            types = Counter(i["type"] for i in issues)
            score = sum(i["score"] for i in issues) / max(1.0, np.sqrt(len(gt_cls) + 1))
            image_rows.append(
                {"filename": row["filename"], "source": row.get("source", ""), "n_labels": int(len(gt_cls)),
                 "n_issues": len(issues), "missing_label": types.get("missing_label", 0),
                 "extra_label": types.get("extra_label", 0), "class_mismatch": types.get("class_mismatch", 0),
                 "score": round(float(score), 3)}
            )
            per_image_cache[len(image_rows) - 1] = (img_paths[idx], gt_cls, gt_boxes, pb, ps, pc, issues)
        done = min(start + args.batch, len(img_paths))
        if done % (args.batch * 50) < args.batch or done == len(img_paths):
            print(f"  {done}/{len(img_paths)} images, {len(image_rows)} flagged so far")

    order = sorted(range(len(image_rows)), key=lambda i: -image_rows[i]["score"])
    image_rows_sorted = [image_rows[i] for i in order]

    with open(out_dir / "issues.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["filename", "source", "type", "gt_class", "pred_class", "conf", "iou", "x1", "y1", "x2", "y2", "box_w", "box_h"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(all_issues)
    with open(out_dir / "images.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["rank", "filename", "source", "n_labels", "n_issues", "missing_label", "extra_label", "class_mismatch", "score"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for rank, r in enumerate(image_rows_sorted, 1):
            wr.writerow({"rank": rank, **r})

    gallery_dir = out_dir / "gallery"
    gallery_dir.mkdir(exist_ok=True)
    for old in gallery_dir.glob("*.jpg"):
        old.unlink()
    for rank, i in enumerate(order[: args.gallery], 1):
        path, gc, gb, pb, ps, pc, issues = per_image_cache[i]
        img = cv2.imread(path)
        if img is None:
            continue
        r = image_rows[i]
        title = (f"#{rank} {r['filename']} | eksik {r['missing_label']} fazla {r['extra_label']} "
                 f"sinif {r['class_mismatch']} | skor {r['score']}")
        vis = draw_gallery_image(img, gc, gb, pb, ps, pc, issues, args.conf_missing, title)
        cv2.imwrite(str(gallery_dir / f"{rank:04d}_{Path(r['filename']).stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])

    by_type = Counter(i["type"] for i in all_issues)
    by_class = Counter(f"{i['type']}:{i['gt_class'] or i['pred_class']}" for i in all_issues)
    by_mismatch = Counter(f"{i['gt_class']}->{i['pred_class']}" for i in all_issues if i["type"] == "class_mismatch")
    by_source = Counter(r["source"] for r in image_rows)
    summary = {
        "weights": str(args.weights),
        "split": args.split,
        "focus_class": args.focus_class,
        "images_checked": len(rows),
        "label_boxes_checked": int(n_gt_total),
        "images_flagged": len(image_rows),
        "issues_total": len(all_issues),
        "issues_by_type": dict(by_type),
        "issues_by_type_and_class": dict(sorted(by_class.items())),
        "class_mismatch_pairs": dict(by_mismatch.most_common()),
        "flagged_images_by_source": dict(by_source),
        "thresholds": {"conf_missing": args.conf_missing, "conf_seen": args.conf_seen,
                       "iou_match": args.iou_match, "iou_free": args.iou_free},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Checked {len(rows)} images / {n_gt_total} label boxes in {summary['elapsed_seconds']}s")
    print(f"Flagged images: {len(image_rows)} ({100 * len(image_rows) / len(rows):.1f}%) | flagged boxes: {len(all_issues)}")
    for t in ("missing_label", "extra_label", "class_mismatch"):
        print(f"  {t:<15} {by_type.get(t, 0)}")
    if by_mismatch:
        print("  class mismatches:", ", ".join(f"{k} x{v}" for k, v in by_mismatch.most_common(6)))
    print("  flagged images by source:", dict(by_source))
    print(f"Reports: {out_dir}/images.csv, issues.csv, summary.json, gallery/ (top {min(args.gallery, len(order))})")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Flag suspicious training labels (report only, nothing is changed).")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split", default="train", help="Split to audit (default train; keep val untouched).")
    p.add_argument("--focus-class", default=None, choices=list(NAME_TO_ID), help="Only images whose labels contain this class.")
    p.add_argument("--only-focus-issues", action="store_true", help="Report only issues that involve --focus-class.")
    p.add_argument("--sources", nargs="*", default=None, help="Only these sources, e.g. coco2017 visdrone.")
    p.add_argument("--limit", type=int, default=0, help="Random sample of this many images (0 = all).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="")
    p.add_argument("--augment", action="store_true", help="Use TTA for the model's predictions (slower).")
    p.add_argument("--conf-missing", type=float, default=0.60, help="Model score that counts as confident.")
    p.add_argument("--conf-seen", type=float, default=0.10, help="Lowest model score that still counts as 'seen'.")
    p.add_argument("--iou-match", type=float, default=0.50)
    p.add_argument("--iou-free", type=float, default=0.30)
    p.add_argument("--gallery", type=int, default=60, help="How many top suspicious images to draw.")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
