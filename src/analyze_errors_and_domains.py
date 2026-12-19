"""Comprehensive Cross-Domain, Weather, Object-Size, Threshold & Hard-Example Error Analysis.

Runs a single batched inference pass over the 1,535-image validation benchmark for the primary
4-source YOLO11m model (runs/yolo11m_4source_800/weights/best.pt) and computes:
  1. Overall, per-source (ua_detrac, mio_tcd, coco2017), and per-weather (sunny, cloudy, night, rainy) mAP@50 / mAP@50-95
  2. Object-size recall & miss rates across Small (<32^2 px), Medium (32^2..96^2 px), Large (>96^2 px) at 800px scale
  3. Per-class F1-optimal confidence thresholds vs uniform conf=0.30
  4. Source-by-source misclassification matrix (true -> predicted, missed FN, background FP)
  5. Publication-ready charts & 2x3 hardest error cases contact sheet under docs/error_analysis/
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
CLASS_ORDER = ["car", "motorcycle", "bus", "truck"]
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
WEATHER_ORDER = ["sunny", "cloudy", "night", "rainy"]
SOURCE_ORDER = ["ua_detrac", "mio_tcd", "coco2017"]


def _is_rtdetr(model) -> bool:
    """True for RT-DETR weights, also when they were loaded through ``YOLO(...)``."""
    inner = getattr(model, "model", None)
    return model.__class__.__name__ == "RTDETR" or "RTDETR" in type(inner).__name__


def _load_model(weights):
    """Load YOLO or RT-DETR weights with the matching Ultralytics wrapper (RT-DETR needs its own predictor)."""
    from ultralytics import RTDETR, YOLO

    model = YOLO(str(weights))
    return RTDETR(str(weights)) if _is_rtdetr(model) else model


def load_image_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return img


def read_gt_boxes_xyxy(label_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Read YOLO txt labels and convert normalized xywh -> pixel xyxy."""
    cls_list: list[int] = []
    box_list: list[list[float]] = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h
            cls_list.append(cid)
            box_list.append([x1, y1, x2, y2])
    if not cls_list:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=np.int32), np.array(box_list, dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0][None, :], boxes_b[:, 1][None, :], boxes_b[:, 2][None, :], boxes_b[:, 3][None, :]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return np.where(denom > 0.0, inter / denom, 0.0).astype(np.float32)


def match_predictions_10iou(
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
) -> np.ndarray:
    """Match class-consistent predictions against GT across 10 IoU thresholds.

    Predictions must be sorted by descending confidence. Each prediction, in that order, takes the
    best still-unmatched GT box (COCO-style greedy matching, same as Ultralytics 8.4 ``_match_iou``).
    The older IoU-sorted matching let low-confidence duplicates "steal" GT boxes from the
    high-confidence prediction, which badly under-scored RT-DETR (no NMS, many duplicates).
    """
    n_pred = len(pred_boxes)
    correct = np.zeros((n_pred, len(IOU_THRESHOLDS)), dtype=bool)
    if n_pred == 0 or len(gt_boxes) == 0:
        return correct

    iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)  # (M_gt, N_pred)
    iou_mat = iou_mat * (gt_cls[:, None] == pred_cls[None, :])
    thresholds = np.asarray(IOU_THRESHOLDS, dtype=np.float32)
    matched = np.zeros((len(gt_boxes), len(thresholds)), dtype=bool)
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou_mat >= thresholds.min()).any(0)):
        available = np.where(matched, 0.0, iou_mat[:, j, None])
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        correct[j] = hits
        matched[k, cols] |= hits
    return correct

    iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)  # (M_gt, N_pred)
    same_cls = gt_cls[:, None] == pred_cls[None, :]

    for t_idx, thr in enumerate(IOU_THRESHOLDS):
        valid = iou_mat * same_cls
        matches = np.argwhere(valid >= thr)
        if len(matches) == 0:
            continue
        if len(matches) > 1:
            ious = valid[matches[:, 0], matches[:, 1]]
            order = np.argsort(-ious, kind="stable")
            matches = matches[order]
            used_gt: set[int] = set()
            used_pred: set[int] = set()
            for gi, pi in matches:
                gi_i, pi_i = int(gi), int(pi)
                if gi_i not in used_gt and pi_i not in used_pred:
                    used_gt.add(gi_i)
                    used_pred.add(pi_i)
                    correct[pi_i, t_idx] = True
        else:
            correct[int(matches[0, 1]), t_idx] = True
    return correct


def compute_subset_metrics(records: list[dict]) -> dict:
    """Compute mAP@50, mAP@50-95, P, R, and per-class AP@50 for a list of image records."""
    tp_list, conf_list, pcls_list, tcls_list = [], [], [], []
    for rec in records:
        if len(rec["pred_cls"]) > 0:
            tp_list.append(rec["tp10"])
            conf_list.append(rec["pred_conf"])
            pcls_list.append(rec["pred_cls"])
        if len(rec["gt_cls"]) > 0:
            tcls_list.append(rec["gt_cls"])

    if not tcls_list:
        return {"images": len(records), "gt_boxes": 0, "precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0, "per_class": {}}

    target_cls = np.concatenate(tcls_list)
    if not tp_list:
        return {"images": len(records), "gt_boxes": int(len(target_cls)), "precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0, "per_class": {}}

    tp_arr = np.concatenate(tp_list, axis=0)
    conf_arr = np.concatenate(conf_list, axis=0)
    pcls_arr = np.concatenate(pcls_list, axis=0)

    _, _, p, r, _, ap, unique_classes, *_ = ap_per_class(
        tp_arr,
        conf_arr,
        pcls_arr,
        target_cls,
        plot=False,
        names=CLASS_NAMES,
    )

    per_class = {}
    gt_counts = Counter(int(c) for c in target_cls)
    for idx, cid in enumerate(unique_classes):
        cid_i = int(cid)
        cname = CLASS_NAMES[cid_i]
        per_class[cname] = {
            "gt_boxes": gt_counts.get(cid_i, 0),
            "precision": round(float(p[idx]), 4),
            "recall": round(float(r[idx]), 4),
            "mAP50": round(float(ap[idx, 0]), 4),
            "mAP50_95": round(float(ap[idx].mean()), 4),
        }

    return {
        "images": len(records),
        "gt_boxes": int(len(target_cls)),
        "precision": round(float(p.mean()), 4) if len(p) else 0.0,
        "recall": round(float(r.mean()), 4) if len(r) else 0.0,
        "mAP50": round(float(ap[:, 0].mean()), 4) if len(ap) else 0.0,
        "mAP50_95": round(float(ap.mean()), 4) if len(ap) else 0.0,
        "per_class": per_class,
    }


def analyze_conf_iou50_details(
    records: list[dict],
    conf_by_class: dict[int, float],
    imgsz: int = 800,
) -> dict:
    """Analyze object-size recall and class-agnostic misclassification matrix at IoU=0.50."""
    size_stats: dict[str, dict[str, list[int]]] = {
        cname: {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
        for cname in CLASS_ORDER
    }
    source_confusion: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    image_errors: list[dict] = []

    for rec in records:
        gt_cls = rec["gt_cls"]
        gt_boxes = rec["gt_boxes"]
        img_w, img_h = rec["img_wh"]
        scale = imgsz / max(img_w, img_h)

        # Filter predictions by per-class confidence threshold
        keep_mask = np.array(
            [float(c) >= conf_by_class[int(cid)] for cid, c in zip(rec["pred_cls"], rec["pred_conf"])],
            dtype=bool,
        ) if len(rec["pred_cls"]) else np.zeros((0,), dtype=bool)
        p_cls = rec["pred_cls"][keep_mask]
        p_boxes = rec["pred_boxes"][keep_mask]
        p_conf = rec["pred_conf"][keep_mask]

        iou_mat = compute_iou_matrix(gt_boxes, p_boxes)  # (M_gt, N_pred)

        # Greedy class-agnostic matching (same policy as Ultralytics ConfusionMatrix)
        gt_match = np.full(len(gt_cls), -1, dtype=np.int32)
        if len(gt_cls) > 0 and len(p_cls) > 0:
            order = np.argsort(-p_conf, kind="stable")
            iou_work = iou_mat.copy()
            for pi in order:
                gi = int(iou_work[:, pi].argmax())
                if iou_work[gi, pi] >= 0.50:
                    gt_match[gi] = int(pi)
                    iou_work[gi, :] = -1.0

        matched_preds = set(int(x) for x in gt_match if x >= 0)

        # Size bucket + GT outcomes
        tp_boxes_vis, fp_boxes_vis, fn_boxes_vis, miscls_vis = [], [], [], []
        moto_misses = 0
        miscls_cnt = 0

        for gi, gcid in enumerate(gt_cls):
            cname = CLASS_NAMES[int(gcid)]
            gx1, gy1, gx2, gy2 = gt_boxes[gi]
            area_800 = max(0.0, (gx2 - gx1) * scale) * max(0.0, (gy2 - gy1) * scale)
            if area_800 < 32.0 * 32.0:
                bucket = "small"
            elif area_800 < 96.0 * 96.0:
                bucket = "medium"
            else:
                bucket = "large"

            size_stats[cname][bucket][1] += 1
            pi = int(gt_match[gi])
            if pi >= 0:
                pcid = int(p_cls[pi])
                pname = CLASS_NAMES[pcid]
                source_confusion[rec["source"]][cname][pname] += 1
                if pcid == int(gcid):
                    size_stats[cname][bucket][0] += 1
                    tp_boxes_vis.append((cname, float(p_conf[pi]), gt_boxes[gi].tolist()))
                else:
                    miscls_cnt += 1
                    miscls_vis.append((f"{cname}->{pname}", float(p_conf[pi]), p_boxes[pi].tolist()))
            else:
                source_confusion[rec["source"]][cname]["missed_fn"] += 1
                if int(gcid) == 1:
                    moto_misses += 1
                fn_boxes_vis.append((f"MISS:{cname}", 1.0, gt_boxes[gi].tolist()))

        for pi, pcid in enumerate(p_cls):
            if pi not in matched_preds:
                pname = CLASS_NAMES[int(pcid)]
                source_confusion[rec["source"]]["background_fp"][pname] += 1
                fp_boxes_vis.append((f"FP:{pname}", float(p_conf[pi]), p_boxes[pi].tolist()))

        err_score = miscls_cnt * 2.5 + moto_misses * 2.0 + len(fn_boxes_vis) + 0.5 * len(fp_boxes_vis)
        if err_score > 0:
            image_errors.append(
                {
                    "filename": rec["filename"],
                    "path": rec["path"],
                    "source": rec["source"],
                    "weather": rec["weather"],
                    "err_score": err_score,
                    "miscls": miscls_cnt,
                    "moto_misses": moto_misses,
                    "fn": len(fn_boxes_vis),
                    "fp": len(fp_boxes_vis),
                    "tp_vis": tp_boxes_vis,
                    "miscls_vis": miscls_vis,
                    "fn_vis": fn_boxes_vis,
                    "fp_vis": fp_boxes_vis,
                }
            )

    # Summarize object-size recall
    size_summary = {}
    for cname in CLASS_ORDER:
        size_summary[cname] = {}
        for bucket in ("small", "medium", "large"):
            tp_cnt, total_cnt = size_stats[cname][bucket]
            rec_val = round(tp_cnt / total_cnt, 4) if total_cnt > 0 else None
            size_summary[cname][bucket] = {
                "tp": tp_cnt,
                "gt_total": total_cnt,
                "recall": rec_val,
            }

    # Summarize source confusions cleanly
    conf_summary = {}
    for src in SOURCE_ORDER:
        conf_summary[src] = {k: dict(v) for k, v in source_confusion[src].items()}

    image_errors.sort(key=lambda e: e["err_score"], reverse=True)
    return {
        "size_recall": size_summary,
        "source_confusion": conf_summary,
        "top_errors": image_errors[:12],
    }


def sweep_optimal_thresholds(records: list[dict]) -> dict:
    """Find F1-maximizing confidence threshold per class at IoU=0.50."""
    thresholds = np.round(np.arange(0.10, 0.76, 0.02), 2)
    gt_totals = Counter()
    all_tp50: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []
    all_pcls: list[np.ndarray] = []

    for rec in records:
        for cid in rec["gt_cls"]:
            gt_totals[int(cid)] += 1
        if len(rec["pred_cls"]) > 0:
            all_tp50.append(rec["tp10"][:, 0])
            all_conf.append(rec["pred_conf"])
            all_pcls.append(rec["pred_cls"])

    tp50 = np.concatenate(all_tp50)
    conf = np.concatenate(all_conf)
    pcls = np.concatenate(all_pcls)

    out = {"per_class": {}, "uniform_0_30": {}}
    for cid, cname in CLASS_NAMES.items():
        n_gt = gt_totals[cid]
        cls_mask = pcls == cid
        c_tp = tp50[cls_mask]
        c_conf = conf[cls_mask]

        best = {"conf": 0.30, "f1": -1.0, "precision": 0.0, "recall": 0.0}
        baseline = None
        for thr in thresholds:
            m = c_conf >= thr
            tp_n = int(c_tp[m].sum())
            fp_n = int(m.sum()) - tp_n
            prec = tp_n / max(tp_n + fp_n, 1)
            rec_v = tp_n / max(n_gt, 1)
            f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
            entry = {
                "conf": float(thr),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec_v, 4),
            }
            if abs(float(thr) - 0.30) < 1e-6:
                baseline = entry
            if f1 > best["f1"]:
                best = entry

        out["per_class"][cname] = best
        out["uniform_0_30"][cname] = baseline
    return out


def plot_domain_weather_size_chart(report: dict, out_path: Path) -> None:
    """Render 3-panel domain, weather, and object-size diagnostic chart."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    # Panel 1: Source Domains (mAP@50 & mAP@50-95)
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    srcs = [s for s in SOURCE_ORDER if s in report["by_source"]]
    x = np.arange(len(srcs))
    map50_vals = [report["by_source"][s]["mAP50"] * 100 for s in srcs]
    map95_vals = [report["by_source"][s]["mAP50_95"] * 100 for s in srcs]
    b1 = ax.bar(x - 0.18, map50_vals, width=0.34, color="#38bdf8", label="mAP@50 (%)")
    b2 = ax.bar(x + 0.18, map95_vals, width=0.34, color="#818cf8", label="mAP@50-95 (%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n({report['by_source'][s]['images']} imgs)" for s in srcs], color="#e2e8f0", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("1. Domain (Kaynak) Bazlı Performans", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")

    # Panel 2: UA-DETRAC Weather Breakdown
    ax = axes[1]
    ax.set_facecolor("#1e293b")
    weathers = [w for w in WEATHER_ORDER if w in report["by_weather"]]
    xw = np.arange(len(weathers))
    w_m50 = [report["by_weather"][w]["mAP50"] * 100 for w in weathers]
    w_rec = [report["by_weather"][w]["recall"] * 100 for w in weathers]
    wb1 = ax.bar(xw - 0.18, w_m50, width=0.34, color="#4ade80", label="mAP@50 (%)")
    wb2 = ax.bar(xw + 0.18, w_rec, width=0.34, color="#fbbf24", label="Recall (%)")
    for bar in list(wb1) + list(wb2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels([f"{w}\n({report['by_weather'][w]['images']} imgs)" for w in weathers], color="#e2e8f0", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("2. UA-DETRAC Hava Koşulu Performansı", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")

    # Panel 3: Recall by Object Size (Small / Medium / Large) per Class
    ax = axes[2]
    ax.set_facecolor("#1e293b")
    xc = np.arange(len(CLASS_ORDER))
    size_colors = {"small": "#f87171", "medium": "#fbbf24", "large": "#4ade80"}
    offsets = {"small": -0.25, "medium": 0.0, "large": 0.25}
    for bucket in ("small", "medium", "large"):
        vals = [
            (report["size_recall"][c][bucket]["recall"] or 0.0) * 100
            for c in CLASS_ORDER
        ]
        bars = ax.bar(xc + offsets[bucket], vals, width=0.24, color=size_colors[bucket], label=bucket.capitalize())
        for bar, c in zip(bars, CLASS_ORDER):
            gt_n = report["size_recall"][c][bucket]["gt_total"]
            if gt_n > 0:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(CLASS_ORDER, color="#e2e8f0", fontsize=10.5)
    ax.set_ylim(0, 108)
    ax.set_title("3. Nesne Boyutuna Göre Recall (800px Ölçek)", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")

    fig.suptitle(
        "Ana Model (YOLO11m 4-Kaynak @ 800px) — Alan, Hava Koşulu ve Nesne Boyutu Hata Analizi (1,535 Val Kare)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_top_error_cases(top_errors: list[dict], out_path: Path) -> None:
    """Render 2x3 contact sheet of the 6 hardest validation error frames."""
    selected = top_errors[:6]
    fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")

    for ax, err in zip(axes.flat, selected):
        img = load_image_unicode(Path(err["path"]))
        canvas = img.copy()

        # Subtle green for TPs
        for cname, conf, box in err["tp_vis"]:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 190, 80), 1, lineType=cv2.LINE_AA)

        # Bright yellow for Missed GT (FN)
        for lbl, _, box in err["fn_vis"]:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 3, lineType=cv2.LINE_AA)
            cv2.putText(canvas, lbl, (max(2, x1), max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2, cv2.LINE_AA)

        # Crimson red for Misclassifications & False Positives
        for lbl, conf, box in err["miscls_vis"] + err["fp_vis"]:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 40, 240), 2, lineType=cv2.LINE_AA)
            cv2.putText(canvas, f"{lbl} {conf:.2f}", (max(2, x1), min(canvas.shape[0] - 4, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 240), 2, cv2.LINE_AA)

        ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{err['source']} ({err['weather']}) — {err['filename']}\n"
            f"Yanlış Sınıf: {err['miscls']} | Kaçan (FN): {err['fn']} (Moto: {err['moto_misses']}) | FP: {err['fp']}",
            color="#f8fafc",
            fontsize=10,
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")

    fig.suptitle(
        "En Yüksek Hatalı 6 Doğrulama Karesi  |  Sarı: Kaçan (FN)  •  Kırmızı: Yanlış Sınıf / FP  •  Yeşil: Doğru TP",
        color="#fbbf24",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze domain, weather, object-size, and error cases on val set.")
    parser.add_argument("--weights", type=Path, default=Path("runs/yolo11m_4source_800/weights/best.pt"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("unified_traffic_dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/error_analysis"))
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    meta_path = args.dataset_dir / "dataset_metadata.csv"
    with open(meta_path, "r", encoding="utf-8") as f:
        val_meta = [r for r in csv.DictReader(f) if r["split"] == "val"]

    img_paths = [str(args.dataset_dir / "images" / "val" / r["filename"]) for r in val_meta]
    lbl_paths = [args.dataset_dir / "labels" / "val" / (Path(r["filename"]).stem + ".txt") for r in val_meta]

    model = _load_model(args.weights)
    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = torch.cuda.is_available() and not _is_rtdetr(model)
    print(f"Running batched inference on {len(img_paths)} val images (device={device}, half={use_half}, batch={args.batch})...")
    t0 = time.time()
    records: list[dict] = []

    for start in range(0, len(img_paths), args.batch):
        batch_imgs = img_paths[start : start + args.batch]
        batch_meta = val_meta[start : start + args.batch]
        batch_lbls = lbl_paths[start : start + args.batch]

        preds = model.predict(
            source=batch_imgs,
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.60,
            max_det=300,
            half=use_half,
            device=device,
            verbose=False,
        )

        for res, meta, lbl_p, img_p in zip(preds, batch_meta, batch_lbls, batch_imgs):
            img_h, img_w = res.orig_shape
            gt_cls, gt_boxes = read_gt_boxes_xyxy(lbl_p, img_w, img_h)

            if res.boxes is not None and len(res.boxes) > 0:
                p_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                p_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
                p_cls = res.boxes.cls.cpu().numpy().astype(np.int32)
                order = np.argsort(-p_conf, kind="stable")
                p_boxes, p_conf, p_cls = p_boxes[order], p_conf[order], p_cls[order]
            else:
                p_boxes = np.zeros((0, 4), dtype=np.float32)
                p_conf = np.zeros((0,), dtype=np.float32)
                p_cls = np.zeros((0,), dtype=np.int32)

            tp10 = match_predictions_10iou(p_boxes, p_cls, gt_boxes, gt_cls)
            records.append(
                {
                    "filename": meta["filename"],
                    "path": img_p,
                    "source": meta["source"],
                    "weather": meta["weather"],
                    "img_wh": (img_w, img_h),
                    "gt_cls": gt_cls,
                    "gt_boxes": gt_boxes,
                    "pred_boxes": p_boxes,
                    "pred_conf": p_conf,
                    "pred_cls": p_cls,
                    "tp10": tp10,
                }
            )

    elapsed = time.time() - t0
    print(f"Inference & 10-IoU matching completed in {elapsed:.1f}s ({elapsed/len(records):.3f}s/img).")

    overall = compute_subset_metrics(records)
    by_source = {
        src: compute_subset_metrics([r for r in records if r["source"] == src])
        for src in SOURCE_ORDER
    }
    by_weather = {
        w: compute_subset_metrics([r for r in records if r["source"] == "ua_detrac" and r["weather"] == w])
        for w in WEATHER_ORDER
    }

    opt_thresholds = sweep_optimal_thresholds(records)
    uniform_details = analyze_conf_iou50_details(records, {0: 0.30, 1: 0.30, 2: 0.30, 3: 0.30}, imgsz=args.imgsz)

    report = {
        "weights": str(args.weights).replace("\\", "/"),
        "val_images": len(records),
        "elapsed_seconds": round(elapsed, 2),
        "overall": overall,
        "by_source": by_source,
        "by_weather": by_weather,
        "size_recall": uniform_details["size_recall"],
        "source_confusion": uniform_details["source_confusion"],
        "top_error_cases": [
            {k: v for k, v in e.items() if not k.endswith("_vis")}
            for e in uniform_details["top_errors"]
        ],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "domain_error_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out_dir / "optimal_thresholds.json").write_text(json.dumps(opt_thresholds, indent=2), encoding="utf-8")

    plot_domain_weather_size_chart(report, args.out_dir / "domain_weather_chart.jpg")
    plot_top_error_cases(uniform_details["top_errors"], args.out_dir / "top_error_cases.jpg")

    print("\n=== OVERALL ===")
    print(f"  imgs={overall['images']} | mAP@50={overall['mAP50']:.4f} | mAP@50-95={overall['mAP50_95']:.4f} | P={overall['precision']:.4f} | R={overall['recall']:.4f}")
    print("\n=== BY SOURCE DOMAIN ===")
    for s, m in by_source.items():
        cls_str = ", ".join(f"{c}={v['mAP50']:.3f}" for c, v in m["per_class"].items())
        print(f"  {s:<10} ({m['images']:>3} imgs): mAP50={m['mAP50']:.4f} | mAP50-95={m['mAP50_95']:.4f} | {cls_str}")
    print("\n=== BY UA-DETRAC WEATHER ===")
    for w, m in by_weather.items():
        print(f"  {w:<10} ({m['images']:>3} imgs): mAP50={m['mAP50']:.4f} | mAP50-95={m['mAP50_95']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f}")
    print("\n=== RECALL BY OBJECT SIZE (800px, conf=0.30, IoU=0.50) ===")
    for c in CLASS_ORDER:
        s_str = " | ".join(
            f"{b}: {(uniform_details['size_recall'][c][b]['recall']*100 if uniform_details['size_recall'][c][b]['recall'] is not None else 0):.1f}% ({uniform_details['size_recall'][c][b]['tp']}/{uniform_details['size_recall'][c][b]['gt_total']})"
            for b in ("small", "medium", "large")
        )
        print(f"  {c:<10}: {s_str}")
    print("\n=== PER-CLASS OPTIMAL F1 THRESHOLDS vs conf=0.30 ===")
    for c in CLASS_ORDER:
        b = opt_thresholds["per_class"][c]
        u = opt_thresholds["uniform_0_30"][c]
        print(f"  {c:<10}: opt conf={b['conf']:.2f} (F1={b['f1']:.4f}, P={b['precision']:.3f}, R={b['recall']:.3f}) vs 0.30 (F1={u['f1']:.4f})")


if __name__ == "__main__":
    main()
