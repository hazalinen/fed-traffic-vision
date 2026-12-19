"""Multi-model Weighted Boxes Fusion (WBF) ensemble evaluator and visual inference tool.

Fuses bounding-box predictions from two or more YOLO checkpoints (e.g., YOLO11l + YOLO11m
+ YOLO11m-P2) without requiring extra training or third-party ensemble packages.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze_errors_and_domains import (
    CLASS_NAMES,
    CLASS_ORDER,
    SOURCE_ORDER,
    WEATHER_ORDER,
    compute_iou_matrix,
    compute_subset_metrics,
    load_image_unicode,
    match_predictions_10iou,
    read_gt_boxes_xyxy,
)
from src.infer_test_photo import (
    build_comparison_figure,
    draw_detections,
    save_image_unicode,
)


def _is_rtdetr(model) -> bool:
    """True for RT-DETR weights, also when they were loaded through ``YOLO(...)``."""
    inner = getattr(model, "model", None)
    return model.__class__.__name__ == "RTDETR" or "RTDETR" in type(inner).__name__


def _load_model(weights):
    """Load YOLO or RT-DETR weights with the matching Ultralytics wrapper (RT-DETR needs its own predictor)."""
    from ultralytics import RTDETR, YOLO

    model = YOLO(str(weights))
    return RTDETR(str(weights)) if _is_rtdetr(model) else model


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thr: float):
    """Class-wise greedy NMS in numpy (used to clean RT-DETR's duplicate queries before fusion)."""
    if len(boxes) == 0 or iou_thr <= 0.0:
        return boxes, scores, labels
    keep_all: list[int] = []
    for cls_id in np.unique(labels):
        idx = np.where(labels == cls_id)[0]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while len(idx):
            i = idx[0]
            keep_all.append(int(i))
            if len(idx) == 1:
                break
            ious = compute_iou_matrix(boxes[i : i + 1], boxes[idx[1:]])[0]
            idx = idx[1:][ious < iou_thr]
    keep = np.array(sorted(keep_all, key=lambda k: -scores[k]), dtype=np.int64)
    return boxes[keep], scores[keep], labels[keep]


def fuse_image(
    boxes_list, scores_list, labels_list, img_w: int, img_h: int, args, model_weights
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse one image's per-model predictions with the method chosen by ``--fusion``."""
    if args.pre_nms_iou > 0.0:
        cleaned = [nms_per_class(b, s, l, args.pre_nms_iou) for b, s, l in zip(boxes_list, scores_list, labels_list)]
        boxes_list = [c[0] for c in cleaned]
        scores_list = [c[1] for c in cleaned]
        labels_list = [c[2] for c in cleaned]

    if args.fusion == "none":
        # Calibration mode: plain concatenation (meant for a single model; checks this metric vs Ultralytics val).
        boxes = np.concatenate([np.asarray(b, dtype=np.float32).reshape(-1, 4) for b in boxes_list])
        scores = np.concatenate([np.asarray(s, dtype=np.float32) for s in scores_list])
        labels = np.concatenate([np.asarray(l, dtype=np.int32) for l in labels_list])
        order = np.argsort(-scores, kind="stable")
        return boxes[order], scores[order], labels[order]

    if args.fusion == "custom":
        return weighted_boxes_fusion_single_image(
            boxes_list=boxes_list,
            scores_list=scores_list,
            labels_list=labels_list,
            weights=model_weights,
            iou_thr=args.iou_thr,
            skip_box_thr=args.skip_box_thr,
        )

    # Standard WBF (ZFTurbo ensemble-boxes), normalised 0-1 coordinates.
    from ensemble_boxes import weighted_boxes_fusion

    scale = np.array([img_w, img_h, img_w, img_h], dtype=np.float32)
    norm_boxes = [np.clip(np.asarray(b, dtype=np.float32).reshape(-1, 4) / scale, 0.0, 1.0) for b in boxes_list]
    if sum(len(b) for b in norm_boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Zero area box skipped" for boxes clipped at the image edge
        fb, fs, fl = weighted_boxes_fusion(
            [b.tolist() for b in norm_boxes],
            [np.asarray(s, dtype=np.float32).tolist() for s in scores_list],
            [np.asarray(l, dtype=np.int32).tolist() for l in labels_list],
            weights=list(model_weights),
            iou_thr=args.iou_thr,
            skip_box_thr=args.skip_box_thr,
            conf_type=args.conf_type,
        )
    fb = (np.asarray(fb, dtype=np.float32).reshape(-1, 4) * scale).astype(np.float32)
    fs = np.asarray(fs, dtype=np.float32)
    fl = np.asarray(fl).astype(np.int32)
    order = np.argsort(-fs, kind="stable")
    return fb[order], fs[order], fl[order]


def _cache_file(cache_dir: Path, w_path, imgsz: int, aug: bool, sahi_tag: str = "") -> Path:
    """Per-model prediction cache file (one inference pass, many fusion settings)."""
    w = Path(w_path)
    tag = f"{w.parent.name}_{w.stem}_{imgsz}_{'tta' if aug else 'std'}{sahi_tag}"
    return cache_dir / f"preds_{tag}.npz"


def _sahi_tag(args) -> str:
    return f"_sahi{args.sahi_slice}o{int(round(100 * args.sahi_overlap))}" if args.sahi else ""


def _sahi_predict_all(w_path, img_paths: list[str], args, device) -> tuple[list, list, list, list]:
    """Sliced inference (SAHI): full image + overlapping tiles, merged per image."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(w_path),
        confidence_threshold=args.sahi_conf,
        device=("cuda:0" if device in (0, "0") else str(device)) if device != "" else None,
        image_size=args.imgsz,
    )
    boxes, scores, labels, shapes = [], [], [], []
    for k, path in enumerate(img_paths):
        res = get_sliced_prediction(
            path,
            det,
            slice_height=args.sahi_slice,
            slice_width=args.sahi_slice,
            overlap_height_ratio=args.sahi_overlap,
            overlap_width_ratio=args.sahi_overlap,
            perform_standard_pred=True,
            postprocess_type=args.sahi_postprocess,
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        shapes.append((int(res.image_height), int(res.image_width)))
        objs = res.object_prediction_list
        if objs:
            boxes.append(np.array([o.bbox.to_xyxy() for o in objs], dtype=np.float32))
            scores.append(np.array([o.score.value for o in objs], dtype=np.float32))
            labels.append(np.array([o.category.id for o in objs], dtype=np.int32))
        else:
            boxes.append(np.zeros((0, 4), np.float32))
            scores.append(np.zeros((0,), np.float32))
            labels.append(np.zeros((0,), np.int32))
        if (k + 1) % 250 == 0:
            print(f"    SAHI {k + 1}/{len(img_paths)}")
    return boxes, scores, labels, shapes


def weighted_boxes_fusion_single_image(
    boxes_list: Sequence[np.ndarray],
    scores_list: Sequence[np.ndarray],
    labels_list: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse multi-model xyxy predictions for a single image using Weighted Boxes Fusion.

    Args:
        boxes_list: Per-model arrays of shape (N_m, 4) in pixel xyxy coordinates.
        scores_list: Per-model arrays of shape (N_m,) confidence scores.
        labels_list: Per-model arrays of shape (N_m,) integer class IDs.
        weights: Relative importance weights per model (defaults to 1.0 each).
        iou_thr: Minimum IoU threshold to merge a candidate box into a cluster.
        skip_box_thr: Minimum raw confidence threshold before weighting.

    Returns:
        Tuple of (fused_boxes (K, 4) float32, fused_scores (K,) float32, fused_labels (K,) int32),
        sorted descending by fused score.
    """
    num_models = len(boxes_list)
    if num_models == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    if weights is None:
        model_weights = [1.0] * num_models
    else:
        if len(weights) != num_models:
            raise ValueError(f"Expected {num_models} model weights, got {len(weights)}.")
        model_weights = [float(w) for w in weights]

    weight_sum = float(sum(model_weights))
    if weight_sum <= 0.0:
        raise ValueError("Sum of model weights must be positive.")

    per_class_candidates: dict[int, list[tuple[np.ndarray, float]]] = {}
    for m_idx in range(num_models):
        boxes = np.asarray(boxes_list[m_idx], dtype=np.float64)
        scores = np.asarray(scores_list[m_idx], dtype=np.float64)
        labels = np.asarray(labels_list[m_idx], dtype=np.int32)
        if len(boxes) == 0:
            continue

        w_m = model_weights[m_idx]
        keep = scores >= skip_box_thr
        if not np.any(keep):
            continue

        for box, score, cls_id in zip(boxes[keep], scores[keep], labels[keep]):
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            per_class_candidates.setdefault(int(cls_id), []).append((box, float(score) * w_m))

    if not per_class_candidates:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[int] = []

    for cls_id, cands in per_class_candidates.items():
        cands.sort(key=lambda item: item[1], reverse=True)
        cluster_avg_boxes: list[np.ndarray] = []
        cluster_sum_boxes: list[np.ndarray] = []
        cluster_sum_ws: list[float] = []

        for box, ws in cands:
            if not cluster_avg_boxes:
                cluster_avg_boxes.append(box.copy())
                cluster_sum_boxes.append(box * ws)
                cluster_sum_ws.append(ws)
                continue

            avg_arr = np.vstack(cluster_avg_boxes).astype(np.float32)
            ious = compute_iou_matrix(box[None, :].astype(np.float32), avg_arr)[0]
            best_idx = int(np.argmax(ious))
            if float(ious[best_idx]) >= iou_thr:
                new_sum_ws = cluster_sum_ws[best_idx] + ws
                new_sum_box = cluster_sum_boxes[best_idx] + box * ws
                cluster_sum_ws[best_idx] = new_sum_ws
                cluster_sum_boxes[best_idx] = new_sum_box
                cluster_avg_boxes[best_idx] = new_sum_box / new_sum_ws
            else:
                cluster_avg_boxes.append(box.copy())
                cluster_sum_boxes.append(box * ws)
                cluster_sum_ws.append(ws)

        for avg_box, total_ws in zip(cluster_avg_boxes, cluster_sum_ws):
            fused_score = float(np.clip(total_ws / weight_sum, 0.0, 1.0))
            out_boxes.append(avg_box)
            out_scores.append(fused_score)
            out_labels.append(cls_id)

    fused_boxes = np.vstack(out_boxes).astype(np.float32)
    fused_scores = np.array(out_scores, dtype=np.float32)
    fused_labels = np.array(out_labels, dtype=np.int32)

    order = np.argsort(-fused_scores, kind="stable")
    return fused_boxes[order], fused_scores[order], fused_labels[order]


def parse_class_conf_arg(raw: str | None, default_conf: float) -> dict[str, float]:
    """Parse comma-separated class=threshold overrides into a per-class map."""
    thresholds = {cname: default_conf for cname in CLASS_ORDER}
    if not raw:
        return thresholds
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --class-conf item '{part}'; expected class=float.")
        cname, val_str = part.split("=", 1)
        cname = cname.strip()
        if cname not in thresholds:
            raise ValueError(f"Unknown class '{cname}' in --class-conf; expected one of {CLASS_ORDER}.")
        thresholds[cname] = float(val_str.strip())
    return thresholds


def _resolve_device(device_arg: str) -> int | str:
    import torch

    if device_arg:
        return int(device_arg) if device_arg.isdigit() else device_arg
    return 0 if torch.cuda.is_available() else "cpu"


def run_benchmark(args: argparse.Namespace) -> None:
    """Evaluate WBF ensemble across the validation benchmark split."""
    import torch
    from ultralytics import YOLO

    dataset_dir: Path = args.dataset_dir
    meta_path = dataset_dir / "dataset_metadata.csv"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            val_meta = [r for r in csv.DictReader(f) if r["split"] == "val"]
    else:
        val_imgs = sorted((dataset_dir / "images" / "val").glob("*"))
        val_meta = [{"filename": p.name, "source": "unknown", "weather": "unknown"} for p in val_imgs]

    if not val_meta:
        raise RuntimeError(f"No validation images found under {dataset_dir}")

    img_paths = [str(dataset_dir / "images" / "val" / r["filename"]) for r in val_meta]
    lbl_paths = [dataset_dir / "labels" / "val" / (Path(r["filename"]).stem + ".txt") for r in val_meta]

    model_weights = args.model_weights if args.model_weights else [1.0] * len(args.weights)
    if len(model_weights) != len(args.weights):
        raise ValueError("--model-weights length must match --weights length.")

    device = _resolve_device(args.device)
    use_half = torch.cuda.is_available() and device != "cpu" and not args.augment
    n_imgs = len(img_paths)

    per_model_boxes: list[list[np.ndarray]] = [[] for _ in args.weights]
    per_model_scores: list[list[np.ndarray]] = [[] for _ in args.weights]
    per_model_labels: list[list[np.ndarray]] = [[] for _ in args.weights]
    orig_shapes: list[tuple[int, int]] = []

    t0 = time.time()
    for m_idx, w_path in enumerate(args.weights):
        cache_hit = None
        if args.cache_dir is not None:
            cf_aug = _cache_file(args.cache_dir, w_path, args.imgsz, args.augment and not args.sahi, _sahi_tag(args))
            cf_std = _cache_file(args.cache_dir, w_path, args.imgsz, False, _sahi_tag(args))
            if cf_aug.exists():
                cache_hit = cf_aug
            elif cf_std.exists() and bool(np.load(cf_std, allow_pickle=True)["is_rtdetr"]):
                cache_hit = cf_std  # RT-DETR never uses TTA, so its plain predictions are the right ones
        if cache_hit is not None:
            data = np.load(cache_hit, allow_pickle=True)
            if list(data["files"]) == img_paths:
                print(f"[{m_idx + 1}/{len(args.weights)}] Cached predictions: {cache_hit}")
                per_model_boxes[m_idx] = list(data["boxes"])
                per_model_scores[m_idx] = list(data["scores"])
                per_model_labels[m_idx] = list(data["labels"])
                if m_idx == 0:
                    orig_shapes = [tuple(int(v) for v in hw) for hw in data["shapes"]]
                continue
            print(f"[{m_idx + 1}/{len(args.weights)}] Cache {cache_hit} is for other images; re-running inference.")

        model = _load_model(w_path)
        is_rtdetr = _is_rtdetr(model)
        model_aug = args.augment and not is_rtdetr and not args.sahi
        model_half = use_half and not is_rtdetr
        model_shapes: list[tuple[int, int]] = []
        if args.sahi:
            if is_rtdetr:
                raise ValueError("--sahi is only supported for YOLO weights.")
            print(f"[{m_idx + 1}/{len(args.weights)}] SAHI sliced inference: {w_path} "
                  f"(slice={args.sahi_slice}, overlap={args.sahi_overlap}, imgsz={args.imgsz})")
            b, sc, lb, model_shapes = _sahi_predict_all(w_path, img_paths, args, device)
            per_model_boxes[m_idx], per_model_scores[m_idx], per_model_labels[m_idx] = b, sc, lb
        else:
            print(
                f"[{m_idx + 1}/{len(args.weights)}] Running inference: {w_path} "
                f"({'RT-DETR FP32' if is_rtdetr else 'YOLO'}, imgsz={args.imgsz}, TTA={model_aug})"
            )
            for start in range(0, n_imgs, args.batch):
                batch_imgs = img_paths[start : start + args.batch]
                preds = model.predict(
                    source=batch_imgs,
                    imgsz=args.imgsz,
                    conf=0.001,
                    iou=0.65,
                    max_det=300,
                    augment=model_aug,
                    half=model_half,
                    device=device,
                    verbose=False,
                )
                for res in preds:
                    model_shapes.append((int(res.orig_shape[0]), int(res.orig_shape[1])))
                    if res.boxes is not None and len(res.boxes) > 0:
                        per_model_boxes[m_idx].append(res.boxes.xyxy.cpu().numpy().astype(np.float32))
                        per_model_scores[m_idx].append(res.boxes.conf.cpu().numpy().astype(np.float32))
                        per_model_labels[m_idx].append(res.boxes.cls.cpu().numpy().astype(np.int32))
                    else:
                        per_model_boxes[m_idx].append(np.zeros((0, 4), dtype=np.float32))
                        per_model_scores[m_idx].append(np.zeros((0,), dtype=np.float32))
                        per_model_labels[m_idx].append(np.zeros((0,), dtype=np.int32))
        if m_idx == 0 or not orig_shapes:
            orig_shapes = model_shapes
        if args.cache_dir is not None:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            cf = _cache_file(args.cache_dir, w_path, args.imgsz, model_aug, _sahi_tag(args))

            def obj(arrs):  # ragged per-image arrays stored as a 1-D object array
                out = np.empty(len(arrs), dtype=object)
                for k, a in enumerate(arrs):
                    out[k] = a
                return out

            np.savez(
                cf,
                files=np.array(img_paths),
                is_rtdetr=np.array(is_rtdetr),
                shapes=np.array(model_shapes, dtype=np.int32),
                boxes=obj(per_model_boxes[m_idx]),
                scores=obj(per_model_scores[m_idx]),
                labels=obj(per_model_labels[m_idx]),
            )
            print(f"    saved predictions: {cf}")

    records: list[dict] = []
    for idx, (meta, lbl_p, img_p) in enumerate(zip(val_meta, lbl_paths, img_paths)):
        img_h, img_w = orig_shapes[idx]
        gt_cls, gt_boxes = read_gt_boxes_xyxy(lbl_p, img_w, img_h)

        fused_boxes, fused_scores, fused_cls = fuse_image(
            [per_model_boxes[m][idx] for m in range(len(args.weights))],
            [per_model_scores[m][idx] for m in range(len(args.weights))],
            [per_model_labels[m][idx] for m in range(len(args.weights))],
            img_w,
            img_h,
            args,
            model_weights,
        )
        if len(fused_scores) > args.max_det:
            fused_boxes, fused_scores, fused_cls = (
                fused_boxes[: args.max_det],
                fused_scores[: args.max_det],
                fused_cls[: args.max_det],
            )
        tp10 = match_predictions_10iou(fused_boxes, fused_cls, gt_boxes, gt_cls)
        records.append(
            {
                "filename": meta["filename"],
                "path": img_p,
                "source": meta["source"],
                "weather": meta["weather"],
                "img_wh": (img_w, img_h),
                "gt_cls": gt_cls,
                "gt_boxes": gt_boxes,
                "pred_boxes": fused_boxes,
                "pred_conf": fused_scores,
                "pred_cls": fused_cls,
                "tp10": tp10,
            }
        )

    elapsed = time.time() - t0
    overall = compute_subset_metrics(records)
    by_source = {
        src: compute_subset_metrics([r for r in records if r["source"] == src])
        for src in SOURCE_ORDER
        if any(r["source"] == src for r in records)
    }
    by_weather = {
        w: compute_subset_metrics([r for r in records if r["source"] == "ua_detrac" and r["weather"] == w])
        for w in WEATHER_ORDER
        if any(r["source"] == "ua_detrac" and r["weather"] == w for r in records)
    }

    print("\n" + "=" * 72)
    print(
        f"  ENSEMBLE EVALUATION ({len(args.weights)} models, fusion={args.fusion}, weights={model_weights}, "
        f"iou_thr={args.iou_thr}, skip_box_thr={args.skip_box_thr}, pre_nms_iou={args.pre_nms_iou})"
    )
    print("=" * 72)
    print(
        f"OVERALL ({overall['images']} imgs, {overall['gt_boxes']} boxes): "
        f"mAP@50={overall['mAP50']:.4f} | mAP@50-95={overall['mAP50_95']:.4f} | "
        f"P={overall['precision']:.4f} | R={overall['recall']:.4f}"
    )
    print(f"{'Class':<14} | {'Precision':>10} | {'Recall':>10} | {'mAP@50':>10} | {'mAP@50-95':>10}")
    print("-" * 66)
    for cname in CLASS_ORDER:
        cm = overall["per_class"].get(cname)
        if cm:
            print(
                f"{cname:<14} | {cm['precision']:>10.4f} | {cm['recall']:>10.4f} | "
                f"{cm['mAP50']:>10.4f} | {cm['mAP50_95']:>10.4f}"
            )
    if by_source:
        print("\nBy Source Domain:")
        for src, sm in by_source.items():
            cls_str = ", ".join(f"{c}={v['mAP50']:.3f}" for c, v in sm["per_class"].items())
            print(f"  {src:<10} ({sm['images']:>4} imgs): mAP50={sm['mAP50']:.4f} | mAP50-95={sm['mAP50_95']:.4f} | {cls_str}")
    if by_weather:
        print("\nBy UA-DETRAC Weather:")
        for w, wm in by_weather.items():
            print(f"  {w:<10} ({wm['images']:>4} imgs): mAP50={wm['mAP50']:.4f} | mAP50-95={wm['mAP50_95']:.4f}")
    print(f"\nCompleted in {elapsed:.1f}s")

    if args.out_json:
        payload = {
            "weights": [str(w).replace("\\", "/") for w in args.weights],
            "model_weights": model_weights,
            "iou_thr": args.iou_thr,
            "fusion": args.fusion,
            "skip_box_thr": args.skip_box_thr,
            "conf_type": args.conf_type,
            "pre_nms_iou": args.pre_nms_iou,
            "max_det": args.max_det,
            "imgsz": args.imgsz,
            "augment": args.augment,
            "elapsed_seconds": round(elapsed, 2),
            "overall": overall,
            "by_source": by_source,
            "by_weather": by_weather,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report: {args.out_json}")


def run_visual_inference(args: argparse.Namespace) -> None:
    """Run WBF ensemble visual prediction on a single real-world test image."""
    import torch
    from ultralytics import YOLO

    orig_bgr = load_image_unicode(args.image)
    model_weights = args.model_weights if args.model_weights else [1.0] * len(args.weights)
    if len(model_weights) != len(args.weights):
        raise ValueError("--model-weights length must match --weights length.")

    class_confs = parse_class_conf_arg(args.class_conf, args.conf)
    device = _resolve_device(args.device)
    use_half = torch.cuda.is_available() and device != "cpu" and not args.augment

    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for w_path in args.weights:
        model = _load_model(w_path)
        is_rtdetr = _is_rtdetr(model)
        res = model.predict(
            source=orig_bgr,
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.65,
            max_det=300,
            augment=args.augment and not is_rtdetr,
            half=use_half and not is_rtdetr,
            device=device,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_list.append(res.boxes.xyxy.cpu().numpy().astype(np.float32))
            scores_list.append(res.boxes.conf.cpu().numpy().astype(np.float32))
            labels_list.append(res.boxes.cls.cpu().numpy().astype(np.int32))
        else:
            boxes_list.append(np.zeros((0, 4), dtype=np.float32))
            scores_list.append(np.zeros((0,), dtype=np.float32))
            labels_list.append(np.zeros((0,), dtype=np.int32))

    fused_boxes, fused_scores, fused_cls = weighted_boxes_fusion_single_image(
        boxes_list=boxes_list,
        scores_list=scores_list,
        labels_list=labels_list,
        weights=model_weights,
        iou_thr=args.iou_thr,
        skip_box_thr=0.001,
    )

    detections: list[dict] = []
    for box, score, cid in zip(fused_boxes, fused_scores, fused_cls):
        cid_i = int(cid)
        cname = CLASS_NAMES.get(cid_i, str(cid_i))
        thr = class_confs.get(cname, args.conf)
        if float(score) < thr:
            continue
        detections.append(
            {
                "class_id": cid_i,
                "class_name": cname,
                "confidence": round(float(score), 4),
                "bbox_xyxy": [round(float(v), 2) for v in box],
            }
        )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    counts_counter = Counter(d["class_name"] for d in detections)
    counts = {cls: counts_counter.get(cls, 0) for cls in CLASS_ORDER}
    mean_confs = {
        cls: round(float(np.mean([d["confidence"] for d in detections if d["class_name"] == cls])), 4)
        if counts[cls] > 0
        else 0.0
        for cls in CLASS_ORDER
    }

    pred_bgr = draw_detections(orig_bgr, detections)
    save_image_unicode(args.out_pred, pred_bgr)
    build_comparison_figure(
        orig_bgr=orig_bgr,
        pred_bgr=pred_bgr,
        counts=counts,
        mean_confs=mean_confs,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        out_path=args.out_comparison,
        model_label=args.model_label,
        augment=args.augment,
    )

    report = {
        "image": str(args.image).replace("\\", "/"),
        "image_size_hw": [int(orig_bgr.shape[0]), int(orig_bgr.shape[1])],
        "weights": [str(w).replace("\\", "/") for w in args.weights],
        "model_weights": model_weights,
        "inference_params": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "class_conf": class_confs,
            "iou_thr": args.iou_thr,
            "augment": args.augment,
        },
        "total_detections": len(detections),
        "counts_by_class": counts,
        "mean_confidence_by_class": mean_confs,
        "detections": detections,
    }
    args.out_json_dets.parent.mkdir(parents=True, exist_ok=True)
    args.out_json_dets.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"WBF total detections: {len(detections)}")
    for cls in CLASS_ORDER:
        print(f"  - {cls:<10}: {counts[cls]:>3} (mean conf: {mean_confs[cls]:.3f})")
    print(f"Saved prediction:  {args.out_pred}")
    print(f"Saved comparison:  {args.out_comparison}")
    print(f"Saved JSON report: {args.out_json_dets}")


def run_self_test() -> None:
    """Unit-test WBF weighted averaging, class isolation, and empty inputs."""
    # 1. Empty inputs
    eb, es, el = weighted_boxes_fusion_single_image([], [], [])
    assert len(eb) == 0 and len(es) == 0 and len(el) == 0

    # 2. Overlapping boxes from 2 weighted models (weights 2.0 and 1.0)
    # Model 0: car box [10, 10, 50, 50], score 0.90 -> ws = 1.80
    # Model 1: car box [13, 13, 53, 53], score 0.60 -> ws = 0.60
    # Same location, different class (truck) from Model 1 -> must NOT merge!
    b0 = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    s0 = np.array([0.90], dtype=np.float32)
    l0 = np.array([0], dtype=np.int32)

    b1 = np.array([[13.0, 13.0, 53.0, 53.0], [10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    s1 = np.array([0.60, 0.75], dtype=np.float32)
    l1 = np.array([0, 3], dtype=np.int32)

    fb, fs, fl = weighted_boxes_fusion_single_image(
        [b0, b1], [s0, s1], [l0, l1], weights=[2.0, 1.0], iou_thr=0.55, skip_box_thr=0.001
    )
    assert len(fb) == 2, f"Expected 2 fused boxes (car merged, truck separate), got {len(fb)}"
    assert fl.tolist() == [0, 3], f"Expected sorted labels [0, 3], got {fl.tolist()}"

    # Exact weighted average check for car: (1.80*[10,10,50,50] + 0.60*[13,13,53,53]) / 2.40 = [10.75, 10.75, 50.75, 50.75]
    expected_car_box = np.array([10.75, 10.75, 50.75, 50.75], dtype=np.float32)
    assert np.allclose(fb[0], expected_car_box, atol=1e-4), f"Unexpected fused box: {fb[0]}"
    # Score check: (1.80 + 0.60) / (2.0 + 1.0) = 0.80; truck: (0.75 * 1.0) / 3.0 = 0.25
    assert np.isclose(fs[0], 0.80, atol=1e-5), f"Expected 0.80, got {fs[0]}"
    assert np.isclose(fs[1], 0.25, atol=1e-5), f"Expected 0.25, got {fs[1]}"

    # 3. Invalid --class-conf / weights check
    parsed = parse_class_conf_arg("car=0.44,motorcycle=0.36,bus=0.52,truck=0.42", 0.30)
    assert parsed["bus"] == 0.52 and parsed["motorcycle"] == 0.36

    print("PASS: evaluate_wbf_ensemble.py self-test succeeded.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-model Weighted Boxes Fusion (WBF) ensemble evaluator.")
    p.add_argument("--weights", nargs="+", type=Path, default=[], help="Paths to 2+ YOLO .pt weights.")
    p.add_argument("--model-weights", nargs="+", type=float, default=None, help="Optional relative WBF weights per model.")
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--iou-thr", type=float, default=0.55, help="WBF cluster IoU threshold (default: 0.55).")
    p.add_argument("--augment", action="store_true", help="Enable Ultralytics Test-Time Augmentation (TTA).")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", type=str, default="")
    p.add_argument(
        "--fusion",
        choices=["zfturbo", "custom", "none"],
        default="zfturbo",
        help="zfturbo = standard WBF (ensemble-boxes package); custom = old in-file WBF; "
        "none = no fusion (use with one model to check this metric against Ultralytics val).",
    )
    p.add_argument("--skip-box-thr", type=float, default=0.001, help="Drop raw boxes below this score before fusion.")
    p.add_argument("--conf-type", type=str, default="avg", help="ensemble-boxes conf_type (avg, max, box_and_model_avg, absent_model_aware_avg).")
    p.add_argument("--pre-nms-iou", type=float, default=0.0, help="If > 0, class-wise NMS on each model's boxes before fusion (cleans RT-DETR duplicates).")
    p.add_argument("--max-det", type=int, default=300, help="Keep at most this many fused boxes per image (matches Ultralytics val).")
    p.add_argument("--sahi", action="store_true", help="Sliced inference (SAHI) for YOLO weights: full image + tiles.")
    p.add_argument("--sahi-slice", type=int, default=512, help="SAHI tile size in pixels.")
    p.add_argument("--sahi-overlap", type=float, default=0.2, help="SAHI tile overlap ratio.")
    p.add_argument("--sahi-conf", type=float, default=0.01, help="SAHI per-tile confidence threshold.")
    p.add_argument("--sahi-postprocess", default="GREEDYNMM", choices=["GREEDYNMM", "NMM", "NMS", "LSNMS"])
    p.add_argument("--cache-dir", type=Path, default=None, help="Save/load per-model predictions here so fusion settings can be swept without new GPU inference.")

    # Benchmark mode
    p.add_argument("--dataset-dir", type=Path, default=None, help="Dataset directory for validation benchmark mode.")
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON path for benchmark metrics.")

    # Visual inference mode
    p.add_argument("--image", type=Path, default=None, help="Single image path for visual inference mode.")
    p.add_argument("--out-pred", type=Path, default=Path("docs/wbf_prediction.jpg"))
    p.add_argument("--out-comparison", type=Path, default=Path("docs/wbf_comparison.jpg"))
    p.add_argument("--out-json-dets", type=Path, default=Path("docs/wbf_detections.json"))
    p.add_argument("--conf", type=float, default=0.30, help="Default fused confidence threshold for visual inference.")
    p.add_argument("--class-conf", type=str, default=None, help="Optional per-class conf, e.g. car=0.44,motorcycle=0.36,bus=0.52,truck=0.42")
    p.add_argument("--model-label", type=str, default="WBF Ensemble")

    p.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return

    if not args.weights:
        raise ValueError("--weights is required unless --self-test is passed.")
    if args.dataset_dir is None and args.image is None:
        raise ValueError("Provide either --dataset-dir (benchmark mode) or --image (visual inference mode).")

    if args.dataset_dir is not None:
        run_benchmark(args)
    if args.image is not None:
        run_visual_inference(args)


if __name__ == "__main__":
    main()
