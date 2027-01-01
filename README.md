# 🚦 Fed-Traffic-Vision: Multi-Source Traffic Vehicle Detection & Cross-Domain Federated Learning
## 🎓 Undergraduate Graduation Thesis Project

**Fed-Traffic-Vision** is a modular deep learning framework that unifies **four complementary public traffic datasets** (`UA-DETRAC`, `MIO-TCD`, `COCO 2017`, `VisDrone2019-DET`) to address class imbalance and domain shift in real-world traffic surveillance cameras, establishing the centralized baseline for **Flower (`flwr`)**–based **Cross-Domain Federated Learning**.

[![Open In Colab (Latest: YOLO11l v6 @ 800px — 92.59% mAP@50 | 73.24% mAP@50-95)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hazalinen/fed-traffic-vision/blob/experiments/notebooks/06_yolo11l_v6_moredata.ipynb)
[![Open In Colab (RT-DETR-l v6 + YOLO11l WBF — 93.27% mAP@50)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hazalinen/fed-traffic-vision/blob/experiments/notebooks/08_rtdetr_l_v6_wbf.ipynb)
[![Open In Colab (Previous: Scaled YOLO11l @ 800px — 70.02% mAP@50-95 | 90.63% mAP@50)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/05_yolo11l_scaled_4source.ipynb)
[![Open In Colab (Phase 1.5: 4-Source YOLO11m @ 800px — 90.65% mAP@50)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/02_centralized_4source_yolo11m_960.ipynb)
[![Open In Colab (YOLO11m-P2 Stride-4 Small-Object)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/04_yolo11m_p2_small_object.ipynb)
[![Open In Colab (Phase 1 Baseline: 3-Source YOLO11s)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/01_centralized_3source_yolo11s.ipynb)
[![Open In Colab (Stage-2 Ablation: 960px 15-Epoch Fine-Tune)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/03_stage2_finetune_yolo11m_960.ipynb)
[![YOLO11](https://img.shields.io/badge/Model-YOLO11l%20%7C%20RT--DETR--l%20%7C%20YOLO11m-orange.svg)](https://docs.ultralytics.com/)
[![Flower FL](https://img.shields.io/badge/Federated-Flower-blueviolet.svg)](https://flower.ai/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

---

## 🏆 Latest Results: `YOLO11l` on v6 Data (**92.59% mAP@50** | **73.24% mAP@50-95**) + `YOLO11l` × `RT-DETR-l` WBF (**93.27% mAP@50**)

The v6 dataset grows the training set from `13,810` to **`20,696` frames** (COCO 2017 minority target `8,000`, VisDrone2019-DET up to `6,000`, plus the unchanged UA-DETRAC and MIO-TCD pool) while the **`1,535`-image (`8,917` boxes) validation benchmark stays untouched**, so every number below is directly comparable with earlier rows.

* **Best single model — `YOLO11l` v6** ([`notebooks/06_yolo11l_v6_moredata.ipynb`](notebooks/06_yolo11l_v6_moredata.ipynb)): from `yolo11l.pt` (COCO), `imgsz=800`, `60 epochs`, batch 16, L4 GPU, 11.1 h. **92.59% mAP@50 / 73.24% mAP@50-95** (TTA: **92.85% / 73.46%**), i.e. **+2.27 / +3.91 points** over the previous Scaled `YOLO11l` (05).
* **Fine-tune ablation** ([`notebooks/07_yolo11l_v6_finetune.ipynb`](notebooks/07_yolo11l_v6_finetune.ipynb)): continuing the old 05 checkpoint on v6 data (SGD `lr0=0.001`, 15 epochs) plateaued at epoch 7 with 91.1% / 70.7%. Training from COCO weights on the larger set is clearly better.
* **Transformer comparison — `RT-DETR-l` v6** ([`notebooks/08_rtdetr_l_v6_wbf.ipynb`](notebooks/08_rtdetr_l_v6_wbf.ipynb)): NMS-free, `imgsz=800`, 25 epochs, AdamW `lr0=1e-4`, FP32, 12.4 h. **92.22% mAP@50 / 70.26% mAP@50-95**; best of all models on `motorcycle` recall (81.1%) and `truck` recall (84.1%).
* **Cross-architecture WBF (`YOLO11l` 06 + `RT-DETR-l` 08)**: standard Weighted Boxes Fusion ([`ensemble-boxes`](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)), YOLO with TTA, class-wise NMS (`0.6`) on each model before fusion, `iou_thr=0.55`, `conf_type=max`, weights `1.2 : 1.0`. **93.27% mAP@50 / 72.95% mAP@50-95**, the highest mAP@50 of the project, with the largest gains on `truck` (91.44%) and `motorcycle` (89.48%). Cost: two models per image (~2× inference time).

### Overall Progression & Ablation Comparison (Same 1,535-Image Validation Split)

| Stage / Model | Training Data | Overall **mAP@50** | **mAP@50-95** | `car` | `motorcycle` | `bus` | `truck` | `test_photo.jpg` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 Baseline** (`YOLO11n`, 640px) | UA-DETRAC only | 68.40% | 49.10% | 86.30% | 0.00% | 81.50% | 37.40% | 31 vehicles (`0 bus`) |
| **Phase 1** (`YOLO11s`, 800px) | 3-Source (DETRAC + MIO-TCD + COCO) | 87.79% | 67.36% | 93.97% | 83.96% | 93.40% | 79.83% | 32 vehicles (`3 bus`) |
| **Phase 1.5 Std** (`YOLO11m`, 800px) | 4-Source (`11,010` train) | 89.96% | 68.74% | 94.97% | 83.97% | 94.55% | 86.35% | 56 vehicles (`4 bus`, `13 truck`) |
| **Phase 1.5 TTA** (`YOLO11m`, 800px) | 4-Source (`11,010` train) | **90.65%** | 69.69% | 94.99% | **84.48%** | 95.54% | 87.58% | 60 vehicles (`41 car, 15 truck, 4 bus`) |
| *Stage-2 Ablation* (`YOLO11m`, 960px `AdamW`, 15 ep) | *4-Source (+ moto/bus aug)* | *88.62% / 89.50%* | *67.66% / 69.12%* | *94.62%* | *84.39%* | *94.31%* | *84.69%* | *50 vehicles TTA (`4 bus`)* |
| `YOLO11m-P2` (Stride-4 `P2`, 800px Std / TTA) | 4-Source (COCO cleaned + 12px VisDrone) | 88.31% / 88.54% | 67.56% / 68.11% | 94.51% / 94.13% | 81.23% / 81.58% | 94.49% / 94.65% | 82.99% / 83.81% | 47 vehicles TTA (`6 bus, 16 truck`) |
| **Scaled `YOLO11l` Std** (`800px`, 40 ep) | **Scaled 4-Source (`13,810` train)** | **90.32%** *(P: 91.76%)* | **69.33%** | **95.01%** | 82.92% | **96.15%** | **87.20%** | — |
| **Scaled `YOLO11l` TTA** (`800px`, 40 ep) | **Scaled 4-Source (`13,810` train)** | **90.63%** *(P: 90.55%)* | **70.02%** | **95.13%** | 83.69% | **95.87%** | **87.81%** | **61 vehicles (`44 car, 12 truck, 5 bus`)** |
| *Old WBF 3-Model Ensemble* (`11l + 11m + 11m-P2`, TTA)\* | Unified 4-Source (`iou_thr=0.55`) | *89.09%\** *(vs 87.60%)* | *66.12%\** | *94.33%\** | *81.08%\** | *94.54%\** | *86.41%\** | 63 vehicles (`42 car, 16 truck, 5 bus`) |
| **★ `YOLO11l` v6 Std** (`800px`, 60 ep) | **v6 4-Source (`20,696` train)** | **92.59%** | **73.24%** | 95.49% | 87.64% | **🏆 97.12%** | 90.11% | — |
| **★ `YOLO11l` v6 TTA** (`800px`, 60 ep) | **v6 4-Source (`20,696` train)** | **92.85%** | **🏆 73.46%** | **🏆 95.63%** | 88.58% | 96.89% | 90.28% | — |
| *`YOLO11l` v6 fine-tune of 05* (SGD, 15 ep) | *v6 4-Source (`20,696` train)* | *91.10%* | *70.70%* | *95.30%* | *84.80%* | *96.10%* | *88.20%* | — |
| **★ `RT-DETR-l` v6** (`800px`, 25 ep, FP32) | **v6 4-Source (`20,696` train)** | **92.22%** | 70.26% | 94.29% | **88.69%** | 95.60% | 90.30% | — |
| **★ WBF `YOLO11l` v6 + `RT-DETR-l` v6**\*\* | v6 4-Source | **🏆 93.27%** | 72.95% | 95.18% | **🏆 89.48%** | 96.99% | **🏆 91.44%** | — |

> **Current choice:** `YOLO11l` v6 is the best single model (highest mAP@50-95, one network, fastest). The `YOLO11l` + `RT-DETR-l` WBF ensemble gives the best mAP@50 (**93.27%**) where accuracy matters more than speed.
> \* *Old WBF row:* measured with the earlier version of `evaluate_wbf_ensemble.py`, whose IoU-sorted matching under-scored models (single-model Phase 1.5 read `87.60%` there). Kept for history only.
> \*\* *New WBF row:* measured after the evaluator was fixed to use confidence-ranked greedy matching identical to Ultralytics 8.4 (`ultralytics.utils.metrics._match_iou`). Check: `RT-DETR-l` alone scores **92.22%** in the script and in Ultralytics `val`. Under the same script `YOLO11l` v6 + TTA scores 91.89%, so the ensemble adds **+1.38 mAP@50** over it. Fusion settings were chosen on this validation split (7 settings tried), so the gain is slightly optimistic.

### Other Experiments on v6 (Same Evaluator, Same 1,535-Image Split)

| Experiment | mAP@50 | mAP@50-95 | Result |
|---|---:|---:|---|
| 3-model WBF (`YOLO11l` 06 + fine-tune 07 + `RT-DETR-l` 08) | 93.38% | 72.93% | +0.11 over 2-model WBF, within noise; not worth a third model |
| SAHI sliced inference, `YOLO11l` 06, 640px tiles (no TTA) | 89.74% | 68.81% | **−1.66** vs. 91.40% without SAHI |
| SAHI sliced inference, `YOLO11l` 06, 512px tiles (no TTA) | 88.36% | 66.58% | **−3.04**; val images are only 640–960px, so tiles cut vehicles and precision drops (91.3% → 84.5%) |
| Class-specific confidence thresholds | — | — | Not a mAP change: mAP already integrates over all thresholds; only useful for deployment |

**Label audit ([`notebooks/09_label_audit_motorcycle.ipynb`](notebooks/09_label_audit_motorcycle.ipynb), [`src/audit_labels.py`](src/audit_labels.py)):** `YOLO11l` 06 was run on 500 random motorcycle training images and compared with the labels (report only, nothing changed, val untouched). Manual review of the flagged images showed that **motorcycle labels are largely correct**, so relabeling would not help this class. The audit did find a data-pipeline issue: VisDrone boxes filtered out as too small (`<14px`) or heavily occluded are dropped from the labels but left visible in the image (164 of 229 flagged images were VisDrone), so the model is penalized for detecting real cars. The planned fix is to gray them out like UA-DETRAC ignored regions in the next dataset build. Motorcycle data is close to exhausted in the four sources (train set: 3,096 of ~3,500 COCO 2017 motorcycle images, 1,426 MIO-TCD, 3,260 VisDrone).

### Per-Class Validation Performance (Latest `YOLO11l` v6 @ 800px, Std / TTA)

| Class | Precision (Std / TTA) | Recall (Std / TTA) | **mAP@50 (Std / TTA)** | **mAP@50-95 (Std / TTA)** |
|---|---:|---:|---:|---:|
| **`car`** | 92.82% / **94.11%** | **93.07%** / 91.65% | 95.49% / **95.63%** | **73.42%** / 73.28% |
| **`motorcycle`** | 91.07% / **91.71%** | **79.86%** / 76.33% | 87.64% / **88.58%** | 60.05% / **60.44%** |
| **`bus`** | **91.86%** / 90.92% | 94.30% / **94.64%** | **97.12%** / 96.89% | 86.47% / **86.72%** |
| **`truck`** | **86.86%** / 86.59% | **82.26%** / 80.30% | 90.11% / **90.28%** | 73.01% / **73.39%** |
| **ALL (Mean)** | 90.65% / **90.84%** | **87.37%** / 85.73% | 92.59% / **92.85%** | 73.24% / **73.46%** |

Compared with the previous Scaled `YOLO11l` (05, `13,810` frames), the extra data helps most where data was scarce: `motorcycle` mAP@50-95 **52.4% → 60.1%** and recall **70.2% → 79.9%**, `truck` recall **74.3% → 82.3%**.

### Cross-Domain & Weather Gains via Old WBF 3-Model Ensemble (old evaluator, see note above)

* **Validation Domain Jumps (vs Phase 1.5 under identical `predict` 10-IoU eval):** `ua_detrac` **`96.42%`** (`95.49%` → `+0.93`), `mio_tcd` **`93.48%`** (`92.83%` → `+0.65`), `coco2017` **`66.29%`** (`59.14%` → **`+7.15` pts**!), `night` **`94.22%`** (`90.50%` → **`+3.72` pts**!), overall Recall **`84.41%`**.

### Latest Real-World Unseen Traffic Inference (`test_photo.jpg` & `image.png`)

Evaluated on two independent, high-density real-world traffic scenes at `imgsz=800`, `conf=0.30`, `+ TTA`:

1. **Multi-Lane Highway ([`test_photo.jpg`](test_photo.jpg)):** **`YOLO11l`** detects **61 vehicles** (`44` `car`, `5` `bus`, `12` `truck`); **WBF 3-Model Ensemble** reaches **63 vehicles** (`42` `car` avg `0.614`, `5` `bus` avg `0.750`, `16` `truck` avg `0.582`).
2. **Dense Urban Intersection ([`image.png`](image.png)):** **`YOLO11l`** detects **70 vehicles** (`58` `car`, `9` `motorcycle`, `1` `bus`, `2` `truck`); **WBF 3-Model Ensemble** reaches **86 vehicles** (`65` `car` avg `0.618`, `18` `motorcycle` avg `0.464`, `1` `bus` `0.790`, `2` `truck` avg `0.451`).

| Scaled `YOLO11l` — Highway (`test_photo.jpg`) | Scaled `YOLO11l` — Intersection (`image.png`) |
|---|---|
| ![YOLO11l Highway Comparison](docs/yolo11l_scaled_results/highway_yolo11l_comparison.jpg) | ![YOLO11l Intersection Comparison](docs/yolo11l_scaled_results/intersection_yolo11l_comparison.jpg) |

| WBF 3-Model Ensemble — Highway (`test_photo.jpg`) | WBF 3-Model Ensemble — Intersection (`image.png`) |
|---|---|
| ![WBF Highway Comparison](docs/yolo11l_scaled_results/highway_wbf_comparison.jpg) | ![WBF Intersection Comparison](docs/yolo11l_scaled_results/intersection_wbf_comparison.jpg) |

### Training Curves, Normalized Confusion Matrix (`YOLO11l @ 800px`) & 1-Week Model Evolution

| `YOLO11l` Scaled Training Curves (Epoch 30–40 Resume) | `YOLO11l` Normalized Confusion Matrix |
|---|---|
| ![YOLO11l Training Curves](docs/yolo11l_scaled_results/results.png) | ![YOLO11l Confusion Matrix](docs/yolo11l_scaled_results/confusion_matrix_normalized.png) |

![Weekly Model Evolution — v1 UA-DETRAC vs Phase 1 3-Source vs Phase 1.5 YOLO11m](docs/phase1_5_results/weekly_evolution_comparison.jpg)

---

## 🔍 Cross-Domain, Weather & Error Analysis (1,535 Validation Images)

*(Numbers in this section come from the Phase 1.5 model and the older IoU-sorted matching, so they read slightly low; the conclusions still hold.)*

Running [`src/analyze_errors_and_domains.py`](src/analyze_errors_and_domains.py) across all 1,535 validation images (`predict(conf=0.001, iou=0.60)`) revealed **exact bottlenecks** driving our next architectural upgrade ([`notebooks/04_yolo11m_p2_small_object.ipynb`](notebooks/04_yolo11m_p2_small_object.ipynb)):

* **Traffic Surveillance Domains Are Already 92.8%–95.5%:** `ua_detrac` achieves **`95.49%` mAP@50** (`sunny: 99.26%`, `rainy: 98.44%`, `cloudy: 92.05%`, **`night: 90.50%`**) and `mio_tcd` achieves **`92.83%` mAP@50** (`motorcycle: 95.21%`, `truck: 92.88%`).
* **Main Bottleneck — Non-Traffic `coco2017` Outliers (`59.14%`):** All 6 highest-error frames are `coco2017` non-traffic close-ups (museum exhibits, sidewalk parked motorcycle piles) and `minivan ↔ truck` label conflicts (`27 truck→car`, `40 car→truck`).
* **Small-Object & Night Gaps:** Small (`<32² px`) `truck` recall is **`43.9%`** and `motorcycle` is **`73.6%`**; `night` `truck` recall is **`72.7%`**.
* **Data-Driven Upgrade (`YOLO11m-P2` + COCO Cleaner):** [`configs/yolo11m-p2.yaml`](configs/yolo11m-p2.yaml) adds a `stride=4` `P2` detection head (`200×200` map), while [`src/data/clean_coco_traffic.py`](src/data/clean_coco_traffic.py) removes 341 non-traffic COCO close-ups/piles from `train` while keeping the `1,535`-image `val` split untouched.

![Cross-Domain, Weather & Object-Size Diagnostic Chart](docs/error_analysis/domain_weather_chart.jpg)

---

## 🧩 4-Source Data Architecture & Unified 4-Class Schema

All four sources are harmonized into a canonical 4-class YOLO schema (`car`, `motorcycle`, `bus`, `truck`), while preserving source, camera sequence, and weather metadata for every frame in `dataset_metadata.csv`:

| Class ID | Class | UA-DETRAC | MIO-TCD Localization | COCO 2017 | VisDrone2019-DET (`≥14px`, `occ≤1`) |
|---:|---|---|---|---|---|
| **0** | `car` | `car`, `van` | `car`, `work_van`, `pickup_truck` | `car` | `car`, `van` |
| **1** | `motorcycle` | *(none)* | **`motorcycle`** | **`motorcycle`** | **`motor`** |
| **2** | `bus` | `bus` | **`bus`** | **`bus`** | **`bus`** |
| **3** | `truck` | `others` | **`single_unit_truck`, `articulated_truck`** | **`truck`** | **`truck`** |

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run inference with the Latest Scaled YOLO11l model (+ TTA)
python src/infer_test_photo.py --weights runs/yolo11l_4source_scaled_800/weights/best.pt --image test_photo.jpg --augment --model-label "YOLO11l Scaled 4-Source"

# 3a. Benchmark the YOLO11l v6 + RT-DETR-l v6 WBF ensemble on the validation split
python src/evaluate_wbf_ensemble.py --weights yolo11l_v6/best.pt rtdetr_l_v6/best.pt --model-weights 1.2 1.0 --dataset-dir unified_traffic_dataset_v6 --augment --pre-nms-iou 0.6 --conf-type max --iou-thr 0.55 --cache-dir wbf_cache --out-json wbf_metrics.json

# 3b. Run 3-Model WBF Ensemble inference (+ TTA)
python src/evaluate_wbf_ensemble.py --weights runs/yolo11l_4source_scaled_800/weights/best.pt runs/yolo11m_4source_800/weights/best.pt runs/yolo11m_p2_4source_800/weights/best.pt --model-weights 1.3 1.0 0.9 --image test_photo.jpg --augment

# 4. Build the scaled 4-source dataset (UA-DETRAC + MIO-TCD + COCO 2017 + VisDrone2019)
python src/data/build_unified_dataset.py --detrac-images-zip DETRAC-Images.zip --miotcd-tar MIO-TCD-Localization.tar --coco-max-train 4000 --visdrone-max-train 3000
```

### Docker / WSL2 bellek ayarı

WSL2 için Windows kullanıcı profilinizdeki `%UserProfile%\.wslconfig` dosyasına aşağıdaki ayarı ekleyerek WSL belleğini 12 GB ile sınırlayın. Değişiklikten sonra PowerShell'de `wsl --shutdown` çalıştırıp WSL2'yi yeniden başlatın:

```ini
[wsl2]
memory=12GB
```

---

## 🌐 Two-Semester Project Roadmap

### Semester 1: Multi-Source Centralized Detector Optimization (**73.46% mAP@50-95 | 93.27% mAP@50 Achieved**)
* **UA-DETRAC (`src/data/prepare_detrac.py`):** Video-level zero-leakage stratified splitting, class-aware adaptive frame sampling (dense on `truck` & `bus`), and `<ignored_region>` masking.
* **MIO-TCD Localization (`src/data/prepare_miotcd.py`):** Minority-prioritized extraction (`motorcycle`, `single_unit_truck`, `articulated_truck`) from 137,743 North American fixed highway/intersection CCTV frames.
* **COCO 2017 Targeted Subset (`src/data/prepare_coco_subset.py`):** Downloads only the 241 MB annotation bundle and fetches selected minority-vehicle street images in parallel (scaled to `4,000` train frames via `--skip-existing`) without downloading the full 18 GB archive.
* **VisDrone2019-DET Quality-Filtered (`src/data/prepare_visdrone.py`):** Adds `3,000` elevated/overpass high-density highway scenes while filtering sub-14px noisy specks and heavily occluded (`occlusion == 2`) boxes.
* **Phase 1.5 Baseline (`notebooks/02_centralized_4source_yolo11m_960.ipynb`):** `YOLO11m @ 800px` achieving **90.65% mAP@50 (TTA)** / **89.96% (Standard)** on the 1,535-image benchmark.
* **Latest Final Model & WBF Ensemble (`notebooks/05_yolo11l_scaled_4source.ipynb` & `src/evaluate_wbf_ensemble.py`):** Scaled `YOLO11l @ 800px` (`13,810` train frames) achieving **70.02% mAP@50-95**, **91.76% Precision**, and **90.63% mAP@50 (TTA)**, plus 3-model WBF Ensemble (`11l + 11m + 11m-P2`) boosting cross-domain CCTV (`96.42%` / `93.48%`) and `night` (`94.22%`) robustness.
* **v6 Data + Best Models (`notebooks/06_…`, `07_…`, `08_…`):** `20,696` train frames; `YOLO11l` v6 **92.59% / 73.24%** (TTA 92.85% / 73.46%), `RT-DETR-l` v6 **92.22% / 70.26%**, and the cross-architecture **CNN + Transformer WBF ensemble at 93.27% mAP@50**.

### Semester 2: Cross-Domain Federated Learning with Flower (`flwr`)
Each dataset domain naturally models a realistic **Non-IID Federated Learning Client**:
* **Client 1 (`ua_detrac`):** East Asian highway CCTV cameras (4 weather domains: `sunny`, `cloudy`, `night`, `rainy`)
* **Client 2 (`mio_tcd`):** North American highway/intersection CCTV cameras (heavy commercial trucks & motorcycles)
* **Client 3 (`coco2017`):** General street-level / multi-angle traffic cameras
* **Client 4 (`visdrone2019`):** Elevated overpass / aerial high-density highway cameras

Raw camera images remain local on each client; only model parameter updates are aggregated on the central server via **FedAvg** (or a robust aggregator in the security study).

**Implementation ([`src/federated/`](src/federated/), [`docker/`](docker/README.md)):** a Flower 1.46 app (`fedtraffic`) with one SuperLink server and one SuperNode per client. Aggregation strategies: `fedavg`, `fedavg-unweighted`, `krum`, `multikrum`, `median`, `trimmed-mean`. Client attack / fault modes for the robustness study: `sign-flip`, `noise`, `label-flip`, `label-noise`. `prepare_clients.py --mix 0..1` moves the split from one-client-per-source (Non-IID) to IID. The same app runs in Colab (simulation) and in Docker on WSL2, where each client is a separate container so network conditions (delay, bandwidth, loss, stragglers) can be shaped with `tc netem`.

**Final results (`YOLO11l @ 800px`, 60 rounds × 1 local epoch, batch 16; full tables in [`results/yolo11l/README.md`](results/yolo11l/README.md)):**

| Run | Validation mAP@50 (1,535 img: UA-DETRAC, MIO-TCD, COCO; no VisDrone) | Test mAP@50 (UA-DETRAC test, 2,397 img) |
|---|---|---|
| Local-only, mean of 4 clients (each trains alone) | 59.50% | – |
| **FedAvg, 4 clients, Non-IID, seeds 43-45** | **89.31% ± 0.46** | **94.81% ± 2.25** |
| FedAvg, half IID (`--mix 0.5`) | 93.47% | 95.99% |
| FedAvg, IID (`--mix 1`) | 93.05% | – |
| Centralized (notebook 06) | 92.59% | 96.14% |

* **Federated vs. centralized:** without sharing a single image, FedAvg closes about 90% of the gap between local-only and centralized training. The remaining ~3 points come from Non-IID data: with IID or half-IID clients FedAvg matches centralized training.
* **Per source** ([`results/yolo11l/per_source/`](results/yolo11l/per_source/README.md)): each local model is good on its own source but drops to 10-40% on COCO, MIO-TCD and VisDrone when trained elsewhere; the federated model stays at 69-97% on all four (mean 82.7%, centralized 86.1%; this mean includes VisDrone, which the 1,535-image validation set does not).
* **Network (Docker + `tc netem`, 7 scenarios):** delay, bandwidth limits and 2% loss do not change accuracy, only round time (+17-56%); one slow client doubles it (+99%).
* **Communication:** int8 update upload saves 37.5% traffic per round (812 to 507.5 MB) with no loss on validation (89.64%); fp16 and neck + head transfer save about 25%.
* **Client dropout:** with 30% of clients missing each round FedAvg still reaches 89.16% (test 94.92%).
* **Security (5 clients, 500 images each, last-10-round mean):** one sign-flip attacker collapses FedAvg; Multi-Krum removes it in 60/60 rounds (82.86%). Against label-flip and label-noise Multi-Krum keeps the attacker and drops the honest, most different client (COCO) in every round, ending below plain FedAvg (label-flip 74.22% vs 80.29%); trimmed mean (82.67%) and median (81.91%) do best there. Trimmed mean also stops the sign-flip collapse but ends lowest of the three defences (62.10%; median 69.69%). Without an attack median scores 88.65%, above plain FedAvg (85.77%) and Multi-Krum (80.32%), so median has no cost on clean data in this setup (one run; the reason is not tested); trimmed mean without an attack reaches 88.17%, also above FedAvg. With 2 of 5 attackers both Multi-Krum (16.58%) and median (8.82%) collapse. A seed-43 repeat of Multi-Krum vs label-flip gives the same result (74.46%; attacker kept 60/60, coco2017 dropped 59/60). Its score log shows coco2017 is far from the others in the feature layers (largest non-head score in 60/60 rounds), while the attacker's update is more concentrated in the class branch of the head With VisDrone as the label-flip attacker (no twin client) Multi-Krum again keeps the attacker and drops coco2017 in 60/60 rounds (see [results/yolo11l/README.md](results/yolo11l/README.md)).

Earlier pilot with `YOLO11n @ 640px` (pipeline check, [`results/README.md`](results/README.md)): centralized 86.14%, FedAvg 50 rounds 77.33%.

---

## 🧪 Comprehensive Traffic Data Augmentation (12-Recipe Engine)

To support minority-class balancing when needed without touching validation or test ground truth, [src/data/augment_minority.py](src/data/augment_minority.py) implements **12 traffic-camera-specific augmentation recipes** (also used in our Phase 1 baseline and Stage-2 ablation):

* **Geometric & Camera Tilt:** `hflip` (horizontal mirror), `safe_zoom` (`1.12x` center zoom with bounding-box area retention filtering), `mild_rotate_occ` (`±4.5°` camera tilt with exact corner AABB projection + safe roadside occlusion patches never covering >35% of any vehicle box)
* **Weather & Lighting:** `night_lowlight` (gamma darkening + ISO noise), `sun_glare` (daylight highlight glare), `rain_streaks` (angled synthetic rain), `fog_haze` (atmospheric scattering), `overpass_shadow` (roadway bridge shadow band)
* **Sensor & Compound:** `motion_blur`, `cctv_degrade` (sensor Gaussian noise + JPEG Q=45 compression artifacts), `hsv_shift`, `combo_night_flip`

![12-Recipe Traffic Augmentation Preview](docs/augmentation_preview.jpg)

---

## 📁 Directory Structure

```text
fed-traffic-vision/
├── configs/
│   ├── dataset_schema.yaml                      # Canonical 4-class schema & 4-source mappings
│   └── yolo11m-p2.yaml                          # YOLO11m-P2 (stride-4 small-object) architecture
├── src/
│   ├── data/
│   │   ├── common.py                            # Unicode I/O, masking, YOLO & metadata helpers
│   │   ├── prepare_detrac.py                    # UA-DETRAC adaptive & masked extractor
│   │   ├── prepare_miotcd.py                    # MIO-TCD Localization extractor
│   │   ├── prepare_coco_subset.py               # COCO 2017 targeted minority fetcher
│   │   ├── clean_coco_traffic.py                # Non-traffic COCO showroom/pile outlier cleaner
│   │   ├── prepare_visdrone.py                  # Quality-filtered VisDrone2019 4th-source extractor
│   │   ├── augment_minority.py                  # Train-only 12-recipe traffic augmentation engine
│   │   └── build_unified_dataset.py             # 4-source unified dataset orchestrator
│   ├── federated/                               # Semester 2: Flower app `fedtraffic` (see pyproject.toml)
│   │   ├── prepare_clients.py                   # Per-source client split, --mix (IID degree), split/corrupt clients
│   │   ├── local_baseline.py                    # Local-only baselines (each client trains alone, same recipe)
│   │   ├── fedtraffic/server_app.py             # Server: strategies (FedAvg, Krum, Median, ...), per-round eval, resume
│   │   ├── fedtraffic/client_app.py             # Client: local YOLO training, attack/fault modes
│   │   └── fedtraffic/task.py                   # Shared YOLO training/eval helpers, GPU lock
│   ├── infer_test_photo.py                      # Primary YOLO11m 4-source inference & comparison script
│   ├── evaluate_phase1_5.py                     # SAHI & 1-week evolution evaluator
│   ├── evaluate_wbf_ensemble.py                 # Multi-model Weighted Boxes Fusion (WBF) evaluator
│   └── analyze_errors_and_domains.py            # Domain, weather, size & error-case analyzer
├── docs/
│   ├── augmentation_preview.jpg                 # Visual 3x4 grid of traffic augmentation recipes
│   ├── augmentation_report.json                 # Per-class and ratio augmentation report
│   ├── test_photo_prediction.jpg                # Primary YOLO11m + TTA annotated prediction (test_photo.jpg)
│   ├── test_photo_comparison.jpg                # Side-by-side Original vs Primary YOLO11m (test_photo.jpg)
│   ├── test_photo_detections.json               # Structured bounding-box & confidence report (test_photo.jpg)
│   ├── test_photo_2_prediction.jpg              # Primary YOLO11m + TTA annotated prediction (image.png)
│   ├── test_photo_2_comparison.jpg              # Side-by-side Original vs Primary YOLO11m (image.png)
│   ├── test_photo_2_detections.json             # Structured bounding-box & confidence report (image.png)
│   ├── error_analysis/                          # Domain/weather charts, thresholds & top error cases
│   ├── phase1_results/                          # Phase 1 (YOLO11s 3-source) baseline archive
│   ├── phase1_5_results/                        # Primary (YOLO11m 4-source) plots, metrics & visuals
│   └── yolo11l_scaled_results/                  # ★ LATEST: YOLO11l Scaled & WBF 3-Model Ensemble plots & visuals
├── docker/                                      # Docker/WSL2 FL setup, network experiments (README in Turkish)
├── experiments/security/                        # Robustness experiment configs (TOML)
├── results/                                     # FL results; final YOLO11l results in results/yolo11l/
├── notebooks/
│   ├── 16_istemci_bazinda.ipynb                 # Semester 2: per-source evaluation (centralized vs. local vs. federated)
│   ├── 15_test_degerlendirme.ipynb              # Semester 2: one-time evaluation on the held-out UA-DETRAC test split
│   ├── 14_fl_deney.ipynb                        # Semester 2: run any FL experiment config (Colab, L4 GPU)
│   ├── 13_local_baseline_yolo11l.ipynb          # Semester 2: local-only YOLO11l baselines (60 epochs per client)
│   ├── 12_federated_fedavg_yolo11l.ipynb        # Semester 2: FedAvg with the final YOLO11l @ 800px setup (Colab check before the lab runs)
│   ├── 11_local_baseline_yolo11n.ipynb          # Semester 2: local-only baselines (each client trains alone)
│   ├── 10_federated_fedavg_flower_yolo11n.ipynb # Semester 2: FedAvg with Flower, 4 clients, 50 rounds (77.33% mAP@50)
│   ├── 09_label_audit_motorcycle.ipynb          # Label audit: model vs. labels on motorcycle training images (report only)
│   ├── 08_rtdetr_l_v6_wbf.ipynb                 # ★ RT-DETR-l on v6 (92.22% mAP@50) + YOLO11l WBF ensemble (93.27% mAP@50)
│   ├── 07_yolo11l_v6_finetune.ipynb             # Ablation: fine-tune 05 checkpoint on v6 data (91.1% mAP@50)
│   ├── 06_yolo11l_v6_moredata.ipynb             # ★ BEST SINGLE MODEL: YOLO11l on v6 data, 60 ep (92.59% mAP@50, 73.24% mAP@50-95)
│   ├── 05_yolo11l_scaled_4source.ipynb          # Previous: Scaled 4-source YOLO11l @ 800px (70.02% mAP@50-95, 90.63% mAP@50) + WBF Ensemble
│   ├── 02b_centralized_4source_yolo11n_640.ipynb # Centralized YOLO11n reference for FL (86.14% mAP@50)
│   ├── 02_centralized_4source_yolo11m_960.ipynb # Phase 1.5: 4-source YOLO11m @ 800px (90.65% mAP@50)
│   ├── 04_yolo11m_p2_small_object.ipynb         # YOLO11m-P2 (stride-4) + clean 4-source T4 pipeline
│   ├── 01_centralized_3source_yolo11s.ipynb     # Phase 1 Baseline: 3-source YOLO11s (87.79% mAP@50)
│   └── 03_stage2_finetune_yolo11m_960.ipynb     # Stage-2 Ablation: 15-epoch 960px fine-tune (89.50%)
├── test_samples/
│   └── user_test_photo.jpg                      # Independent real-world traffic test image
├── test_photo.jpg                               # User-supplied highway test image
├── image.png                                    # User-supplied dense urban intersection test image
├── detrac_xml_annotations.zip                   # Official UA-DETRAC XML annotation archive
├── requirements.txt
└── README.md
```
