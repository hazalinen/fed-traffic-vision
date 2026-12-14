# 🚦 Fed-Traffic-Vision: Multi-Source Traffic Vehicle Detection & Cross-Domain Federated Learning
## 🎓 Undergraduate Graduation Thesis Project

**Fed-Traffic-Vision** is a modular deep learning framework that unifies **four complementary public traffic datasets** (`UA-DETRAC`, `MIO-TCD`, `COCO 2017`, `VisDrone2019-DET`) to address class imbalance and domain shift in real-world traffic surveillance cameras, establishing the centralized baseline for **Flower (`flwr`)**–based **Cross-Domain Federated Learning**.

[![Open In Colab (Primary: 4-Source YOLO11m @ 800px — 90.65% mAP@50)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/02_centralized_4source_yolo11m_960.ipynb)
[![Open In Colab (Scaled Upgrade: YOLO11l + WBF Ensemble)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/05_yolo11l_scaled_4source.ipynb)
[![Open In Colab (YOLO11m-P2 Stride-4 Small-Object)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/04_yolo11m_p2_small_object.ipynb)
[![Open In Colab (Phase 1 Baseline: 3-Source YOLO11s)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/01_centralized_3source_yolo11s.ipynb)
[![Open In Colab (Stage-2 Ablation: 960px 15-Epoch Fine-Tune)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/03_stage2_finetune_yolo11m_960.ipynb)
[![YOLO11](https://img.shields.io/badge/Model-YOLO11m%20%7C%20YOLO11s-orange.svg)](https://docs.ultralytics.com/)
[![Flower FL](https://img.shields.io/badge/Federated-Flower-blueviolet.svg)](https://flower.ai/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

---

## 🏆 Primary Model Results: 4-Source `YOLO11m @ 800px` (**90.65% mAP@50**)

Our primary production model ([`notebooks/02_centralized_4source_yolo11m_960.ipynb`](notebooks/02_centralized_4source_yolo11m_960.ipynb)) unifies the 3-source pool (`UA-DETRAC + MIO-TCD + COCO 2017`) with **2,200 quality-filtered VisDrone2019-DET** elevated highway frames (`min_side ≥ 14px`, `min_area ≥ 220px²`, `occlusion ≤ 1`) and trains **`YOLO11m`** (`20.1M` params, `imgsz=800`, `batch=12`, `nbs=64`, `35 epochs`). Evaluated on the untouched **1,535-image** multi-source validation benchmark (`8,917` ground-truth boxes), it surpasses **90% mAP@50** while doubling dense real-world highway detections (`29–32 → 60 vehicles`).

### Overall Progression & Ablation Comparison (Same 1,535-Image Validation Split)

| Stage / Model | Training Data | Overall **mAP@50** | **mAP@50-95** | `car` | `motorcycle` | `bus` | `truck` | `test_photo.jpg` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 Baseline** (`YOLO11n`, 640px) | UA-DETRAC only | 68.40% | 49.10% | 86.30% | 0.00% | 81.50% | 37.40% | 31 vehicles (`0 bus`) |
| **Phase 1** (`YOLO11s`, 800px) | 3-Source (DETRAC + MIO-TCD + COCO) | 87.79% | 67.36% | 93.97% | 83.96% | 93.40% | 79.83% | 32 vehicles (`3 bus`) |
| **Primary — Phase 1.5 Std** (`YOLO11m`, 800px) | **4-Source (+ VisDrone filtered)** | **89.96%** | **68.74%** | **94.97%** | 83.97% | **94.55%** | **86.35%** | 56 vehicles (`4 bus`, `13 truck`) |
| **Primary — Phase 1.5 TTA** (`YOLO11m`, 800px) | **4-Source (+ VisDrone filtered)** | **🏆 90.65%** | 69.69% | 94.99% | **🏆 84.48%** | 95.54% | 87.58% | 60 vehicles (`41 car, 15 truck, 4 bus`) |
| *Stage-2 Ablation* (`YOLO11m`, 960px `AdamW`, 15 ep) | *4-Source (+ moto/bus aug)* | *88.62% / 89.50%* | *67.66% / 69.12%* | *94.62%* | *84.39%* | *94.31%* | *84.69%* | *50 vehicles TTA (`4 bus`)* |
| `YOLO11m-P2` (Stride-4 `P2`, 800px Std / TTA) | 4-Source (COCO cleaned + 12px VisDrone) | 88.31% / 88.54% | 67.56% / 68.11% | 94.51% / 94.13% | 81.23% / 81.58% | 94.49% / 94.65% | 82.99% / 83.81% | 47 vehicles TTA (`6 bus, 16 truck`) |
| **Scaled `YOLO11l` Std** (`800px`, 40 ep) | **Scaled 4-Source (`13,810` train)** | **90.32%** *(P: 🏆 91.76%)* | **69.33%** | **95.01%** | 82.92% | **🏆 96.15%** | **87.20%** | — |
| **Scaled `YOLO11l` TTA** (`800px`, 40 ep) | **Scaled 4-Source (`13,810` train)** | **90.63%** *(P: 90.55%)* | **🏆 70.02%** | **🏆 95.13%** | 83.69% | **95.87%** | **🏆 87.81%** | **61 vehicles (`44 car, 12 truck, 5 bus`)** |
| **WBF 3-Model Ensemble** (`11l + 11m + 11m-P2`, TTA)\* | Unified 4-Source (`iou_thr=0.55`) | *89.09%\** *(vs 87.60%)* | *66.12%\** | *94.33%\** | *81.08%\** | *94.54%\** | *86.41%\** | **🏆 63 vehicles (`42 car, 16 truck, 5 bus`)** |

> **Why Phase 1.5 (`YOLO11m`) & Scaled `YOLO11l` Share Top Honors:** Phase 1.5 (`800px`, `MuSGD`) edges ahead on overall `mAP@50` TTA (**90.65%** vs **90.63%**) thanks to stronger `motorcycle` recall, while **Scaled `YOLO11l @ 800px`** sets all-time records in **`mAP@50-95` (`70.02%`)**, **Standard `mAP@50` (`90.32%`)**, **Precision (`91.76%` Std / `90.55%` TTA)**, and **`car` (`95.13%`), `bus` (`96.15%` Std / `95.87%` TTA), `truck` (`87.81%`)** accuracy.  
> \* *Note on WBF row:* `evaluate_wbf_ensemble.py` uses standalone 10-IoU matching where single-model Phase 1.5 scores `87.60%` `mAP@50`; under the exact same evaluator, 3-model WBF gains **`+1.49` mAP@50 points** (`89.09%`) and highest real-world recall (`63` highway / `86` intersection vehicles).

### Per-Class Validation Performance (Primary `YOLO11m @ 800px`, TTA)

| Class | Val Images | Val Boxes | Precision | Recall | **mAP@50** | **mAP@50-95** |
|---|---:|---:|---:|---:|---:|---:|
| **`car`** | 1,248 | 6,670 | 0.9378 | 0.9059 | **0.9499** | **0.7224** |
| **`motorcycle`** | 377 | 562 | 0.8990 | 0.7127 | **0.8448** | **0.5462** |
| **`bus`** | 429 | 614 | 0.8759 | 0.9267 | **0.9554** | **0.8227** |
| **`truck`** | 903 | 1,071 | 0.8490 | 0.7823 | **0.8758** | **0.6962** |
| **ALL (Mean)** | **1,535** | **8,917** | **0.8904** | **0.8319** | **0.9065** | **0.6969** |

### Real-World Unseen Traffic Inference (`test_photo.jpg` & `image.png`)

Evaluated directly on two independent, high-density real-world traffic scenes using [`src/infer_test_photo.py`](src/infer_test_photo.py) (`--augment`, `imgsz=800`, `conf=0.30`, `iou=0.45`):

1. **Multi-Lane Highway ([`test_photo.jpg`](test_photo.jpg)):** **60 vehicles detected** (`41` `car` avg `0.667`, `15` `truck` avg `0.602`, `4` `bus` avg `0.707`)

![Primary YOLO11m 4-Source + TTA — Highway Test Comparison](docs/test_photo_comparison.jpg)

2. **Dense Urban Intersection ([`image.png`](image.png)):** **81 vehicles detected** (`64` `car` avg `0.632`, `14` `motorcycle` avg `0.445`, `1` `bus` avg `0.751`, `2` `truck` avg `0.346`)

![Primary YOLO11m 4-Source + TTA — Urban Intersection Test Comparison](docs/test_photo_2_comparison.jpg)

### 1-Week Model Evolution (`v1 UA-DETRAC` → `Phase 1` → `Primary 4-Source YOLO11m`)

![Weekly Model Evolution — v1 UA-DETRAC vs Phase 1 3-Source vs Primary 4-Source YOLO11m](docs/phase1_5_results/weekly_evolution_comparison.jpg)

### Training Curves & Normalized Confusion Matrix (`YOLO11m @ 800px`, 4-Source)

| Training & Validation Curves (35 Epochs) | Normalized Confusion Matrix |
|---|---|
| ![Primary Training Curves](docs/phase1_5_results/results.png) | ![Primary Confusion Matrix](docs/phase1_5_results/confusion_matrix_normalized.png) |

---

## 🔍 Cross-Domain, Weather & Error Analysis (1,535 Validation Images)

Running [`src/analyze_errors_and_domains.py`](src/analyze_errors_and_domains.py) across all 1,535 validation images (`predict(conf=0.001, iou=0.60)`) revealed **exact bottlenecks** driving our next architectural upgrade ([`notebooks/04_yolo11m_p2_small_object.ipynb`](notebooks/04_yolo11m_p2_small_object.ipynb)):

* **Traffic Surveillance Domains Are Already 92.8%–95.5%:** `ua_detrac` achieves **`95.49%` mAP@50** (`sunny: 99.26%`, `rainy: 98.44%`, `cloudy: 92.05%`, **`night: 90.50%`**) and `mio_tcd` achieves **`92.83%` mAP@50** (`motorcycle: 95.21%`, `truck: 92.88%`).
* **Main Bottleneck — Non-Traffic `coco2017` Outliers (`59.14%`):** All 6 highest-error frames are `coco2017` non-traffic close-ups (museum exhibits, sidewalk parked motorcycle piles) and `minivan ↔ truck` label conflicts (`27 truck→car`, `40 car→truck`).
* **Small-Object & Night Gaps:** Small (`<32² px`) `truck` recall is **`43.9%`** and `motorcycle` is **`73.6%`**; `night` `truck` recall is **`72.7%`**.
* **Data-Driven Upgrade (`YOLO11m-P2` + COCO Cleaner):** [`configs/yolo11m-p2.yaml`](configs/yolo11m-p2.yaml) adds a `stride=4` `P2` detection head (`200×200` map), while [`src/data/clean_coco_traffic.py`](src/data/clean_coco_traffic.py) removes 341 non-traffic COCO close-ups/piles from `train` while keeping the `1,535`-image `val` split untouched.

![Cross-Domain, Weather & Object-Size Diagnostic Chart](docs/error_analysis/domain_weather_chart.jpg)

---

## 🚀 Scaled `YOLO11l @ 800px` & Multi-Model WBF Ensemble Results

To test real-data scaling ([`notebooks/05_yolo11l_scaled_4source.ipynb`](notebooks/05_yolo11l_scaled_4source.ipynb)), we expanded `train` from `11,010` to **`13,810` real frames** (`4,000` COCO minority + `3,000` VisDrone + `3,910` MIO-TCD + `2,900` UA-DETRAC) while keeping the **`1,535`-image `val` split untouched**, then trained **`YOLO11l`** (`25.3M` params, `40 epochs`) and fused all three complementary detectors (`YOLO11l + Phase 1.5 YOLO11m + YOLO11m-P2`, weights `1.3 : 1.0 : 0.9`) via [`src/evaluate_wbf_ensemble.py`](src/evaluate_wbf_ensemble.py):

### `YOLO11l @ 800px` Per-Class Validation Results (TTA / Standart)

| Class | Precision (Std / TTA) | Recall (Std / TTA) | **mAP@50 (Std / TTA)** | **mAP@50-95 (Std / TTA)** |
|---|---:|---:|---:|---:|
| **`car`** | **94.14%** / 94.12% | 90.27% / 90.00% | 95.01% / **🏆 95.13%** | 71.89% / 71.81% |
| **`motorcycle`** | 89.76% / **90.17%** | 70.22% / 70.20% | 82.92% / 83.69% | 52.39% / 54.49% |
| **`bus`** | **94.26%** / 90.38% | 90.99% / **92.02%** | **🏆 96.15%** / 95.87% | **🏆 84.52%** / 83.95% |
| **`truck`** | **88.89%** / 87.52% | 74.32% / 75.99% | 87.20% / **🏆 87.81%** | 68.51% / **🏆 69.83%** |
| **ALL (Mean)** | **🏆 91.76%** / 90.55% | 81.45% / 82.05% | **90.32%** / **90.63%** | 69.33% / **🏆 70.02%** |

### Cross-Domain & Real-World Gains via WBF 3-Model Ensemble (`docs/yolo11l_scaled_results/`)

* **Validation Domain Jumps (vs Phase 1.5 under identical `predict` 10-IoU eval):** `ua_detrac` **`96.42%`** (`95.49%` → `+0.93`), `mio_tcd` **`93.48%`** (`92.83%` → `+0.65`), `coco2017` **`66.29%`** (`59.14%` → **`+7.15` pts**!), `night` **`94.22%`** (`90.50%` → **`+3.72` pts**!), overall Recall **`84.41%`**.
* **Multi-Lane Highway ([`test_photo.jpg`](test_photo.jpg)):** **`YOLO11l`** detects **61 vehicles** (`44 car, 5 bus, 12 truck`); **WBF Ensemble** reaches **63 vehicles** (`42 car, 5 bus, 16 truck`, `bus` avg `0.750`).
* **Dense Urban Intersection ([`image.png`](image.png)):** **`YOLO11l`** detects **70 vehicles** (`58 car, 9 moto, 1 bus, 2 truck`); **WBF Ensemble** reaches **86 vehicles** (`65 car, 18 motorcycle, 1 bus, 2 truck`).

| WBF 3-Model Ensemble — Highway (`test_photo.jpg`) | WBF 3-Model Ensemble — Intersection (`image.png`) |
|---|---|
| ![WBF Highway Comparison](docs/yolo11l_scaled_results/highway_wbf_comparison.jpg) | ![WBF Intersection Comparison](docs/yolo11l_scaled_results/intersection_wbf_comparison.jpg) |

| `YOLO11l` Scaled Training Curves (Epoch 30–40 Resume) | `YOLO11l` Normalized Confusion Matrix |
|---|---|
| ![YOLO11l Training Curves](docs/yolo11l_scaled_results/results.png) | ![YOLO11l Confusion Matrix](docs/yolo11l_scaled_results/confusion_matrix_normalized.png) |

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

# 2. Run inference with the Primary 4-Source YOLO11m model (+ TTA)
python src/infer_test_photo.py --weights runs/yolo11m_4source_800/weights/best.pt --image test_photo.jpg --augment

# 3. Build the unified 4-source dataset (UA-DETRAC + MIO-TCD + COCO 2017 + VisDrone2019)
python src/data/build_unified_dataset.py --detrac-images-zip DETRAC-Images.zip --miotcd-tar MIO-TCD-Localization.tar --visdrone-max-train 2200
```

### Docker / WSL2 bellek ayarı

WSL2 için Windows kullanıcı profilinizdeki `%UserProfile%\.wslconfig` dosyasına aşağıdaki ayarı ekleyerek WSL belleğini 12 GB ile sınırlayın. Değişiklikten sonra PowerShell'de `wsl --shutdown` çalıştırıp WSL2'yi yeniden başlatın:

```ini
[wsl2]
memory=12GB
```

---

## 🌐 Two-Semester Project Roadmap

### Semester 1: Multi-Source Centralized Detector Optimization (**90.65% mAP@50 Achieved**)
* **UA-DETRAC (`src/data/prepare_detrac.py`):** Video-level zero-leakage stratified splitting, class-aware adaptive frame sampling (dense on `truck` & `bus`), and `<ignored_region>` masking.
* **MIO-TCD Localization (`src/data/prepare_miotcd.py`):** Minority-prioritized extraction (`motorcycle`, `single_unit_truck`, `articulated_truck`) from 137,743 North American fixed highway/intersection CCTV frames.
* **COCO 2017 Targeted Subset (`src/data/prepare_coco_subset.py`):** Downloads only the 241 MB annotation bundle and fetches selected minority-vehicle street images in parallel without downloading the full 18 GB archive.
* **VisDrone2019-DET Quality-Filtered (`src/data/prepare_visdrone.py`):** Adds 2,200 elevated/overpass high-density highway scenes while filtering sub-14px noisy specks and heavily occluded (`occlusion == 2`) boxes.
* **Primary Model (`notebooks/02_centralized_4source_yolo11m_960.ipynb`):** `YOLO11m @ 800px` centralized backbone achieving **90.65% mAP@50 (TTA)** / **89.96% (Standard)** on the 1,535-image benchmark.

### Semester 2: Cross-Domain Federated Learning with Flower (`flwr`)
Each dataset domain naturally models a realistic **Non-IID Federated Learning Client**:
* **Client 1 (`ua_detrac`):** East Asian highway CCTV cameras (4 weather domains: `sunny`, `cloudy`, `night`, `rainy`)
* **Client 2 (`mio_tcd`):** North American highway/intersection CCTV cameras (heavy commercial trucks & motorcycles)
* **Client 3 (`coco2017`):** General street-level / multi-angle traffic cameras
* **Client 4 (`visdrone2019`):** Elevated overpass / aerial high-density highway cameras

Raw camera images remain local on each client; only model parameter updates are aggregated on the central server via **FedAvg / FedProx**.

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
│   ├── federated/                               # Semester 2: Flower FL client/server modules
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
│   └── yolo11l_scaled_results/                  # YOLO11l Scaled & WBF 3-Model Ensemble plots, metrics & visuals
├── notebooks/
│   ├── 02_centralized_4source_yolo11m_960.ipynb # ★ PRIMARY: 4-source YOLO11m @ 800px (90.65% mAP@50)
│   ├── 05_yolo11l_scaled_4source.ipynb          # Final Upgrade: YOLO11l @ 800px + scaled data + WBF ensemble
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
