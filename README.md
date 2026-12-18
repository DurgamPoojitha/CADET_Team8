# CADET-AR

**Compression Aware Deepfake Explanation Technology – Adversarially Robust**

A unified Streamlit forensic web application for **Video** and **Image** deepfake detection.  
Team 8 · Amrita School of Engineering, Department of CSE

---

## Table of Contents

1. [Requirements](#1-requirements)
2. [Project layout](#2-project-layout)
3. [Setup](#3-setup)
4. [Required model checkpoints](#4-required-model-checkpoints)
5. [Run the app](#5-run-the-app)
6. [Pre-compute video sample cache](#6-pre-compute-video-sample-cache)
7. [Validation & regression tests](#7-validation--regression-tests)
8. [CPU performance benchmarks](#8-cpu-performance-benchmarks)
9. [Architecture overview (Video & Image)](#9-architecture-overview-video--image)
10. [Deployment checklist](#10-deployment-checklist)

---

## 1. Requirements

| Software | Tested version | Role |
|---|---|---|
| Python | 3.10 – 3.14 | Runtime |
| PyTorch | 2.15.0 (CPU) | Inference engine (CUDA auto-used if present) |
| torchvision | 0.29.2 | EfficientNet-B1 backbone & image transforms |
| timm | 1.0.32 | `legacy_xception` backbone (Image module) |
| facenet-pytorch | 2.6.0 | MTCNN face detector (auto Haar fallback) |
| OpenCV | 4.14.0.94 | Video decoding, Haar cascades, CSM JPEG/blur, Grad-CAM colormaps |
| Streamlit | 1.67.0 | Web UI |
| Pillow | 13.0.0 | Image decoding & EXIF handling |
| NumPy | 2.5.5 | Array processing |
| Pandas | 3.1.1 | Results CSV/JSON processing |
| Altair | 6.3.0 | Interactive epsilon/AUC charts |
| Plotly | 7.2.0 | Charting support |

> [!NOTE]
> Both Video and Image modules run fully on CPU. No GPU is required; CUDA is used automatically if available.

---

## 2. Project layout

> [!IMPORTANT]
> **Already included in `cadet-ar-app`:** all application code, UI components, Video & Image configs, Video & Image `results/` metrics and figures, Video sample clips + cached overlays (`samples/`), and Image held-out test samples (`samples_image/`).  
> **Must be supplied manually after cloning:** only the three `.pth` checkpoint files (excluded from git due to file size). See [§ 4](#4-required-model-checkpoints).

```
cadet_ar/
├── app.py                              ✅ Streamlit entry-point (validates Video checkpoints & warms models)
├── inference.py                        ✅ Video inference engine (EfficientNet-B1 + 2-layer LSTM)
├── image_inference.py                  ✅ Image inference engine (CADET legacy_xception + FGSM + CSM + Grad-CAM)
├── make_samples.py                     ✅ Regenerates Video pre-computed sample cache
├── smoke_test.py                       ✅ Video validation suite (60 checks)
├── validate_all.py                     ✅ Image parity & regression validation suite (37 checks)
├── project_info.py                     ✅ Shared identity & directory constants
├── requirements.txt                    ✅ Pinned dependencies (Video + Image)
├── DEMO_SCRIPT.md                      ✅ Presentation walkthrough script
├── assets/
│   └── styles.css                      ✅ Forensic case-file custom theme
├── components/
│   ├── video_method.py                 ✅ Method -> Video tab
│   ├── video_results.py                ✅ Results -> Video tab
│   ├── image_analyse.py                ✅ Analyse -> Image tab
│   ├── image_method.py                 ✅ Method -> Image tab
│   └── image_results.py                ✅ Results -> Image tab
├── pages/
│   ├── analyse.py                      ✅ Unified Video | Image Analyse page
│   ├── method.py                       ✅ Unified Video | Image Method page
│   ├── results.py                      ✅ Unified Video | Image Results page
│   └── about.py                        ✅ Team, Guide, Video & Image dataset/system details
├── models/
│   ├── best_clean_model.pth            ⚠️  NOT in git (44 MB) — copy manually for Video Clean model
│   ├── best_fgsm_model.pth             ⚠️  NOT in git (44 MB) — copy manually for Video FGSM model
│   ├── deploy_config.json              ✅ Video temperatures & thresholds
│   └── results/                        ✅ Video evaluation CSVs/JSONs & 19 figures
├── models_image/
│   ├── image_cadet_82a4b8328654_20261210_0903_weights.pth  ⚠️  NOT in git (84 MB) — copy manually for Image CADET
│   ├── deploy_config.json                                  ✅ Image CADET config, T & threshold
│   ├── dataset_info.json                                   ✅ Split counts & manifest fingerprint
│   ├── image_cadet_82a4b8328654_20261210_0903_training_info.json ✅ Full CADET v5 training metadata
│   └── results/                                            ✅ CADET_Test_v3 12-row metrics, summary & PNGs
│       ├── test_table_12rows.{csv,json}
│       ├── test_metrics_by_condition.{csv,json}
│       ├── test_summary.json
│       ├── test_predictions.csv                            ⚠️  Optional raw 45 MB per-sample dump (excluded from git)
│       └── figures/                                        ✅ Plots + 4-condition Grad-CAM panels
├── samples/
│   ├── manifest.json                   ✅ Video sample ground-truth labels
│   ├── cached_results.json             ✅ Pre-computed Video sample results
│   ├── 0000.mp4, 0013.mp4              ✅ Real Video sample clips
│   ├── 0000_fake.mp4, 0013_fake.mp4    ✅ Fake Video sample clips
│   └── cache/                          ✅ Pre-computed Video crops, face boxes & Grad-CAM JPGs
└── samples_image/
    ├── manifest.json                   ✅ Held-out Image sample labels + pre-computed CADET_Test_v3 scores
    └── *.png                           ✅ 4 held-out Celeb-DF v2 face crops (2 real, 2 fake)
```

---

## 3. Setup

```bash
# 1. Clone the cadet-ar-app branch
git clone -b cadet-ar-app https://github.com/DurgamPoojitha/CADET_Team8.git cadet_ar
cd cadet_ar

# 2. Create a virtual environment (Python 3.10 or later)
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

> [!IMPORTANT]
> Use `opencv-python==4.14.0.94`. Some `opencv-python-headless` builds omit OpenCV's `haarcascades` data/object-detection module required for face detection and fallback cropping.

---

## 4. Required model checkpoints

Because `.pth` binaries are large (44–84 MB each), they are excluded by `.gitignore`. Copy the three trained checkpoints after cloning:

```bash
# Video checkpoints -> models/
cp /path/to/best_clean_model.pth  models/best_clean_model.pth
cp /path/to/best_fgsm_model.pth   models/best_fgsm_model.pth

# Image CADET checkpoint -> models_image/
cp /path/to/image_cadet_82a4b8328654_20261210_0903_weights.pth \
   models_image/image_cadet_82a4b8328654_20261210_0903_weights.pth
```

- All JSON configs (`deploy_config.json`, `dataset_info.json`, `*_training_info.json`), all **Results** figures/CSVs, and all **Sample** clips/images are already committed in `cadet-ar-app`.
- If the Video `.pth` files are missing, `app.py` stops on startup with a clear setup notice listing the missing paths.
- If the Image `.pth` file is missing, the app still starts for Video + Image **Method** / **Results** / **About** pages and pre-computed Image sample previews, while showing a setup warning before live Image inference.
- Both directory-unpacked PyTorch checkpoint folders and single-file `.pth` zip archives are supported by `image_inference.py`.

---

## 5. Run the app

```bash
source venv/bin/activate
streamlit run app.py --server.port=8501 --server.headless=true
```

Open **http://localhost:8501** in your browser.

- On first startup, Video models (`fgsm` and `clean`) are warmed once via `@st.cache_resource`.
- On first Image analysis, the CADET `legacy_xception` model is loaded once via `@st.cache_resource`.
- Switching between `Analyse`, `Method`, `Results`, `About`, or between `Video` / `Image` tabs does not reload models or rerun inference.

---

## 6. Pre-compute video sample cache

Pre-computed caches for both Video and Image samples are already committed. To regenerate the Video cache after changing Video checkpoints or thresholds:

```bash
source venv/bin/activate
python make_samples.py
```

---

## 7. Validation & regression tests

Run both test suites after setup:

```bash
source venv/bin/activate

# Image module: checkpoint parity, FaceCropper, FGSM/CSM/CAR, Grad-CAM, UI imports (37 checks)
python validate_all.py

# Video regression suite: checkpoints, live 16-frame inference, cache, Results assets (60 checks)
python smoke_test.py
```

Both suites should exit `0` (`37/37 PASSED` and `60/60 PASSED`).

---

## 8. CPU performance benchmarks

Measured on an Apple M-series CPU (no GPU):

### Video Pipeline (16-frame clip, up to 10 s)

| Stage | Time |
|---|---|
| Model warm-up (first load) | ~0.2 s |
| Face detection & 32-frame pooling | ~0.5 s |
| JPEG Q95 roundtrip | ~0.1 s |
| Forward pass (`EfficientNet-B1` × 16 + LSTM) | ~10 s |
| Grad-CAM backprop (6 frames) | ~25 s |
| FGSM stress pass (optional toggle) | ~10 s |
| **Total without stress / with stress** | **~35 s / ~45 s** |

### Image Pipeline (single image)

| Stage | Time |
|---|---|
| Model warm-up (first Image run) | ~0.3 s |
| `FaceCropper` (`MTCNN` + Haar fallback, `320×320`) | ~0.3 – 0.5 s |
| `CADET` (`legacy_xception` `299×299`) + Grad-CAM | ~1.5 – 2.0 s |
| Optional 4-condition Grad-CAM comparison | ~5 – 6 s |

> [!TIP]
> Pre-computed Video sample clips load immediately, and Image sample/live runs complete in ~2.4 s on CPU.

---

## 9. Architecture overview (Video & Image)

| Component | Video Module (`inference.py`) | Image Module (`image_inference.py`) |
|---|---|---|
| Backbone | `EfficientNet-B1` (weights=None; checkpoint supplies weights) | `timm` `legacy_xception` (pretrained=False; checkpoint supplies weights) |
| Head / Temporal | Projection `1280 → 512` + 2-layer unidirectional `LSTM` (hidden `512`) + mean pool + `512 → 256 → 1` | `Linear(2048 → 512) → ReLU → Dropout(0.3) → Linear(512 → 1)` |
| Selectable Models | `FGSM-trained` (default) & `Clean-trained` | Single final **`CADET`** checkpoint (`variant = "cadet"`) |
| Face Detection | OpenCV Haar cascades across every 4th frame + outlier filter | `FaceCropper`: `MTCNN` (`prob ≥ 0.85`) with OpenCV Haar cascade fallback |
| Crop & Resize | Square `256×256` (`margin 1.3`), central-square fallback → `224×224` | Square `320×320` (`margin 1.3`, `BORDER_REFLECT_101`), centered-square fallback → `299×299` |
| Compression | Training: JPEG 60–95 + blur; Eval/Inference: JPEG Q95 roundtrip | CSM: JPEG quality 30–70, downscale `0.7–1.0×`, blur (`p=0.3`, `k=3`) |
| Conditions | Clean upload + optional `ε = 1/255` FGSM stress test (`label_source="pred"`) | `Clean`, `CSM-only`, `FGSM-only`, `CAR (FGSM → CSM)` with `ε ∈ {0,1,2,4,8,16}/255` |
| Calibration | `T_clean = 0.5537`, `T_fgsm = 0.9502` | `T = 1.0125` (`float64` `sigmoid(logit / T)`) |
| Decision Threshold | `clean: 0.3156`, `fgsm: 0.5129` (`inconclusive` margin `< 0.08` or fallback crop) | `val_selected_threshold = 0.5071` (EER on `CAR` validation) |
| Explainability | `VideoGradCAM` on `model.feature_extractor[0][-1]` (6 frames) | Grad-CAM on final `Conv2d` in `legacy_xception` (fake-class score) |
| Training Datasets | FaceForensics++ C23 · Celeb-DF · UADFV | FaceForensics++ C23 · Celeb-DF v2 · 140K Real and Fake Faces |

---

## 10. Deployment checklist

For hosting platforms (Streamlit Community Cloud, Hugging Face Spaces, VM, or Docker):
1. Set entrypoint to `cadet_ar/app.py` and install dependencies from `cadet_ar/requirements.txt`.
2. Verify Python `>= 3.10` and `opencv-python==4.14.0.94`.
3. Provision the three checkpoint binaries (`models/best_clean_model.pth`, `models/best_fgsm_model.pth`, and `models_image/image_cadet_82a4b8328654_20261210_0903_weights.pth`) on disk alongside the committed `models/results/`, `models_image/results/`, `samples/`, and `samples_image/` folders.

---

*CADET-AR · Research prototype · Team 8 · Amrita School of Engineering.*
