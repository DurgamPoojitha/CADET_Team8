"""
components/image_method.py — CADET-AR Image Method tab.
Documents the SpatialDeepfakeDetector (legacy_xception) architecture,
4-condition CADET training mixture, FGSM + ALP + CSM + CAR methodology,
temperature calibration, EER threshold selection, and Grad-CAM explainability.
Reads exact training hyperparameters from models_image/ training metadata.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

_ROOT = Path(__file__).parent.parent
_MODELS_IMG_DIR = _ROOT / "models_image"
_RESULTS_IMG_DIR = _MODELS_IMG_DIR / "results"
_TRAINING_INFO_PATH = _MODELS_IMG_DIR / "image_cadet_82a4b8328654_20261210_0903_training_info.json"
_DEPLOY_CONFIG_PATH = _MODELS_IMG_DIR / "deploy_config.json"


@st.cache_data(ttl=3600)
def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render() -> None:
    if not _RESULTS_IMG_DIR.exists() or not any(_RESULTS_IMG_DIR.iterdir()):
        st.info("Image method artifacts not found in `models_image/results/`.")
        return

    tr_info = _load_json(_TRAINING_INFO_PATH)
    dep_cfg = _load_json(_DEPLOY_CONFIG_PATH)
    cfg = tr_info.get("config", {})
    adv_cfg = cfg.get("adversarial", {})
    comp_cfg = cfg.get("compression", {})
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})

    # ── Pipeline diagram ─────────────────────────────────────────────────────
    st.markdown('<p class="label-sc" style="margin-top:.6rem">Image analysis pipeline</p>', unsafe_allow_html=True)
    st.markdown("""
<div class="pipeline-wrap">
  <div class="pipeline-block"><strong>Image Input</strong><br>JPG / PNG / WEBP</div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">Face detection<br><em style="font-size:.65rem">MTCNN + Haar</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">320 × 320 crop<br><em style="font-size:.65rem">margin 1.3 · reflect</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">299 × 299 resize<br>+ ImageNet norm</div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block accent">Optional FGSM / CSM<br><em style="font-size:.65rem">Clean · CSM · FGSM · CAR</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block accent">XceptionNet<br><em style="font-size:.65rem">legacy_xception</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">Classification head<br><em style="font-size:.65rem">FC 512 → 1 logit</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block accent">Temperature<br>calibration<br><em style="font-size:.65rem">T = 1.0125</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">EER threshold<br><em style="font-size:.65rem">θ = 0.5071</em></div>
  <div class="pipeline-arrow">→</div>
  <div class="pipeline-block">Verdict<br>+ Grad-CAM</div>
</div>
""", unsafe_allow_html=True)

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Architecture ─────────────────────────────────────────────────────────
    st.markdown("### Spatial model architecture — XceptionNet (`legacy_xception`)")
    hidden_sz = model_cfg.get("options", {}).get("head_hidden_size", 512)
    dropout_p = model_cfg.get("options", {}).get("head_dropout", 0.3)
    inp_size = model_cfg.get("input_size", dep_cfg.get("img_size", 299))
    st.markdown(f"""
**Backbone — XceptionNet with depthwise separable convolutions**  
CADET processes each `{inp_size} × {inp_size}` RGB face crop through a `timm` `legacy_xception` backbone.
XceptionNet replaces standard spatial convolutions with **depthwise separable convolutions**, decoupling
cross-channel (1×1 pointwise) correlations from spatial (3×3 depthwise) filtering. This captures
subtle high-frequency blending seams, upsampling checkerboard artifacts, and skin-texture inconsistencies
characteristic of face-swap deepfakes.

**Classification head & single-logit output**  
The pooled backbone feature representation is passed through:
`Linear(2048 → {hidden_sz}) → ReLU → Dropout({dropout_p}) → Linear({hidden_sz} → 1)`
producing a single fake-vs-real logit (`Real = 0`, `Fake = 1`).
""")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Unified CADET Training Mixture ───────────────────────────────────────
    st.markdown("### Single CADET checkpoint & 4-condition training mixture")
    st.markdown("""
> **Important distinction:** Clean, Compressed, Adversarial, and CAR are **training sample conditions**
> mixed inside the single final **CADET** model (`variant = "cadet"`), **not** four selectable demo checkpoints.

During training (`CADET Image Training v5`), every mini-batch (`adversarial_batch_size = 32`) is partitioned
into four equal 25% subsets:
1. **25% Clean** — standard ImageNet-normalized face crops.
2. **25% Compressed (CSM)** — pixel-space downscale/upscale, optional Gaussian blur, and JPEG re-encoding.
3. **25% Adversarial (FGSM)** — single-step FGSM perturbations in strict FP32.
4. **25% CAR (`FGSM → CSM`)** — adversarial perturbation followed strictly by Compression Simulation.

This joint exposure trains one unified detector to remain accurate across clean uploads, compressed
social-media re-encodes, adversarial perturbations, and combined attacks simultaneously.
""")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 3-column Robustness & Explainability Breakdown ───────────────────────
    st.markdown("### Robustness, compression, calibration, and explainability")
    col1, col2, col3 = st.columns(3)

    with col1:
        eps_rng = adv_cfg.get("eps_range_255", [0.0, 8.0])
        st.markdown(f"""
**FGSM & Adversarial Logit Pairing (ALP)**

- **Method:** Single-step $L_\\infty$ FGSM computed in strict **FP32** (`reduction="mean"`), avoiding BatchNorm stat mutation (`eval()` mode).
- **Predicted labels:** Uses `label_source = "{adv_cfg.get('train_label_source', 'pred')}"` during both training and validation to avoid label leaking.
- **Epsilon schedule:** Uniform per-sample `Uniform({eps_rng[0]:.0f}, {eps_rng[1]:.0f}/255)` with {adv_cfg.get('eps_warmup_epochs', 1.0)}-epoch linear warmup.
- **ALP loss:** Huber loss (`weight = {adv_cfg.get('alp_weight', 0.05)}`, `delta = {adv_cfg.get('alp_huber_delta', 1.0)}`) pairing perturbed logits with detached clean/compressed reference logits.
""")

    with col2:
        jq = comp_cfg.get("jpeg_quality_range", [30, 70])
        ds = comp_cfg.get("downscale_range", [0.7, 1.0])
        st.markdown(f"""
**Compression Simulation Module (CSM) & CAR**

- **Resampling:** Downscales by `{ds[0]}–{ds[1]}×` (`INTER_AREA`) then upscales (`INTER_LINEAR`).
- **Gaussian blur:** Applied with probability `{comp_cfg.get('blur_probability', 0.3)}` (`kernel = {comp_cfg.get('blur_kernel_size', 3)}×{comp_cfg.get('blur_kernel_size', 3)}`).
- **JPEG re-encode:** Quality sampled uniformly in `[{jq[0]}, {jq[1]}]`.
- **CAR ordering:** Always applies **FGSM first, then CSM**, matching realistic social-media re-encoding of adversarial uploads.
""")

    with col3:
        temp_v = tr_info.get("temperature", dep_cfg.get("temperature", 1.0125157))
        thr_v = tr_info.get("val_selected_threshold", dep_cfg.get("val_selected_threshold", 0.5070875))
        thr_ref = tr_info.get("threshold_reference", dep_cfg.get("threshold_reference", "car"))
        st.markdown(f"""
**Calibration, Thresholding & Grad-CAM**

- **Temperature scaling:** Scalar `T = {float(temp_v):.4f}` fitted on validation logits (`NLL` minimization); `P(fake) = sigmoid(logit / T)` in `float64`.
- **EER threshold:** Validation-selected (`{thr_ref.upper()}`) Equal Error Rate threshold `θ = {float(thr_v):.4f}` (`val_selected_accuracy = {tr_info.get('val_selected_accuracy', 0.7892):.2%}`).
- **Grad-CAM:** Hooks the final `Conv2d` layer in XceptionNet using the fake-class logit gradient (`COLORMAP_JET`, `alpha = 0.45`).
""")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Exact Notebook Training Configuration Table ──────────────────────────
    st.markdown("### Exact CADET v5 training configuration")
    if tr_info:
        rows = [
            ("Run ID", tr_info.get("run_id", "n/a")),
            ("Notebook version", tr_info.get("notebook_version", "CADET Image Training v5")),
            ("Backbone / input", f"{model_cfg.get('backbone_name', 'legacy_xception')} ({inp_size}×{inp_size} RGB)"),
            ("Face crop preprocessing", f"face_crop_size={tr_info.get('dataset_preprocessing', {}).get('face_crop_size', 320)}, margin={tr_info.get('dataset_preprocessing', {}).get('face_margin', 1.3)}"),
            ("Manifest fingerprint", tr_info.get("manifest_fingerprint", "n/a")),
            ("Backbone / Head LR", f"{train_cfg.get('backbone_lr', 1e-5)} / {train_cfg.get('head_lr', 1e-4)} (AdamW, wd={train_cfg.get('backbone_weight_decay', 1e-4)})"),
            ("Loss stabilization", f"BCEWithLogits (label_smoothing={train_cfg.get('label_smoothing', 0.05)}) + logit L2={train_cfg.get('logit_l2_weight', 1e-3)} + ALP={adv_cfg.get('alp_weight', 0.05)}"),
            ("EMA & Selection", f"EMA decay={train_cfg.get('ema_decay', 0.995)} · best_epoch={tr_info.get('best_epoch', 'n/a')} · best_val_roc_auc={tr_info.get('best_val_roc_auc', 0):.4f}"),
            ("Calibration & Threshold", f"T={float(temp_v):.6f} · threshold={float(thr_v):.6f} ({tr_info.get('threshold_method', 'eer').upper()} on {thr_ref})"),
        ]
        tbody = "".join(
            f"<tr><td>{html.escape(k)}</td><td style='font-family:var(--mono);font-size:.8rem'>{html.escape(str(v))}</td></tr>"
            for k, v in rows
        )
        st.markdown(
            f"<table><thead><tr><th>Configuration Item</th><th>Recorded Value</th></tr></thead><tbody>{tbody}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("Training metadata JSON (`image_cadet_*_training_info.json`) not available.")
