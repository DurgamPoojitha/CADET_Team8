"""
pages/about.py — About page.
PROJECT_TITLE, Team 8 table, guide, institution,
and both Video + Image system descriptions (reading Image dataset stats dynamically).
"""
import html
import json
from pathlib import Path
import streamlit as st
from project_info import (
    PROJECT_TITLE, ALT_TITLE, SHOW_ALT_TITLE,
    TEAM_NUMBER, INSTITUTION, GUIDE, TEAM, SITE_NAME, FULL_FORM,
)

_ROOT = Path(__file__).parent.parent
_IMAGE_DATASET_INFO = _ROOT / "models_image" / "dataset_info.json"
_IMAGE_TRAINING_INFO = _ROOT / "models_image" / "image_cadet_82a4b8328654_20261210_0903_training_info.json"


def _load_json_safe(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render():
    st.markdown("## About")

    # ── Project title ─────────────────────────────────────────────────────────
    st.markdown(f"### {PROJECT_TITLE}")

    if SHOW_ALT_TITLE:
        st.markdown(
            f'<p class="label-sc">Report title</p>'
            f'<p style="font-family:var(--serif);font-size:1.05rem;font-style:italic">'
            f'{ALT_TITLE}</p>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Team ─────────────────────────────────────────────────────────────────
    st.markdown(f"### Team {TEAM_NUMBER}")

    rows_html = "".join(
        f"<tr>"
        f"<td style='font-family:var(--mono);text-align:center'>{m['sno']}</td>"
        f"<td style='font-family:var(--mono);font-size:.82rem'>{m['reg']}</td>"
        f"<td style='font-family:var(--sans)'>{m['name']}</td>"
        f"</tr>"
        for m in TEAM
    )
    st.markdown(f"""
<table>
  <thead>
    <tr>
      <th style="text-align:center">S.No</th>
      <th>Register Number</th>
      <th>Student Name</th>
    </tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>
""", unsafe_allow_html=True)

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Guide & institution ────────────────────────────────────────────────────
    st.markdown("### Academic information")
    st.markdown(f"""
<table>
  <tbody>
    <tr>
      <td style="font-family:var(--mono);font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;color:var(--ink-muted);padding-right:1.2rem">Guide</td>
      <td>{GUIDE}</td>
    </tr>
    <tr>
      <td style="font-family:var(--mono);font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;color:var(--ink-muted)">Institution</td>
      <td>{INSTITUTION}</td>
    </tr>
  </tbody>
</table>
""", unsafe_allow_html=True)

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Video System description (preserved unchanged) ────────────────────────
    st.markdown("### System description — Video Module")
    st.markdown(f"""
**{SITE_NAME}** (*{FULL_FORM}*) is a deepfake video detector
built on top of a bimodal neural architecture combining spatial and temporal analysis.

**Core architecture:** EfficientNet-B1 (spatial frame features) → projection (1280 → 512) →
2-layer LSTM (temporal integration) → mean pooling → binary classifier.

**Key properties:**
- Identity-disjoint train/val/test split across FaceForensics++ C23, Celeb-DF, and UADFV.
- Compression-aware preprocessing: every training crop is re-encoded at JPEG quality 60–95
  to simulate social-media codec degradation.
- Adversarial training variant (FGSM-trained): trained with single-step FGSM perturbations
  (ε = 4/255) to maintain robustness under FGSM-type attacks.
- Grad-CAM spatial explanations for model transparency.
- Temperature-scaled probabilities and EER-calibrated thresholds.

**Version:** v9 (FGSM-only adversarial training, stabilised)
""")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── Image System description ──────────────────────────────────────────────
    st.markdown("### System description — Image Module")
    ds_info = _load_json_safe(_IMAGE_DATASET_INFO)
    tr_info = _load_json_safe(_IMAGE_TRAINING_INFO)

    split_counts = ds_info.get("split_counts", {})
    tr_cnt = split_counts.get("train", {})
    va_cnt = split_counts.get("val", {})
    te_cnt = split_counts.get("test", {})
    total_images = sum(int(s.get("total", 0)) for s in (tr_cnt, va_cnt, te_cnt))

    st.markdown(f"""
The CADET-AR **Image module** performs single-frame spatial deepfake detection using a single unified
**CADET** checkpoint (`legacy_xception` backbone with a 512-unit classification head).

**Datasets:**
- **FaceForensics++ C23** (`gradientvoyager/faceforensics-c23-extracted-faces-100k`)
- **Celeb-DF v2** image dataset (`pranabr0y/celebdf-v2image-dataset`)
- **140K Real and Fake Faces** (`xhlulu/140k-real-and-fake-faces`)

**Notebooks & Versions:**
- Training: **{tr_info.get('notebook_version', 'CADET Image Training v5')}** (`run_id`: `{tr_info.get('run_id', 'image_cadet_82a4b8328654_20261210_0903')}`)
- Testing: **CADET Image Testing v3**
""")

    if split_counts:
        st.markdown(f"""
<table>
  <thead>
    <tr>
      <th>Split</th>
      <th style="text-align:right">Real</th>
      <th style="text-align:right">Fake</th>
      <th style="text-align:right">Total</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Train</td><td style="font-family:var(--mono);text-align:right">{tr_cnt.get('real', 0):,}</td><td style="font-family:var(--mono);text-align:right">{tr_cnt.get('fake', 0):,}</td><td style="font-family:var(--mono);text-align:right">{tr_cnt.get('total', 0):,}</td></tr>
    <tr><td>Validation</td><td style="font-family:var(--mono);text-align:right">{va_cnt.get('real', 0):,}</td><td style="font-family:var(--mono);text-align:right">{va_cnt.get('fake', 0):,}</td><td style="font-family:var(--mono);text-align:right">{va_cnt.get('total', 0):,}</td></tr>
    <tr><td>Test (held-out)</td><td style="font-family:var(--mono);text-align:right">{te_cnt.get('real', 0):,}</td><td style="font-family:var(--mono);text-align:right">{te_cnt.get('fake', 0):,}</td><td style="font-family:var(--mono);text-align:right">{te_cnt.get('total', 0):,}</td></tr>
    <tr><td><strong>Combined Dataset</strong></td><td style="font-family:var(--mono);text-align:right"><strong>{tr_cnt.get('real', 0) + va_cnt.get('real', 0) + te_cnt.get('real', 0):,}</strong></td><td style="font-family:var(--mono);text-align:right"><strong>{tr_cnt.get('fake', 0) + va_cnt.get('fake', 0) + te_cnt.get('fake', 0):,}</strong></td><td style="font-family:var(--mono);text-align:right"><strong>{total_images:,}</strong></td></tr>
  </tbody>
</table>
""", unsafe_allow_html=True)
        st.caption(
            f"Manifest fingerprint: `{ds_info.get('manifest_fingerprint', 'n/a')}` · "
            f"Face detection rate: `{ds_info.get('face_detection_rate', 0):.2%}` (`{ds_info.get('face_detector_backend', 'haar_cascade')}`) · "
            f"Crop geometry: `{ds_info.get('face_crop_size', 320)}×{ds_info.get('face_crop_size', 320)}`, margin `{ds_info.get('face_margin', 1.3)}`, path-disjoint balanced splits."
        )
    else:
        st.warning("`models_image/dataset_info.json` not available; split counts cannot be displayed.")

    st.markdown("""
**Preprocessing & Robustness Methodology:**
- **Face extraction (`FaceCropper`):** MTCNN (`prob ≥ 0.85`) with automatic OpenCV Haar cascade fallback and reflection-padded `320 × 320` square cropping (`margin = 1.3`), resized to `299 × 299` and normalized with ImageNet statistics.
- **Mixed-condition robustness:** Single CADET checkpoint trained on an equal 25% mixture of Clean, Compressed (CSM: JPEG 30–70, downscale 0.7–1.0×, blur p=0.3), Adversarial (predicted-label FP32 FGSM up to ε = 8/255 with ALP Huber pairing), and CAR (`FGSM → CSM`).
- **Calibration & Explainability:** Scalar temperature scaling (`T = 1.0125`), EER threshold (`0.5071` on CAR validation), and Grad-CAM attribution over the final `Conv2d` layer.

**Image Model Limitations:**
- Operates on individual spatial face crops (`299 × 299`); does not capture temporal blinking or inter-frame inconsistencies.
- Trained on FaceForensics++ C23, Celeb-DF v2, and 140K Real and Fake Faces; performance on unseen post-2023 generative models (e.g. diffusion-based synthesis) is not established.
- Adversarial training and evaluation cover single-step $L_\\infty$ FGSM perturbations (`ε ≤ 16/255`) only; iterative attacks (PGD, BIM, C&W) were not evaluated and general adversarial robustness is not claimed.
- CSM models JPEG quality 30–70, bilinear resizing, and 3×3 Gaussian blur rather than modern codecs such as WebP/AVIF/HEIC re-encoding pipelines.
""")


render()
