"""
components/image_analyse.py — CADET-AR Image analysis UI (Analyse -> Image tab).
Uses ONLY the final CADET XceptionNet model via image_inference.py.
Keeps Video module completely separate and unchanged.
"""

from __future__ import annotations

import datetime
import html
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_SAMPLES_DIR = _ROOT / "samples_image"
_ERROR_LOG = _ROOT / "error.log"

_IMAGE_INFERENCE_OK = False
_IMAGE_INFERENCE_ERR = ""
try:
    import image_inference
    _IMAGE_INFERENCE_OK = True
except Exception as _exc:
    _IMAGE_INFERENCE_OK = False
    _IMAGE_INFERENCE_ERR = str(_exc)


def _log_image_error(context: str, exc: Exception) -> None:
    with open(_ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n--- [{datetime.datetime.now()}] IMAGE ERROR in {context} ---\n")
        f.write(traceback.format_exc())
        f.write("\n")


@st.cache_resource(show_spinner="Loading CADET Image model (XceptionNet)…")
def _cached_image_model():
    return image_inference.load_image_model()


@st.cache_data(ttl=600)
def _load_sample_manifest() -> list[dict[str, Any]]:
    manifest_path = _SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _fmt_ms(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000.0:.2f} s"


def _render_image_verdict(verdict: str, verdict_label: str, prob_fake: float, prob_real: float, threshold: float, used_fallback: bool) -> None:
    cls = "verdict-manipulated" if verdict == "manipulated" else "verdict-authentic"
    display_title = f"FAKE (MANIPULATED)" if verdict_label == "FAKE" else f"REAL (AUTHENTIC)"
    fallback_note = (
        " · Central square crop fallback used (no face bbox detected)"
        if used_fallback
        else ""
    )
    st.markdown(f"""
<div class="{cls}">
  {html.escape(display_title)}
</div>
<div class="verdict-sub">
  P(fake) = {prob_fake:.4f} &nbsp;·&nbsp; P(real) = {prob_real:.4f} &nbsp;·&nbsp; threshold = {threshold:.4f}{html.escape(fallback_note)}
</div>
""", unsafe_allow_html=True)
    st.markdown('<div style="margin:.6rem 0"></div>', unsafe_allow_html=True)


def _render_image_gauge(prob: float, threshold: float, verdict: str) -> None:
    pct = max(0, min(100, int(round(prob * 100))))
    thr_pct = max(0, min(100, int(round(threshold * 100))))
    fill_color = "var(--accent)" if verdict == "manipulated" else "var(--authentic)"
    st.markdown(f"""
<div class="gauge-wrap">
  <div style="display:flex;justify-content:space-between;margin-bottom:.2rem">
    <span>P(fake) = <strong style="font-family:var(--mono);color:var(--ink)">{prob:.4f}</strong></span>
    <span>val_selected threshold = <strong style="font-family:var(--mono);color:var(--ink)">{threshold:.4f}</strong></span>
  </div>
  <div class="gauge-bar-bg">
    <div class="gauge-bar-fill" style="width:{pct}%;background:{fill_color}"></div>
    <div class="gauge-marker" style="left:{thr_pct}%;"></div>
  </div>
  <div style="display:flex;justify-content:space-between">
    <span>0.000 — Real</span>
    <span>Fake — 1.000</span>
  </div>
</div>
""", unsafe_allow_html=True)


def _condition_display_name(condition_key: str, eps_255: int) -> str:
    if condition_key == "clean":
        return "Clean (ε = 0)"
    if condition_key == "compressed":
        return "CSM-only (JPEG 30–70, downscale, blur)"
    if condition_key == "adversarial":
        return f"FGSM-only (ε = {eps_255}/255, label_source='pred')"
    if condition_key == "car":
        return f"CAR: FGSM (ε = {eps_255}/255) → CSM"
    return condition_key


def render() -> None:
    if not _IMAGE_INFERENCE_OK:
        st.markdown(f"""
<div style="background:#FDE8E8;border-left:3px solid #D32F2F;padding:1rem;margin:0.8rem 0;font-family:var(--sans);font-size:0.9rem;color:#721C24;border-radius:2px;">
  <strong>Image Inference Module Unavailable:</strong> {html.escape(_IMAGE_INFERENCE_ERR)}
</div>
""", unsafe_allow_html=True)
        return

    meta = image_inference.get_image_metadata()
    deploy_cfg = meta.get("deploy_config", {})
    training_info = meta.get("training_info", {})
    weights_ok = meta.get("weights_exists", False)

    # ── Model Card (CADET only) ──────────────────────────────────────────────
    st.markdown('<p class="label-sc">Model</p>', unsafe_allow_html=True)
    st.radio(
        "Image detector",
        options=["CADET (Final Model — Default)"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="img_model_radio",
    )
    run_id = deploy_cfg.get("run_id", "image_cadet_82a4b8328654_20261210_0903")
    thr_val = float(deploy_cfg.get("val_selected_threshold", 0.5070875))
    temp_val = float(deploy_cfg.get("temperature", 1.0125157))
    st.caption(
        f"**CADET (`{deploy_cfg.get('backbone_name', 'legacy_xception')}`)** — "
        f"trained on Clean, CSM, FGSM, and CAR sample mixture (`run_id`: `{run_id}`, "
        f"`T = {temp_val:.4f}`, EER threshold `{thr_val:.4f}`)."
    )

    if not weights_ok:
        st.markdown(f"""
<div style="background:#FFF3CD;border-left:3px solid #856404;padding:0.8rem 1rem;margin:0.6rem 0;font-family:var(--sans);font-size:0.85rem;color:#856404;">
  <strong>Checkpoint Required for Live Inference:</strong> Place <code>{html.escape(deploy_cfg.get('checkpoint_file', 'image_cadet_weights.pth'))}</code>
  in <code>cadet_ar/models_image/</code> to enable live image evaluation. Pre-computed held-out test samples remain inspectable.
</div>
""", unsafe_allow_html=True)

    st.markdown('<hr style="margin:.5rem 0 1rem">', unsafe_allow_html=True)

    # ── Advanced Options (Inference Conditions) ──────────────────────────────
    with st.expander("⚙ Advanced options (inference condition & Grad-CAM comparison)"):
        cond_labels = {
            "Clean": "clean",
            "CSM-only": "compressed",
            "FGSM-only": "adversarial",
            "CAR: FGSM followed by CSM": "car",
        }
        selected_cond_label = st.radio(
            "Inference condition",
            options=list(cond_labels.keys()),
            index=0,
            horizontal=True,
            key="img_condition_radio",
        )
        condition_key = cond_labels[selected_cond_label]

        eps_255 = 0
        if condition_key in ("adversarial", "car"):
            eps_255 = st.select_slider(
                "FGSM Epsilon (pixel space / 255)",
                options=[0, 1, 2, 4, 8, 16],
                value=4,
                format_func=lambda v: f"{v}/255",
                key="img_eps_slider",
                help="Single-step FP32 FGSM perturbation using predicted labels (label_source='pred').",
            )
            st.caption(
                "Applies predicted-label FP32 FGSM (`reduction='mean'`, ImageNet normalization-aware bounds)."
            )

        if condition_key in ("compressed", "car"):
            st.caption(
                "CSM applies JPEG quality 30–70, downscale 0.7–1.0×, and Gaussian blur (p=0.3, kernel=3)."
            )

        with_comparison = st.checkbox(
            "Generate 4-condition Grad-CAM comparison (Clean, CSM, FGSM, CAR)",
            value=False,
            key="img_4cond_toggle",
            help="Runs all four inference conditions on this image using the single CADET checkpoint.",
        )

    # ── STEP 1: Input ────────────────────────────────────────────────────────
    st.markdown('<div class="step-num">Step 1</div>', unsafe_allow_html=True)
    st.markdown("### Input")

    input_mode = st.radio(
        "Image source",
        ["Choose a sample image", "Upload an image"],
        horizontal=True,
        label_visibility="collapsed",
        key="img_input_mode_radio",
    )

    sample_manifest = _load_sample_manifest()
    image_path: str | None = None
    image_name: str | None = None
    is_sample_mode = False
    selected_sample_obj: dict[str, Any] | None = None
    temp_file_to_clean: str | None = None

    if input_mode == "Choose a sample image":
        is_sample_mode = True
        if not sample_manifest:
            st.warning("No held-out test sample images found in `samples_image/`.")
            return

        st.markdown(
            "<p style='font-size:0.85rem;color:var(--ink-muted);margin-bottom:0.5rem;'>"
            "Select a face-cropped sample from the held-out test split (`320 × 320` PNG, no second face crop):</p>",
            unsafe_allow_html=True,
        )
        default_file = sample_manifest[0]["file"]
        selected_file = st.session_state.get("img_selected_sample", default_file)
        cols = st.columns(len(sample_manifest))
        for idx, s_obj in enumerate(sample_manifest):
            with cols[idx]:
                s_path = _SAMPLES_DIR / s_obj["file"]
                gt = s_obj.get("ground_truth", "unknown").lower()
                gt_color = "#3D6B4F" if gt == "real" else "#C45A00"
                if s_path.is_file():
                    st.image(str(s_path), use_container_width=True)
                st.markdown(
                    f"<div style='text-align:center;font-size:0.72rem;font-family:var(--mono);word-break:break-all;'>"
                    f"<strong>{html.escape(s_obj.get('dataset', 'test'))}</strong><br>"
                    f"<span style='display:inline-block;padding:1px 6px;margin-top:2px;border-radius:2px;"
                    f"background:{gt_color}1A;color:{gt_color};font-weight:700;font-size:0.68rem;'>"
                    f"Ground truth: {gt.upper()}</span></div>",
                    unsafe_allow_html=True,
                )
                btn_lbl = "Selected" if selected_file == s_obj["file"] else "Select"
                if st.button(btn_lbl, key=f"img_sel_{s_obj['file']}", use_container_width=True):
                    st.session_state["img_selected_sample"] = s_obj["file"]
                    st.rerun()

        selected_sample_obj = next(
            (s for s in sample_manifest if s["file"] == selected_file), sample_manifest[0]
        )
        image_name = selected_sample_obj["file"]
        image_path = str(_SAMPLES_DIR / image_name)

        st.markdown("""
<div style="background:#EDE8DF;border-left:3px solid #1A1612;padding:0.45rem 0.8rem;margin:0.8rem 0;font-family:var(--mono);font-size:0.78rem;">
  <strong>HELD-OUT TEST SAMPLE:</strong> Image is already 320×320 face-cropped from <code>image_dataset_v1</code>; face cropping will not run a second time.
</div>
""", unsafe_allow_html=True)

        # Show pre-computed notebook prediction card for the chosen sample + condition
        lookup_eps = 0 if condition_key in ("clean", "compressed") else int(eps_255)
        pre_dict = selected_sample_obj.get("precomputed", {})
        pre_entry = pre_dict.get(f"{condition_key}:{lookup_eps}")
        if pre_entry:
            pre_prob = float(pre_entry["prob_fake"])
            pre_pred = str(pre_entry["pred_label_name"]).upper()
            pre_corr = "Match" if pre_entry["correct"] else "Misclassified"
            pre_col = "#3D6B4F" if pre_pred == "REAL" else "#C45A00"
            st.markdown(f"""
<div style="background:var(--bg-alt);border:1px solid var(--rule);padding:0.75rem 1rem;margin:0.6rem 0;border-radius:2px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
    <span class="label-sc" style="margin:0;">Pre-computed Notebook Result (<code>CADET_Test_v3</code>)</span>
    <span style="font-family:var(--mono);font-size:0.72rem;background:#1A1612;color:#FAF7F2;padding:2px 7px;border-radius:2px;">PRE-COMPUTED</span>
  </div>
  <div style="margin-top:0.45rem;font-family:var(--mono);font-size:0.82rem;">
    Condition: <strong>{html.escape(_condition_display_name(condition_key, lookup_eps))}</strong> &nbsp;·&nbsp;
    Verdict: <strong style="color:{pre_col}">{pre_pred}</strong> &nbsp;·&nbsp;
    P(fake) = <strong>{pre_prob:.6f}</strong> &nbsp;·&nbsp;
    Ground truth: <strong>{str(pre_entry['true_label_name']).upper()}</strong> ({pre_corr})
  </div>
</div>
""", unsafe_allow_html=True)

    else:
        is_sample_mode = False
        uploaded = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key="img_file_uploader",
            help="Supported formats: JPG, JPEG, PNG, WEBP",
        )
        if uploaded is not None:
            image_name = uploaded.name
            raw_bytes = uploaded.getvalue()
            if len(raw_bytes) > 50 * 1024 * 1024:
                st.markdown("""
<div style="background:#FDE8E8;border-left:3px solid #D32F2F;padding:0.6rem 0.8rem;margin:0.8rem 0;font-family:var(--sans);font-size:0.85rem;color:#721C24;">
  <strong>File Size Exceeded:</strong> Maximum supported image size is 50 MB.
</div>
""", unsafe_allow_html=True)
                return

            suffix = Path(uploaded.name).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                st.markdown("""
<div style="background:#FDE8E8;border-left:3px solid #D32F2F;padding:0.6rem 0.8rem;margin:0.8rem 0;font-family:var(--sans);font-size:0.85rem;color:#721C24;">
  <strong>Unsupported Format:</strong> Please upload a JPG, JPEG, PNG, or WEBP image.
</div>
""", unsafe_allow_html=True)
                return

            # Save temp file (cleaned in finally around inference)
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tfile.write(raw_bytes)
            tfile.flush()
            tfile.close()
            image_path = tfile.name
            temp_file_to_clean = tfile.name

            # Validate readability before running
            try:
                _ = image_inference._decode_image_rgb(Path(image_path))
            except Exception as err_img:
                if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                    os.remove(temp_file_to_clean)
                st.markdown(f"""
<div style="background:#FDE8E8;border-left:3px solid #D32F2F;padding:0.6rem 0.8rem;margin:0.8rem 0;font-family:var(--sans);font-size:0.85rem;color:#721C24;">
  <strong>Invalid Image:</strong> {html.escape(str(err_img))}
</div>
""", unsafe_allow_html=True)
                return

            st.markdown("""
<div style="background:#F0F4F8;border-left:3px solid #00558F;padding:0.45rem 0.8rem;margin:0.8rem 0;font-family:var(--mono);font-size:0.78rem;color:#00335A;">
  <strong>LIVE UPLOAD MODE:</strong> Face detection (MTCNN with Haar fallback) will crop a 320×320 region before XceptionNet inference.
</div>
""", unsafe_allow_html=True)

    # Empty state
    if not image_path:
        st.markdown("""
<div style="background:#F9F7F2;border:1px dashed #C8BFB0;padding:2rem;text-align:center;border-radius:2px;margin:1rem 0;">
  <p style="font-family:var(--serif);font-size:1.1rem;margin-bottom:0.4rem;color:var(--ink);">Awaiting Image Input</p>
  <p style="font-family:var(--sans);font-size:0.85rem;color:var(--ink-muted);margin:0;">
    Select a held-out sample above or upload a JPG, JPEG, PNG, or WEBP image for CADET XceptionNet analysis.
  </p>
</div>
""", unsafe_allow_html=True)
        return

    st.markdown('<hr style="margin:.8rem 0 1rem">', unsafe_allow_html=True)

    # ── STEP 2: Processing ───────────────────────────────────────────────────
    st.markdown('<div class="step-num">Step 2</div>', unsafe_allow_html=True)
    st.markdown("### Processing")

    st.markdown("""
<div class="tensor-shape">
  <span class="shape">[1, 3, 299, 299]</span>
  <span class="arrow">→ XceptionNet →</span>
  <span class="shape">feature vector</span>
  <span class="arrow">→ FC 512 →</span>
  <span class="shape">single logit</span>
</div>
""", unsafe_allow_html=True)
    st.markdown('<div style="margin:.6rem 0"></div>', unsafe_allow_html=True)

    # Include content digest in session key for uploads so new uploads with same name don't collide
    upload_sig = ""
    if not is_sample_mode and image_path and os.path.exists(image_path):
        upload_sig = f"_{os.path.getsize(image_path)}"

    run_key = f"img_res_{input_mode}_{image_name}{upload_sig}_{condition_key}_{eps_255}_{with_comparison}"

    if run_key not in st.session_state:
        is_running = st.session_state.get("img_is_running", False)
        btn_disabled = is_running or (not weights_ok)
        if st.button("▶ Run Analysis", type="primary", disabled=btn_disabled, key="img_run_btn"):
            st.session_state["img_is_running"] = True
            try:
                with st.status("Running CADET Image pipeline…", expanded=True) as status_box:
                    # Warm / retrieve cached model inside status indicator on first run
                    _cached_image_model()

                    def _pcb(stage_name: str, ms: float) -> None:
                        st.write(f"✓ **{stage_name.replace('_', ' ').title()}** — {_fmt_ms(ms)}")

                    sample_id_arg = selected_sample_obj["sample_id"] if selected_sample_obj else None
                    res = image_inference.analyze_image(
                        image_path,
                        condition=condition_key,
                        epsilon_255=int(eps_255),
                        skip_face_crop=is_sample_mode,
                        sample_id=sample_id_arg,
                        with_comparison=with_comparison,
                        progress_cb=_pcb,
                    )
                    res["is_sample_mode"] = is_sample_mode
                    res["sample_ground_truth"] = (
                        selected_sample_obj.get("ground_truth") if selected_sample_obj else None
                    )
                    res["gradcam_panel_path"] = (
                        selected_sample_obj.get("gradcam_panel") if selected_sample_obj else None
                    )
                    res["precomputed_match"] = (
                        selected_sample_obj.get("precomputed", {}).get(
                            f"{condition_key}:{0 if condition_key in ('clean', 'compressed') else int(eps_255)}"
                        )
                        if selected_sample_obj
                        else None
                    )
                    status_box.update(label="CADET Image analysis complete.", state="complete", expanded=False)

                st.session_state[run_key] = res
                st.session_state["img_is_running"] = False
                st.rerun()
            except Exception as ex:
                _log_image_error("Image analysis", ex)
                st.session_state["img_is_running"] = False
                st.markdown(f"""
<div style="background:#FDE8E8;border-left:3px solid #D32F2F;padding:1rem;margin:0.8rem 0;font-family:var(--sans);font-size:0.9rem;color:#721C24;border-radius:2px;">
  <strong>Image analysis could not be completed</strong>
  <p style="margin:0.4rem 0;font-size:0.82rem;">Reason: {html.escape(str(ex))}</p>
  <p style="margin:0.4rem 0 0 0;font-size:0.75rem;color:#999;font-family:var(--mono);">Full trace logged to error.log</p>
</div>
""", unsafe_allow_html=True)
                return
            finally:
                if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                    try:
                        os.remove(temp_file_to_clean)
                    except Exception:
                        pass
        else:
            # Clean up temporary upload file even before Run Analysis is clicked
            if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                try:
                    os.remove(temp_file_to_clean)
                except Exception:
                    pass
            return
    else:
        if temp_file_to_clean and os.path.exists(temp_file_to_clean):
            try:
                os.remove(temp_file_to_clean)
            except Exception:
                pass

    res = st.session_state[run_key]
    ev = res["evidence"]
    cond_info = res["condition"]

    # Stage timings expander
    with st.expander(f"Stage timings (total: {_fmt_ms(res['total_ms'])})", expanded=False):
        rows_html = "".join(
            f"<tr><td style='font-family:var(--mono)'>{html.escape(str(s['name']).replace('_', ' ').title())}</td>"
            f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_ms(float(s['ms'])))}</td></tr>"
            for s in res["stages"]
        )
        st.markdown(
            f"<table><thead><tr><th>Stage</th><th style='text-align:right'>Time</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table>",
            unsafe_allow_html=True,
        )

    # Image metadata metrics (matching Video tab's 4-metric layout)
    meta_img = ev["video_meta"]
    det_label_map = {
        "mtcnn": "MTCNN",
        "haar_fallback": "Haar (fallback)",
        "haar_cascade": "Haar cascade",
        "center_fallback": "Center fallback",
        "pre_cropped_test_sample": "Pre-cropped",
    }
    det_short = det_label_map.get(ev["detector_used"], str(ev["detector_used"]))

    m_cols = st.columns(4)
    with m_cols[0]:
        st.metric("Resolution", f"{meta_img['width']} × {meta_img['height']}")
    with m_cols[1]:
        st.metric("Crop Size", f"{meta_img['crop_size']} × {meta_img['crop_size']}")
    with m_cols[2]:
        st.metric("Model Input", f"{meta_img['input_size']} × {meta_img['input_size']}")
    with m_cols[3]:
        st.metric("Detector", det_short)

    if ev["used_fallback_crop"]:
        st.markdown("""
<div style="background:#FFF3CD;border-left:3px solid #856404;padding:0.6rem 0.8rem;margin:0.6rem 0;font-family:var(--sans);font-size:0.85rem;color:#856404;">
  <strong>Fallback Cropping Notice:</strong> Neither MTCNN nor Haar cascade detected a face box in this upload.
  The original notebook's centered-square crop fallback was applied.
</div>
""", unsafe_allow_html=True)
    elif ev["skip_face_crop"]:
        st.caption("ℹ Held-out test sample is already face-cropped (320 × 320) from `image_dataset_v1`; no second crop applied.")
    else:
        st.caption(f"ℹ Face detection selected the primary (largest) face box via {det_short} as specified in the evaluation protocol.")

    # Detected face bounding box expander (matching Video tab)
    crop_rect = ev.get("crop_rect") or [0, 0, meta_img["width"], meta_img["height"]]
    with st.expander("Detected face bounding box", expanded=False):
        if ev["skip_face_crop"]:
            exp_cap = f"Pre-cropped test face [x0={crop_rect[0]}, y0={crop_rect[1]}, x1={crop_rect[2]}, y1={crop_rect[3]}] (margin 1.3×)"
        elif ev["used_fallback_crop"]:
            exp_cap = f"Centered square fallback [x0={crop_rect[0]}, y0={crop_rect[1]}, x1={crop_rect[2]}, y1={crop_rect[3]}] (no face detected)"
        else:
            exp_cap = f"{det_short} detection [x0={crop_rect[0]}, y0={crop_rect[1]}, x1={crop_rect[2]}, y1={crop_rect[3]}] (margin 1.3×)"
        st.image(ev["face_box_rgb"], caption=exp_cap, width=280)

    # Input inspection: Original | Detected Face Region | Processed Model Input
    st.markdown('<p class="label-sc" style="margin-top:.8rem">Input inspection pipeline</p>', unsafe_allow_html=True)
    p_cols = st.columns(3)
    with p_cols[0]:
        st.image(ev["original_rgb"], caption=f"Original ({meta_img['width']}×{meta_img['height']})", use_container_width=True)
    with p_cols[1]:
        box_cap = (
            "Pre-cropped 320×320 test face"
            if ev["skip_face_crop"]
            else ("Central square fallback (no face detected)" if ev["used_fallback_crop"] else f"Detected face ({det_short}, margin 1.3×)")
        )
        st.image(ev["face_box_rgb"], caption=box_cap, use_container_width=True)
    with p_cols[2]:
        st.image(ev["model_input_rgb"], caption="Processed Model Input (299×299)", use_container_width=True)

    st.markdown('<hr style="margin:.8rem 0 1rem">', unsafe_allow_html=True)

    # ── STEP 3: Prediction ───────────────────────────────────────────────────
    st.markdown('<div class="step-num">Step 3</div>', unsafe_allow_html=True)
    st.markdown("### Prediction")

    # Result mode & ground-truth badges
    if res.get("is_sample_mode") and res.get("sample_ground_truth"):
        gt = str(res["sample_ground_truth"]).lower()
        gt_col = "#3D6B4F" if gt == "real" else "#C45A00"
        st.markdown(
            f"<span style='display:inline-block;padding:2px 8px;margin-right:6px;margin-bottom:0.5rem;"
            f"border:1px solid {gt_col};background:{gt_col}15;color:{gt_col};font-family:var(--mono);font-size:0.75rem;font-weight:700;border-radius:2px;'>"
            f"GROUND TRUTH: {gt.upper()} (Held-out Test)</span>"
            f"<span style='display:inline-block;padding:2px 8px;margin-bottom:0.5rem;background:#F0F4F8;color:#00335A;font-family:var(--mono);font-size:0.75rem;border-radius:2px;'>"
            f"LIVE INFERENCE ON PRE-CROPPED SAMPLE</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span style='display:inline-block;padding:2px 8px;margin-bottom:0.5rem;background:#F0F4F8;color:#00335A;font-family:var(--mono);font-size:0.75rem;border-radius:2px;'>"
            "LIVE INFERENCE RESULT</span>",
            unsafe_allow_html=True,
        )

    _render_image_verdict(
        res["verdict"],
        res["verdict_label"],
        res["prob_fake"],
        res["prob_real"],
        res["threshold"],
        ev["used_fallback_crop"],
    )
    _render_image_gauge(res["prob_fake"], res["threshold"], res["verdict"])

    # Metrics row 1
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Fake Probability", f"{res['prob_fake']:.4f}")
    with m2:
        st.metric("Real Probability", f"{res['prob_real']:.4f}")
    with m3:
        st.metric("Raw Logit", f"{res['raw_logit']:+.4f}")
    with m4:
        st.metric("Inference Time", _fmt_ms(res["total_ms"]))

    # Technical calibration & condition details table
    cond_name = cond_info["name"]
    applied_eps = cond_info["epsilon_255"]
    csm_p = cond_info.get("csm_params")
    csm_str = (
        f"JPEG quality={csm_p['jpeg_quality']}, downscale={csm_p['downscale']:.3f}×, "
        f"blur={'Yes' if csm_p['blur'] else 'No'} (k={csm_p['blur_kernel_size']})"
        if csm_p
        else "None"
    )
    eps_str = f"{applied_eps}/255 (label_source='pred')" if cond_name in ("adversarial", "car") else "0 (clean)"

    pre_row = ""
    if res.get("precomputed_match"):
        pm = res["precomputed_match"]
        pre_row = (
            f"<tr><td>Notebook CSV Parity (<code>test_predictions.csv</code>)</td>"
            f"<td style='font-family:var(--mono)'>P(fake) = {pm['prob_fake']:.6f} ({pm['pred_label_name'].upper()})</td></tr>"
        )

    st.markdown(f"""
<table>
  <thead><tr><th>Parameter</th><th>Value</th></tr></thead>
  <tbody>
    <tr><td>Model Variant</td><td style="font-family:var(--mono)">CADET ({html.escape(res['model']['architecture'])}) · {html.escape(res['model']['run_id'])}</td></tr>
    <tr><td>Decision Threshold (EER, val_selected on {html.escape(res['model']['threshold_reference'])})</td><td style="font-family:var(--mono)">{res['threshold']:.6f}</td></tr>
    <tr><td>Temperature Scaling (T)</td><td style="font-family:var(--mono)">{res['temperature']:.6f}</td></tr>
    <tr><td>Inference Condition</td><td style="font-family:var(--mono)">{html.escape(_condition_display_name(cond_name, applied_eps))}</td></tr>
    <tr><td>Applied FGSM Epsilon</td><td style="font-family:var(--mono)">{html.escape(eps_str)}</td></tr>
    <tr><td>Applied CSM Parameters</td><td style="font-family:var(--mono)">{html.escape(csm_str)}</td></tr>
    {pre_row}
  </tbody>
</table>
""", unsafe_allow_html=True)

    st.markdown('<hr style="margin:.8rem 0 1rem">', unsafe_allow_html=True)

    # ── STEP 4: Explainability ───────────────────────────────────────────────
    st.markdown('<div class="step-num">Step 4</div>', unsafe_allow_html=True)
    st.markdown("### Explainability — Grad-CAM")

    st.caption(
        f"Grad-CAM hooks the final `Conv2d` layer in XceptionNet using the fake-class score (`logit`). "
        "Note: Grad-CAM highlights spatial regions driving model attribution and does not establish definitive proof of manipulation."
    )

    ex = res["explain"]
    g_cols = st.columns(4)
    with g_cols[0]:
        st.image(ev["original_rgb"], caption="1. Original image", use_container_width=True)
    with g_cols[1]:
        st.image(ev["cropped_rgb"], caption="2. Processed face (320×320)", use_container_width=True)
    with g_cols[2]:
        st.image(ex["heatmap_rgb"], caption="3. Grad-CAM heatmap", use_container_width=True)
    with g_cols[3]:
        st.image(ex["overlay_rgb"], caption="4. Grad-CAM overlay", use_container_width=True)

    # 4-condition Grad-CAM comparison grid (live)
    comp_panels = ex.get("comparison_panels")
    if comp_panels:
        st.markdown('<p class="label-sc" style="margin-top:1rem">4-Condition Grad-CAM Comparison (Same Image · Single CADET Checkpoint)</p>', unsafe_allow_html=True)
        c_cols = st.columns(len(comp_panels))
        for idx, panel in enumerate(comp_panels):
            with c_cols[idx]:
                st.image(
                    panel["overlay_rgb"],
                    caption=f"{panel['title']}\nP(fake)={panel['prob_fake']:.3f} ({panel['verdict_label']})",
                    use_container_width=True,
                )

    # Pre-exported Kaggle Grad-CAM comparison panel for held-out test sample if present
    if res.get("gradcam_panel_path"):
        panel_file = _ROOT / res["gradcam_panel_path"]
        if panel_file.is_file():
            with st.expander("Exported Kaggle 4-condition Grad-CAM panel (ε = 4/255)", expanded=False):
                st.image(str(panel_file), caption=f"Pre-exported CADET_Test_v3 Grad-CAM panel: {panel_file.name}", use_container_width=True)
