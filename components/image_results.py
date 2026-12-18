"""
components/image_results.py — CADET-AR Image Results tab.
Reads REAL evaluation artifacts from CADET_Test_v3 in models_image/results/
for the final CADET checkpoint only. Never hardcodes or fabricates numbers.
"""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

_ROOT = Path(__file__).parent.parent
_IMAGE_RESULTS_DIR = _ROOT / "models_image" / "results"
_FIGURES_DIR = _IMAGE_RESULTS_DIR / "figures"
_GRADCAM_DIR = _FIGURES_DIR / "gradcam"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"<[^>]+>", "", str(value)).strip()


@st.cache_data(ttl=3600)
def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=3600)
def _load_csv(path: Path) -> list[dict[str, str]] | None:
    if not path.is_file():
        return None
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return [{clean_text(k): clean_text(v) for k, v in row.items()} for row in csv.DictReader(f)]
    except Exception:
        return None


def _fmt_pct(val: Any) -> str:
    try:
        return f"{float(clean_text(val)):.2%}"
    except (ValueError, TypeError):
        return "not available"


def _fmt_4(val: Any) -> str:
    try:
        return f"{float(clean_text(val)):.4f}"
    except (ValueError, TypeError):
        return "not available"


def _fmt_eps(val: Any) -> str:
    s = clean_text(val)
    try:
        v = int(float(s))
        return "0" if v == 0 else f"{v}/255"
    except (ValueError, TypeError):
        return s or "n/a"


def _cond_badge(cond: str) -> str:
    labels = {
        "clean": "Clean",
        "compressed": "CSM-only",
        "adversarial": "FGSM-only",
        "car": "CAR (FGSM→CSM)",
    }
    return labels.get(cond.lower(), cond)


def render() -> None:
    if not _IMAGE_RESULTS_DIR.exists() or not any(_IMAGE_RESULTS_DIR.iterdir()):
        st.warning("Image results directory `models_image/results/` is missing or empty.")
        return

    summary = _load_json(_IMAGE_RESULTS_DIR / "test_summary.json")
    table_12_json = _load_json(_IMAGE_RESULTS_DIR / "test_table_12rows.json")
    table_12_csv = _load_csv(_IMAGE_RESULTS_DIR / "test_table_12rows.csv")
    metrics_json = _load_json(_IMAGE_RESULTS_DIR / "test_metrics_by_condition.json")
    metrics_csv = _load_csv(_IMAGE_RESULTS_DIR / "test_metrics_by_condition.csv")

    table_12 = table_12_json if isinstance(table_12_json, list) else table_12_csv
    metrics_rows = metrics_json if isinstance(metrics_json, list) else metrics_csv

    if summary:
        st.caption(
            f"Evaluation outputs from `{summary.get('notebook_version', 'CADET Image Testing v3')}` · "
            f"Model variant: `{summary.get('model_variant', 'cadet')}` (`{summary.get('model_run_id', '')}`) · "
            f"Test samples: `{(summary.get('test_records_summary', {}).get('real', 0) + summary.get('test_records_summary', {}).get('fake', 0)):,}` · "
            f"`T = {float(summary.get('temperature', 1.0)):.4f}`, `threshold = {float(summary.get('val_selected_threshold', 0.5)):.4f}`."
        )
    else:
        st.warning("`test_summary.json` not found in `models_image/results/`.")

    # ── 1. Clean Test Metrics ────────────────────────────────────────────────
    st.markdown("### 1. Clean test performance (ε = 0, no CSM)")
    clean_row = None
    if metrics_rows:
        clean_row = next((r for r in metrics_rows if clean_text(r.get("condition")).lower() == "clean"), None)

    if clean_row:
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Accuracy", _fmt_pct(clean_row.get("accuracy")))
        with c2:
            st.metric("Precision", _fmt_pct(clean_row.get("precision")))
        with c3:
            st.metric("Recall (TPR)", _fmt_pct(clean_row.get("recall_tpr")))
        with c4:
            st.metric("F1-score", _fmt_4(clean_row.get("f1")))
        with c5:
            st.metric("ROC-AUC", _fmt_4(clean_row.get("roc_auc")))
    else:
        st.warning("Clean test condition row missing from `test_metrics_by_condition`.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 2 & 3. Accuracy & ROC-AUC vs FGSM Epsilon ────────────────────────────
    st.markdown("### 2 & 3. Accuracy and ROC-AUC vs. FGSM epsilon")
    if table_12:
        try:
            import pandas as pd
            import altair as alt

            df = pd.DataFrame(table_12)
            df["epsilon_255"] = pd.to_numeric(df["epsilon_255"], errors="coerce")
            df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
            df["roc_auc"] = pd.to_numeric(df["roc_auc"], errors="coerce")
            df["compression_bool"] = df["compression"].astype(str).str.lower() == "true"
            df["Regime"] = df["compression_bool"].map({
                False: "No CSM (Clean / FGSM-only)",
                True: "With CSM (CSM-only / CAR)",
            })
            df = df.dropna(subset=["epsilon_255"]).sort_values(["compression_bool", "epsilon_255"])

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Accuracy vs. FGSM ε (/255)**")
                chart_acc = alt.Chart(df).mark_line(point=True).encode(
                    x=alt.X("epsilon_255:Q", title="FGSM ε (/255)"),
                    y=alt.Y("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0.5, 1.0])),
                    color=alt.Color("Regime:N", scale=alt.Scale(
                        domain=["No CSM (Clean / FGSM-only)", "With CSM (CSM-only / CAR)"],
                        range=["#3D6B4F", "#C45A00"],
                    )),
                    tooltip=["epsilon_255", "condition", "Regime", alt.Tooltip("accuracy:Q", format=".4f")],
                ).properties(height=270)
                st.altair_chart(chart_acc, use_container_width=True)

            with ch2:
                st.markdown("**ROC-AUC vs. FGSM ε (/255)**")
                chart_auc = alt.Chart(df).mark_line(point=True).encode(
                    x=alt.X("epsilon_255:Q", title="FGSM ε (/255)"),
                    y=alt.Y("roc_auc:Q", title="ROC-AUC", scale=alt.Scale(domain=[0.5, 1.0])),
                    color=alt.Color("Regime:N", scale=alt.Scale(
                        domain=["No CSM (Clean / FGSM-only)", "With CSM (CSM-only / CAR)"],
                        range=["#3D6B4F", "#C45A00"],
                    )),
                    tooltip=["epsilon_255", "condition", "Regime", alt.Tooltip("roc_auc:Q", format=".4f")],
                ).properties(height=270)
                st.altair_chart(chart_auc, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render Altair plots: {exc}")
    else:
        st.warning("`test_table_12rows` artifact missing.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 4. Comparison: CADET without CSM vs CADET with CSM ───────────────────
    st.markdown("### 4. CADET without CSM vs. CADET with CSM")
    if table_12:
        by_key = {
            (str(r.get("compression")).lower() == "true", int(float(clean_text(r.get("epsilon_255"))))): r
            for r in table_12
        }
        eps_values = sorted({int(float(clean_text(r.get("epsilon_255")))) for r in table_12})
        thead = (
            "<table><thead><tr>"
            "<th style='text-align:right'>Epsilon</th>"
            "<th style='text-align:right'>No-CSM Acc</th>"
            "<th style='text-align:right'>With-CSM Acc</th>"
            "<th style='text-align:right'>Acc Δ (CSM − No-CSM)</th>"
            "<th style='text-align:right'>No-CSM AUC</th>"
            "<th style='text-align:right'>With-CSM AUC</th>"
            "<th style='text-align:right'>AUC Δ</th>"
            "</tr></thead><tbody>"
        )
        tbody = ""
        for eps in eps_values:
            r_no = by_key.get((False, eps))
            r_yes = by_key.get((True, eps))
            acc_no = float(r_no["accuracy"]) if r_no and r_no.get("accuracy") is not None else None
            acc_yes = float(r_yes["accuracy"]) if r_yes and r_yes.get("accuracy") is not None else None
            auc_no = float(r_no["roc_auc"]) if r_no and r_no.get("roc_auc") is not None else None
            auc_yes = float(r_yes["roc_auc"]) if r_yes and r_yes.get("roc_auc") is not None else None
            d_acc = f"{(acc_yes - acc_no):+.2%}" if (acc_no is not None and acc_yes is not None) else "not available"
            d_auc = f"{(auc_yes - auc_no):+.4f}" if (auc_no is not None and auc_yes is not None) else "not available"
            tbody += (
                f"<tr>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_eps(eps))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(acc_no))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(acc_yes))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(d_acc)}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_4(auc_no))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_4(auc_yes))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(d_auc)}</td>"
                f"</tr>"
            )
        st.markdown(thead + tbody + "</tbody></table>", unsafe_allow_html=True)
    else:
        st.warning("Cannot build No-CSM vs With-CSM table without `test_table_12rows`.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 5. Complete 12-Row Robustness Table ──────────────────────────────────
    st.markdown("### 5. Complete 12-row robustness evaluation table")
    if table_12:
        thead = (
            "<table><thead><tr>"
            "<th style='text-align:right'>Epsilon</th>"
            "<th>CSM</th>"
            "<th>FGSM</th>"
            "<th>Condition</th>"
            "<th style='text-align:right'>Accuracy</th>"
            "<th style='text-align:right'>Precision</th>"
            "<th style='text-align:right'>Recall (TPR)</th>"
            "<th style='text-align:right'>F1-score</th>"
            "<th style='text-align:right'>ROC-AUC</th>"
            "</tr></thead><tbody>"
        )
        tbody = ""
        for r in table_12:
            comp_str = "Yes" if str(r.get("compression")).lower() == "true" else "No"
            adv_str = "Yes" if str(r.get("adversarial")).lower() == "true" else "No"
            tbody += (
                f"<tr>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_eps(r.get('epsilon_255')))}</td>"
                f"<td style='font-family:var(--mono)'>{comp_str}</td>"
                f"<td style='font-family:var(--mono)'>{adv_str}</td>"
                f"<td>{html.escape(_cond_badge(clean_text(r.get('condition'))))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(r.get('accuracy')))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(r.get('precision')))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(r.get('recall_tpr')))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_4(r.get('f1')))}</td>"
                f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_4(r.get('roc_auc')))}</td>"
                f"</tr>"
            )
        st.markdown(thead + tbody + "</tbody></table>", unsafe_allow_html=True)
    else:
        st.warning("12-row evaluation table not available.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 6. Confusion Matrices for Clean, CSM, FGSM (ε=4/255), CAR (ε=4/255) ──
    st.markdown("### 6. Confusion matrices — Clean, CSM, FGSM (ε = 4/255), CAR (ε = 4/255)")
    if metrics_rows:
        target_specs = [
            ("clean", 0, "Clean (ε = 0)"),
            ("compressed", 0, "CSM-only (ε = 0)"),
            ("adversarial", 4, "FGSM-only (ε = 4/255)"),
            ("car", 4, "CAR: FGSM→CSM (ε = 4/255)"),
        ]
        thead = (
            "<table><thead><tr>"
            "<th>Condition</th>"
            "<th style='text-align:right'>TN (Real→Real)</th>"
            "<th style='text-align:right'>FP (Real→Fake)</th>"
            "<th style='text-align:right'>FN (Fake→Real)</th>"
            "<th style='text-align:right'>TP (Fake→Fake)</th>"
            "<th style='text-align:right'>Specificity (TNR)</th>"
            "<th style='text-align:right'>Recall (TPR)</th>"
            "</tr></thead><tbody>"
        )
        tbody = ""
        for cname, ceps, clabel in target_specs:
            row = next(
                (r for r in metrics_rows if clean_text(r.get("condition")).lower() == cname and int(float(clean_text(r.get("epsilon_255")))) == ceps),
                None,
            )
            if row:
                tbody += (
                    f"<tr>"
                    f"<td>{html.escape(clabel)}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{int(float(row['tn'])):,}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{int(float(row['fp'])):,}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{int(float(row['fn'])):,}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{int(float(row['tp'])):,}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(row.get('specificity')))}</td>"
                    f"<td style='font-family:var(--mono);text-align:right'>{html.escape(_fmt_pct(row.get('recall_tpr')))}</td>"
                    f"</tr>"
                )
        st.markdown(thead + tbody + "</tbody></table>", unsafe_allow_html=True)

    cm_fig = _FIGURES_DIR / "03_confusion_matrices_4cond_eps4.png"
    if cm_fig.is_file():
        st.markdown('<div style="margin:.5rem 0"></div>', unsafe_allow_html=True)
        st.image(str(cm_fig), caption="Figure 3: 4-condition Confusion Matrix grid (Clean, FGSM ε=4/255, CSM-only, CAR ε=4/255)", use_container_width=True)
    else:
        st.warning("Confusion matrix figure `03_confusion_matrices_4cond_eps4.png` not available.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 7 & 8. Exported Compression, FGSM, and Training Visualizations ───────
    st.markdown("### 7 & 8. Exported compression, multi-epsilon FGSM & training visualizations")
    vis_specs = [
        ("01_clean_vs_csm_comparison.png", "Visualization 1: Clean vs. CSM Comparison (Original, Compressed, 5× Abs Diff)"),
        ("04_csm_accuracy_rocauc_vs_epsilon.png", "Visualization 4: CSM-Enabled Accuracy & ROC-AUC vs. Epsilon"),
        ("02_fgsm_across_epsilons.png", "Visualization 2: Predicted-Label FGSM Perturbations Across Epsilons (15× Abs Diff)"),
        ("image_cadet_82a4b8328654_20261210_0903_training_curves.png", "CADET Image Training v5 Curves (Train vs. Val Loss, Accuracy @0.5, ROC-AUC)"),
    ]
    for fname, caption in vis_specs:
        fpath = _FIGURES_DIR / fname
        if fpath.is_file():
            st.image(str(fpath), caption=caption, use_container_width=True)
            st.markdown('<div style="margin:.6rem 0"></div>', unsafe_allow_html=True)
        else:
            st.warning(f"Visualization `{fname}` not available in `models_image/results/figures/`.")

    st.markdown('<hr style="margin:.8rem 0 1.2rem">', unsafe_allow_html=True)

    # ── 9. Four-Condition Grad-CAM Panels ────────────────────────────────────
    st.markdown("### 9. Four-condition Grad-CAM panels (CADET_Test_v3)")
    if _GRADCAM_DIR.is_dir():
        g_files = sorted(_GRADCAM_DIR.glob("*.png"))
        if g_files:
            for gf in g_files:
                st.image(str(gf), caption=gf.name, use_container_width=True)
                st.markdown('<div style="margin:.5rem 0"></div>', unsafe_allow_html=True)
        else:
            st.warning("No Grad-CAM panel PNGs found in `models_image/results/figures/gradcam/`.")
    else:
        st.warning("Grad-CAM figures directory not available.")
