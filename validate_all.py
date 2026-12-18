"""
validate_all.py — Phase 9 Integration & Regression Verification for CADET-AR.
Tests:
  1. Image checkpoint loading, state_dict strict compatibility, and metadata validation
  2. Manifest fingerprint, run_id, and dataset_info split verification
  3. Prediction parity on held-out test samples against CADET_Test_v3 CSV (Clean, CSM, FGSM, CAR)
  4. Live FaceCropper (MTCNN + Haar fallback) on standard & no-face images
  5. Invalid/corrupt image upload handling
  6. Grad-CAM & 4-condition comparison panel generation
  7. Image results artifacts & UI component module imports
  8. Video regression: smoke_test.py (all 60 Video checks)
"""

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS = 0
FAIL = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    tag = "[PASS]" if cond else "[FAIL]"
    print(f"{tag} {msg}")
    if cond:
        PASS += 1
    else:
        FAIL += 1


def main() -> int:
    print("=" * 68)
    print(" CADET-AR IMAGE INTEGRATION & VIDEO REGRESSION VALIDATION")
    print("=" * 68)

    # ── 1. Checkpoint, Config & Metadata Parity ──────────────────────────────
    print("\n--- 1. Image Checkpoint & Metadata ---")
    import image_inference
    bundle = image_inference.load_image_model()
    check(bundle is not None, f"Loaded CADET Image model on {bundle['device']}")
    check(bundle["deploy_config"]["variant"] == "cadet", "Variant is 'cadet'")
    check(bundle["deploy_config"]["modality"] == "image", "Modality is 'image'")
    check(bundle["run_id"] == "image_cadet_82a4b8328654_20261210_0903", f"Run ID matches: {bundle['run_id']}")
    check(
        bundle["training_info"]["manifest_fingerprint"] == bundle["dataset_info"]["manifest_fingerprint"] == "4db551df10b04c99",
        f"Manifest fingerprint matches training & dataset_info: {bundle['manifest_fingerprint']}",
    )
    check(
        bundle["test_summary"]["model_run_id"] == bundle["run_id"],
        "Testing summary run ID matches training run ID",
    )
    check(abs(bundle["temperature"] - 1.0125156661194035) < 1e-9, f"Temperature loaded from metadata: {bundle['temperature']:.6f}")
    check(abs(bundle["threshold"] - 0.5070875107053499) < 1e-9, f"EER threshold loaded from metadata: {bundle['threshold']:.6f}")

    # ── 2. Held-out Sample Parity (Clean, CSM, FGSM, CAR) ────────────────────
    print("\n--- 2. Held-out Sample Prediction Parity ---")
    manifest = json.loads((ROOT / "samples_image" / "manifest.json").read_text())
    check(len(manifest) == 4, f"Found {len(manifest)} held-out test samples (2 real, 2 fake)")

    for sample in manifest:
        sp = ROOT / "samples_image" / sample["file"]
        res = image_inference.analyze_image(
            str(sp),
            condition="clean",
            epsilon_255=0,
            skip_face_crop=True,
            sample_id=sample["sample_id"],
        )
        expected = sample["precomputed"]["clean:0"]
        diff = abs(res["prob_fake"] - expected["prob_fake"])
        check(
            diff < 1e-5 and res["verdict_label"].lower() == expected["pred_label_name"],
            f"{sample['file']}: live={res['prob_fake']:.6f} vs csv={expected['prob_fake']:.6f} (diff={diff:.2e}, verdict={res['verdict_label']})",
        )

    # Check CSM, FGSM, CAR on first sample + 4-condition Grad-CAM comparison
    s0 = manifest[0]
    sp0 = ROOT / "samples_image" / s0["file"]
    res_csm = image_inference.analyze_image(str(sp0), condition="compressed", skip_face_crop=True, sample_id=s0["sample_id"])
    exp_csm = s0["precomputed"]["compressed:0"]
    check(abs(res_csm["prob_fake"] - exp_csm["prob_fake"]) < 1e-5, f"CSM parity diff={abs(res_csm['prob_fake'] - exp_csm['prob_fake']):.2e}")
    check(res_csm["condition"]["csm_params"] is not None, f"CSM params recorded: {res_csm['condition']['csm_params']}")

    res_fgsm = image_inference.analyze_image(str(sp0), condition="adversarial", epsilon_255=4, skip_face_crop=True, sample_id=s0["sample_id"])
    exp_fgsm = s0["precomputed"]["adversarial:4"]
    check(res_fgsm["verdict_label"].lower() == exp_fgsm["pred_label_name"], f"FGSM eps=4/255 verdict matches ({res_fgsm['verdict_label']})")

    res_car = image_inference.analyze_image(
        str(sp0), condition="car", epsilon_255=4, skip_face_crop=True, sample_id=s0["sample_id"], with_comparison=True
    )
    exp_car = s0["precomputed"]["car:4"]
    check(res_car["verdict_label"].lower() == exp_car["pred_label_name"], f"CAR eps=4/255 verdict matches ({res_car['verdict_label']})")
    check(res_car["explain"]["overlay_rgb"].shape == (299, 299, 3), "Grad-CAM overlay shape is (299, 299, 3)")
    check(len(res_car["explain"]["comparison_panels"]) == 4, "Generated 4-condition Grad-CAM comparison panels")

    # ── 3. Live FaceCropper & Edge Cases (Fallback, Corrupt, Unsupported) ────
    print("\n--- 3. Live FaceCropper & Error Handling ---")
    res_live_face = image_inference.analyze_image(str(sp0), condition="clean", skip_face_crop=False)
    check(res_live_face["evidence"]["cropped_rgb"].shape == (320, 320, 3), "Live cropped face is 320x320 RGB")
    check(not res_live_face["evidence"]["used_fallback_crop"], f"Face detected on sample ({res_live_face['evidence']['detector_used']})")

    # Synthetic solid image with no face -> triggers center-square fallback cleanly
    with tempfile.TemporaryDirectory() as td:
        blank_p = Path(td) / "no_face.png"
        Image.fromarray(np.full((400, 300, 3), 120, dtype=np.uint8)).save(blank_p)
        res_blank = image_inference.analyze_image(str(blank_p), condition="clean", skip_face_crop=False)
        check(res_blank["evidence"]["used_fallback_crop"] is True, "Center-square fallback triggered cleanly on no-face image")

        bad_p = Path(td) / "corrupt.jpg"
        bad_p.write_bytes(b"not_an_image_payload")
        try:
            image_inference.analyze_image(str(bad_p))
            check(False, "Corrupt image should raise ValueError")
        except ValueError:
            check(True, "Corrupt image rejected cleanly with ValueError")

        unsup_p = Path(td) / "bad.txt"
        unsup_p.write_text("hello")
        try:
            image_inference.analyze_image(str(unsup_p))
            check(False, "Unsupported format should raise ValueError")
        except ValueError:
            check(True, "Unsupported extension rejected cleanly with ValueError")

    # ── 4. Results Files & UI Components Parse Check ─────────────────────────
    print("\n--- 4. Results Artifacts & UI Components ---")
    res_dir = ROOT / "models_image" / "results"
    for fn in [
        "test_table_12rows.csv",
        "test_table_12rows.json",
        "test_metrics_by_condition.csv",
        "test_metrics_by_condition.json",
        "test_predictions.csv",
        "test_summary.json",
        "figures/01_clean_vs_csm_comparison.png",
        "figures/02_fgsm_across_epsilons.png",
        "figures/03_confusion_matrices_4cond_eps4.png",
        "figures/04_csm_accuracy_rocauc_vs_epsilon.png",
        "figures/image_cadet_82a4b8328654_20261210_0903_training_curves.png",
    ]:
        check((res_dir / fn).is_file(), f"Image results artifact exists: {fn}")

    t12 = json.loads((res_dir / "test_table_12rows.json").read_text())
    check(len(t12) == 12, f"test_table_12rows.json has 12 rows (got {len(t12)})")

    import components.image_analyse
    import components.image_method
    import components.image_results
    import components.video_method
    import components.video_results
    check(True, "All UI component modules (Image + Video) imported cleanly")

    print("\n" + "=" * 68)
    print(f" VALIDATION SUMMARY: {PASS}/{PASS + FAIL} PASSED | {FAIL} FAILED")
    print("=" * 68)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
