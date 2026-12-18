# ============================================================
# project_info.py — CADET-AR project identity (single source of truth)
# ============================================================

SITE_NAME = "CADET-AR"
FULL_FORM = "Compression Aware Deepfake Explanation Technology – Adversarially Robust"
PROJECT_TITLE = "Compression Aware Deepfake Explanation Technology – Adversarially Robust (CADET-AR)"
ALT_TITLE = "Explainable Bimodal Deepfake Detection for Image and Video Analysis"
SHOW_ALT_TITLE = False   # if True, the About page also shows ALT_TITLE as "Report title"

TEAM_NUMBER = 8
INSTITUTION = "Amrita School of Engineering, Department of CSE"
GUIDE = "Dr. N Lalithamani, Associate Professor, Department of CSE"

TEAM = [
    {"sno": 1, "reg": "CB.SC.U4CSE23205", "name": "Alana Mariya PC"},
    {"sno": 2, "reg": "CB.SC.U4CSE23320", "name": "Durgam Poojitha"},
    {"sno": 3, "reg": "CB.SC.U4CSE23403", "name": "Akshay Krishna"},
    {"sno": 4, "reg": "CB.SC.U4CSE23423", "name": "Kalyani H Karuvelil"},
    {"sno": 5, "reg": "CB.SC.U4CSE23443", "name": "Sidharth S Nair"},
]

DISCLAIMER = ""

# ── Results directories ───────────────────────────────────────────────────────
# Video model results (existing)
VIDEO_RESULTS_DIR = "models/results"

# Image model results (populated by teammate when image module is ready)
# When this directory exists and contains files, the Image tabs on Method
# and Results pages switch from the coming-soon panel to real content.
IMAGE_RESULTS_DIR = "models_image/results"
IMAGE_MODELS_DIR = "models_image"
IMAGE_SAMPLES_DIR = "samples_image"
IMAGE_CHECKPOINT_FILE = "image_cadet_82a4b8328654_20261210_0903_weights.pth"
IMAGE_RUN_ID = "image_cadet_82a4b8328654_20261210_0903"
