"""
image_inference.py — CADET-AR Image inference module.
Implements the CADET SpatialDeepfakeDetector (legacy_xception), FaceCropper,
FGSM perturbation, Compression Simulation Module (CSM), and Grad-CAM explainability
matching notebooks:
  - image_dataset_v1 (image-dataset.ipynb)
  - CADET_v5 (image-train.ipynb)
  - CADET_Test_v3 (image-test.ipynb)

No Streamlit imports in this file.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torch import Tensor, nn
from torchvision import transforms

try:
    from facenet_pytorch import MTCNN
    HAS_MTCNN = True
except ImportError:
    MTCNN = None
    HAS_MTCNN = False

# ── Paths & Config ───────────────────────────────────────────────────────────

_ROOT = Path(__file__).parent
_MODELS_IMAGE_DIR = _ROOT / "models_image"
_DEPLOY_CONFIG_PATH = _MODELS_IMAGE_DIR / "deploy_config.json"
_TRAINING_INFO_PATH = _MODELS_IMAGE_DIR / "image_cadet_82a4b8328654_20261210_0903_training_info.json"
_DATASET_INFO_PATH = _MODELS_IMAGE_DIR / "dataset_info.json"
_TEST_SUMMARY_PATH = _MODELS_IMAGE_DIR / "results" / "test_summary.json"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_CONDITIONS = ("clean", "compressed", "adversarial", "car")
EPSILON_GRID_255 = (0, 1, 2, 4, 8, 16)
CLASS_TO_LABEL = {"real": 0, "fake": 1}
LABEL_TO_NAME = {0: "real", 1: "fake"}

if hasattr(os, "cpu_count") and os.cpu_count():
    torch.set_num_threads(os.cpu_count())

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Compression Simulation Module defaults from CADET_v5 / CADET_Test_v3
CSM_DEFAULTS = {
    "enabled": True,
    "jpeg_quality_range": (30, 70),
    "downscale_range": (0.7, 1.0),
    "blur_probability": 0.3,
    "blur_kernel_size": 3,
}

DEFAULT_SEED = 42


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_image_deploy_config() -> dict[str, Any]:
    """Load deploy_config.json from models_image/ without hardcoding thresholds."""
    if not _DEPLOY_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Image deploy configuration not found: {_DEPLOY_CONFIG_PATH}"
        )
    cfg = json.loads(_DEPLOY_CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("modality") != "image":
        raise ValueError(f"Expected modality='image' in {_DEPLOY_CONFIG_PATH}, got {cfg.get('modality')!r}")
    if cfg.get("variant") != "cadet":
        raise ValueError(f"Expected variant='cadet' in {_DEPLOY_CONFIG_PATH}, got {cfg.get('variant')!r}")
    return cfg


def build_notebook_config(deploy_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct the notebook-compatible config dictionary from deploy_config.json."""
    cfg = deploy_cfg or load_image_deploy_config()
    return {
        "modality": cfg["modality"],
        "seed": DEFAULT_SEED,
        "model": {
            "architecture": cfg["architecture"],
            "backbone_name": cfg["backbone_name"],
            "pretrained_backbone": False,
            "pretrained_weights_path": None,
            "input_size": int(cfg["img_size"]),
            "num_logits": int(cfg["num_logits"]),
            "normalization_mean": tuple(cfg["normalization_mean"]),
            "normalization_std": tuple(cfg["normalization_std"]),
            "options": dict(cfg["head_options"]),
        },
        "compression": dict(CSM_DEFAULTS),
    }


# ── Phase 4: FaceCropper (from image_dataset_v1) ─────────────────────────────

class FaceCropper:
    """Detects the primary face and crops a square region with configurable margin and output size."""

    def __init__(self, *, crop_size: int = 320, margin: float = 1.3, detector: str = "auto") -> None:
        self.crop_size = int(crop_size)
        self.margin = float(margin)
        self.requested_detector = detector
        self._mtcnn = None
        self._haar_cascades: list[cv2.CascadeClassifier] = []
        self.backend = self._init_backend()

    def _init_backend(self) -> str:
        cascade_names = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
        ]
        for fname in cascade_names:
            cascade_path = Path(cv2.data.haarcascades) / fname
            if cascade_path.exists():
                clf = cv2.CascadeClassifier(str(cascade_path))
                if not clf.empty():
                    self._haar_cascades.append(clf)

        use_mtcnn = self.requested_detector == "mtcnn" or (
            self.requested_detector == "auto" and HAS_MTCNN
        )
        if use_mtcnn:
            if not HAS_MTCNN:
                raise ImportError("facenet_pytorch is not installed, cannot use face_detector='mtcnn'.")
            self._mtcnn = MTCNN(keep_all=True, device=DEVICE, post_process=False)
            return f"mtcnn ({DEVICE.type})"

        if not self._haar_cascades:
            raise RuntimeError("No OpenCV Haar cascade files found for fallback face detection.")
        return "haar_cascade"

    def _detect_with_haar(self, rgb_frame: np.ndarray) -> tuple[int, int, int, int] | None:
        if not self._haar_cascades:
            return None
        height, width = rgb_frame.shape[:2]
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        min_face = max(24, int(min(height, width) * 0.10))
        for cascade in self._haar_cascades:
            detections = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(min_face, min_face),
            )
            if len(detections) > 0:
                x, y, w, h = max(detections, key=lambda box: int(box[2]) * int(box[3]))
                return int(x), int(y), int(x + w), int(y + h)
        return None

    def detect_primary_bbox(self, rgb_frame: np.ndarray) -> tuple[tuple[int, int, int, int] | None, str]:
        """Return (largest detected face bbox as (x1, y1, x2, y2) or None, detector_used)."""
        height, width = rgb_frame.shape[:2]
        if height <= 0 or width <= 0:
            return None, "none"

        if self._mtcnn is not None:
            pil_img = Image.fromarray(rgb_frame)
            try:
                boxes, probs = self._mtcnn.detect(pil_img)
            except (RuntimeError, ValueError):
                bbox = self._detect_with_haar(rgb_frame)
                return bbox, ("haar_fallback" if bbox is not None else "center_fallback")
            if boxes is not None and len(boxes) > 0:
                valid_boxes = []
                for box, prob in zip(boxes, probs):
                    if prob is not None and prob >= 0.85:
                        x1, y1, x2, y2 = [float(v) for v in box]
                        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                        valid_boxes.append((area, x1, y1, x2, y2))
                if valid_boxes:
                    _, x1, y1, x2, y2 = max(valid_boxes, key=lambda item: item[0])
                    return (
                        (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                        "mtcnn",
                    )
            # Fall back to Haar cascade if MTCNN did not detect a face above threshold
            bbox = self._detect_with_haar(rgb_frame)
            return bbox, ("haar_fallback" if bbox is not None else "center_fallback")

        bbox = self._detect_with_haar(rgb_frame)
        return bbox, ("haar_cascade" if bbox is not None else "center_fallback")

    def crop_with_bbox(
        self,
        rgb_frame: np.ndarray,
        bbox: tuple[int, int, int, int] | None,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Crop square region around bbox (or centered square fallback) and resize to crop_size."""
        height, width = rgb_frame.shape[:2]
        if bbox is None:
            side = min(height, width)
            cx = width / 2.0
            cy = height / 2.0
        else:
            x1, y1, x2, y2 = bbox
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            side = max(bw, bh) * self.margin

        half = side / 2.0
        left = int(round(cx - half))
        top = int(round(cy - half))
        right = int(round(cx + half))
        bottom = int(round(cy + half))

        pad_left = max(0, -left)
        pad_top = max(0, -top)
        pad_right = max(0, right - width)
        pad_bottom = max(0, bottom - height)

        if any((pad_left, pad_top, pad_right, pad_bottom)):
            padded = cv2.copyMakeBorder(
                rgb_frame,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REFLECT_101,
            )
            crop = padded[top + pad_top : bottom + pad_top, left + pad_left : right + pad_left]
        else:
            crop = rgb_frame[top:bottom, left:right]

        if crop.size == 0:
            crop = rgb_frame

        interp = cv2.INTER_AREA if min(crop.shape[:2]) >= self.crop_size else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (self.crop_size, self.crop_size), interpolation=interp)
        crop_rect = (
            max(0, left),
            max(0, top),
            min(width, right),
            min(height, bottom),
        )
        return resized, crop_rect

    def crop_image(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, bool, tuple[int, int, int, int] | None, tuple[int, int, int, int], str]:
        bbox, detector_used = self.detect_primary_bbox(rgb_frame)
        cropped, crop_rect = self.crop_with_bbox(rgb_frame, bbox)
        return cropped, (bbox is not None), bbox, crop_rect, detector_used


_FACE_CROPPER_CACHE: dict[tuple[int, float, str], FaceCropper] = {}


def get_face_cropper(crop_size: int = 320, margin: float = 1.3, detector: str = "auto") -> FaceCropper:
    key = (int(crop_size), float(margin), str(detector))
    if key not in _FACE_CROPPER_CACHE:
        _FACE_CROPPER_CACHE[key] = FaceCropper(crop_size=key[0], margin=key[1], detector=key[2])
    return _FACE_CROPPER_CACHE[key]


# ── Phase 3: Model Definition & Loading ──────────────────────────────────────

class SpatialDeepfakeDetector(nn.Module):
    """Xception backbone with a 512-unit classification head outputting a single fake logit."""

    def __init__(self, model_config: dict[str, Any], *, initialize_pretrained: bool = False):
        super().__init__()
        pretrained = initialize_pretrained and model_config.get("pretrained_backbone", False)
        local_weights = model_config.get("pretrained_weights_path") if pretrained else None
        self.backbone = timm.create_model(
            model_config["backbone_name"],
            pretrained=pretrained and local_weights is None,
        )
        if local_weights is not None:
            state = torch.load(local_weights, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=True)

        input_features = self.backbone.fc.in_features
        options = model_config["options"]
        hidden_size = options["head_hidden_size"]
        self.backbone.fc = nn.Sequential(
            nn.Linear(input_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(options["head_dropout"]),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.backbone(inputs).squeeze(-1)


def _load_checkpoint_payload(weights_path: Path) -> dict[str, Any]:
    """Load checkpoint payload from a .pth file (or unzipped PyTorch save directory)."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained CADET image weights not found: {weights_path}")

    if weights_path.is_dir():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(weights_path.rglob("*")):
                if p.is_file() and p.name != ".DS_Store":
                    rel = p.relative_to(weights_path).as_posix()
                    zf.writestr(f"archive/{rel}", p.read_bytes())
        buf.seek(0)
        payload = torch.load(buf, map_location="cpu", weights_only=False)
    else:
        payload = torch.load(weights_path, map_location="cpu", weights_only=False)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload
    raise ValueError(f"Unsupported CADET image checkpoint payload at {weights_path}")


def _validate_image_metadata(
    deploy_cfg: dict[str, Any],
    training_info: dict[str, Any],
    dataset_info: dict[str, Any],
    test_summary: dict[str, Any],
) -> None:
    """Validate modality, CADET variant, run ID, and dataset manifest fingerprint compatibility."""
    if deploy_cfg.get("modality") != "image" or deploy_cfg.get("variant") != "cadet":
        raise ValueError("Image deploy_config.json must specify modality='image' and variant='cadet'.")

    if training_info:
        if training_info.get("modality") != "image":
            raise ValueError(f"Checkpoint modality mismatch: {training_info.get('modality')!r}")
        if training_info.get("variant") != "cadet":
            raise ValueError(f"Checkpoint variant mismatch: {training_info.get('variant')!r}")
        c2l = training_info.get("class_to_label")
        if c2l and {str(k): int(v) for k, v in c2l.items()} != CLASS_TO_LABEL:
            raise ValueError(f"Checkpoint class mapping mismatch: {c2l!r}")
        if deploy_cfg.get("run_id") and training_info.get("run_id") != deploy_cfg.get("run_id"):
            raise ValueError(
                f"Run ID mismatch between deploy_config ({deploy_cfg.get('run_id')}) "
                f"and checkpoint training_info ({training_info.get('run_id')})."
            )

    if dataset_info and training_info:
        ds_fp = dataset_info.get("manifest_fingerprint")
        tr_fp = training_info.get("manifest_fingerprint")
        if ds_fp and tr_fp and ds_fp != tr_fp:
            raise ValueError(f"Dataset manifest fingerprint mismatch: {ds_fp} vs {tr_fp}")

    if test_summary and training_info:
        ts_run = test_summary.get("model_run_id")
        tr_run = training_info.get("run_id")
        if ts_run and tr_run and ts_run != tr_run:
            raise ValueError(f"Test summary run ID mismatch: {ts_run} vs {tr_run}")


_IMAGE_MODEL_BUNDLE: dict[str, Any] | None = None


def load_image_model() -> dict[str, Any]:
    """Load, validate, and cache the CADET SpatialDeepfakeDetector + calibration metadata."""
    global _IMAGE_MODEL_BUNDLE
    if _IMAGE_MODEL_BUNDLE is not None:
        return _IMAGE_MODEL_BUNDLE

    deploy_cfg = load_image_deploy_config()
    weights_name = deploy_cfg["checkpoint_file"]
    weights_path = _MODELS_IMAGE_DIR / weights_name
    if not weights_path.exists():
        # Fallback check inside img_results sibling folder if not yet staged
        alt_path = _ROOT.parent / "img_results" / weights_name
        if alt_path.exists():
            weights_path = alt_path

    payload = _load_checkpoint_payload(weights_path)
    ckpt_info = payload.get("training_info") or {}
    file_info = _load_json_if_exists(_TRAINING_INFO_PATH)
    training_info = ckpt_info if ckpt_info else file_info
    dataset_info = _load_json_if_exists(_DATASET_INFO_PATH)
    test_summary = _load_json_if_exists(_TEST_SUMMARY_PATH)

    _validate_image_metadata(deploy_cfg, training_info, dataset_info, test_summary)

    nb_config = build_notebook_config(deploy_cfg)
    model = SpatialDeepfakeDetector(nb_config["model"], initialize_pretrained=False).to(DEVICE)

    state_dict = payload["model_state_dict"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ValueError(
            "Checkpoint state_dict does not exactly match SpatialDeepfakeDetector. "
            f"Missing: {missing[:5]}; Unexpected: {unexpected[:5]}"
        )
    model.eval()

    # Extract temperature and val_selected_threshold directly from checkpoint training_info / deploy_config
    raw_T = training_info.get("temperature", deploy_cfg.get("temperature"))
    raw_thr = training_info.get("val_selected_threshold", deploy_cfg.get("val_selected_threshold"))
    if raw_T is None or raw_thr is None:
        raise ValueError("Missing temperature or val_selected_threshold in checkpoint metadata.")

    temperature = float(raw_T)
    threshold = float(raw_thr)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Invalid temperature: {temperature!r}")
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Invalid val_selected_threshold: {threshold!r}")

    _IMAGE_MODEL_BUNDLE = {
        "model": model,
        "deploy_config": deploy_cfg,
        "training_info": training_info,
        "dataset_info": dataset_info,
        "test_summary": test_summary,
        "notebook_config": nb_config,
        "temperature": temperature,
        "threshold": threshold,
        "threshold_reference": training_info.get("threshold_reference", deploy_cfg.get("threshold_reference", "car")),
        "run_id": training_info.get("run_id", deploy_cfg.get("run_id")),
        "manifest_fingerprint": training_info.get("manifest_fingerprint"),
        "weights_path": str(weights_path),
        "device": str(DEVICE),
    }
    return _IMAGE_MODEL_BUNDLE


def get_image_metadata() -> dict[str, Any]:
    """Return deployment and validation metadata without requiring weights if missing."""
    deploy_cfg = _load_json_if_exists(_DEPLOY_CONFIG_PATH)
    training_info = _load_json_if_exists(_TRAINING_INFO_PATH)
    dataset_info = _load_json_if_exists(_DATASET_INFO_PATH)
    test_summary = _load_json_if_exists(_TEST_SUMMARY_PATH)
    weights_name = deploy_cfg.get("checkpoint_file", "image_cadet_82a4b8328654_20261210_0903_weights.pth")
    weights_path = _MODELS_IMAGE_DIR / weights_name
    return {
        "deploy_config": deploy_cfg,
        "training_info": training_info,
        "dataset_info": dataset_info,
        "test_summary": test_summary,
        "weights_exists": weights_path.exists(),
        "weights_path": str(weights_path),
    }


# ── Phase 5: FGSM & Compression Simulation Module (verbatim from CADET_Test_v3)

def normalization_parameters(
    inputs: Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[Tensor, Tensor]:
    return (
        inputs.new_tensor(mean).view(1, -1, 1, 1),
        inputs.new_tensor(std).view(1, -1, 1, 1),
    )


def fgsm_grad(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor | None = None,
    *,
    use_amp: bool = False,
    label_source: str = "pred",
) -> tuple[Tensor, Tensor]:
    """Compute FP32 input gradients for FGSM without mutating BatchNorm running statistics."""
    if label_source not in {"true", "pred"}:
        raise ValueError("label_source must be 'true' or 'pred'.")
    if label_source == "true" and labels is None:
        raise ValueError("True-label FGSM requires ground-truth labels.")

    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad(), torch.autocast(
            device_type=inputs.device.type, enabled=False
        ):
            attack_inputs = inputs.detach().float().requires_grad_(True)
            logits = model(attack_inputs).float()
            if label_source == "pred":
                targets = (logits.detach() >= 0).to(logits.dtype)
            else:
                targets = labels.to(logits.dtype)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="mean")
            gradients = torch.autograd.grad(loss, attack_inputs)[0]
    finally:
        model.train(was_training)

    if not torch.isfinite(gradients).all():
        raise FloatingPointError("FGSM produced non-finite input gradients.")
    return gradients.detach(), logits.detach()


def apply_fgsm(
    inputs: Tensor,
    gradients: Tensor,
    epsilon: float | Tensor,
    *,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tensor:
    """Apply an L-infinity FGSM step in normalized space and clamp to valid [0, 1] pixel bounds."""
    with torch.no_grad():
        mean_tensor, std_tensor = normalization_parameters(inputs, mean, std)
        pixel_epsilon = torch.as_tensor(epsilon, dtype=inputs.dtype, device=inputs.device)
        if pixel_epsilon.ndim == 1:
            pixel_epsilon = pixel_epsilon.reshape(-1, 1, 1, 1)
        perturbed = inputs + (pixel_epsilon / std_tensor) * gradients.sign()
        lower = -mean_tensor / std_tensor
        upper = (1.0 - mean_tensor) / std_tensor
        return perturbed.clamp(min=lower, max=upper)


def fgsm_attack(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor | None,
    *,
    epsilon: float | Tensor,
    config: dict[str, Any],
    label_source: str = "pred",
    use_amp: bool = False,
) -> Tensor:
    gradients, _ = fgsm_grad(model, inputs, labels, use_amp=use_amp, label_source=label_source)
    model_cfg = config["model"]
    return apply_fgsm(
        inputs,
        gradients,
        epsilon,
        mean=model_cfg["normalization_mean"],
        std=model_cfg["normalization_std"],
    )


@dataclass(frozen=True)
class CompressionSpec:
    """Per-sample Compression Simulation Module (CSM) parameters."""
    jpeg_quality: int
    downscale: float
    blur: bool


def sample_compression_specs(
    sample_ids: Sequence[str],
    *,
    config: dict[str, Any],
    seed: int = DEFAULT_SEED,
) -> list[CompressionSpec]:
    """Deterministically sample CSM parameters per (seed, sample_id) independent of batch order."""
    compression = config["compression"]
    specs: list[CompressionSpec] = []
    for sample_id in sample_ids:
        digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        specs.append(
            CompressionSpec(
                jpeg_quality=rng.randint(*compression["jpeg_quality_range"]),
                downscale=rng.uniform(*compression["downscale_range"]),
                blur=rng.random() < compression["blur_probability"],
            )
        )
    return specs


@torch.no_grad()
def apply_compression(
    inputs: Tensor,
    specs: Sequence[CompressionSpec],
    *,
    config: dict[str, Any],
) -> Tensor:
    """Apply downscale-upscale resampling, optional Gaussian blur, and JPEG re-encoding in pixel space."""
    if inputs.ndim != 4 or len(inputs) != len(specs):
        raise ValueError("Pass one compression specification per image in a BCHW tensor.")
    if not specs:
        return inputs

    model_cfg = config["model"]
    mean, std = normalization_parameters(
        inputs, model_cfg["normalization_mean"], model_cfg["normalization_std"]
    )
    rgb = ((inputs * std + mean).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    rgb = rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy()

    compressed_rgb = []
    kernel = config["compression"]["blur_kernel_size"]
    for image, spec in zip(rgb, specs):
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        reduced_size = (
            max(1, int(width * spec.downscale)),
            max(1, int(height * spec.downscale)),
        )
        reduced = cv2.resize(bgr, reduced_size, interpolation=cv2.INTER_AREA)
        resized = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)
        if spec.blur:
            resized = cv2.GaussianBlur(resized, (kernel, kernel), 0)

        success, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, spec.jpeg_quality])
        if not success:
            raise RuntimeError("CSM JPEG encode failed.")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("CSM JPEG decode failed.")
        compressed_rgb.append(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))

    tensor = torch.from_numpy(np.stack(compressed_rgb)).permute(0, 3, 1, 2)
    tensor = tensor.to(device=inputs.device, dtype=inputs.dtype) / 255.0
    return (tensor - mean) / std


def logits_to_probabilities(logits: Tensor, *, temperature: float = 1.0) -> Tensor:
    """Scale logits in float64 before sigmoid to match CADET_Test_v3 exactly."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and positive, got {temperature!r}.")
    return torch.sigmoid(logits.to(torch.float64) / float(temperature))


def _denormalize_rgb(image_tensor: Tensor, *, config: dict[str, Any]) -> np.ndarray:
    """Un-normalize a CHW tensor to an HWC uint8 RGB array."""
    mean, std = normalization_parameters(
        image_tensor.unsqueeze(0),
        config["model"]["normalization_mean"],
        config["model"]["normalization_std"],
    )
    image = (image_tensor.unsqueeze(0) * std + mean).clamp(0.0, 1.0)
    image = image.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return (image * 255.0).round().astype(np.uint8)


# ── Grad-CAM (from CADET_Test_v3) ────────────────────────────────────────────

def resolve_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Select the final Conv2d layer in the backbone for spatial Grad-CAM attribution."""
    search_root = model.backbone if hasattr(model, "backbone") else model
    conv_layers = [module for module in search_root.modules() if isinstance(module, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("Could not find a Conv2d layer for Grad-CAM.")
    return conv_layers[-1]


def compute_gradcam(
    model: nn.Module,
    input_tensor: Tensor,
    *,
    target_layer: nn.Module,
    class_index: int | None = 1,
) -> np.ndarray:
    """Compute a normalized [0, 1] HxW Grad-CAM map for one CHW input tensor."""
    model.eval()
    activations: list[Tensor] = []
    gradients: list[Tensor] = []

    def forward_hook(_module: nn.Module, _inp: tuple[Tensor, ...], output: Tensor) -> None:
        activations.append(output)

    def backward_hook(_module: nn.Module, _grad_in: tuple[Tensor, ...], grad_out: tuple[Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)
    try:
        x = input_tensor.unsqueeze(0).detach().requires_grad_(True)
        logit = model(x).float().view(-1)[0]
        score = logit if class_index in (None, 1) else -logit
        model.zero_grad(set_to_none=True)
        score.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        act = activations[-1].detach()
        grad = gradients[-1].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=False))[0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()
    finally:
        handle_fwd.remove()
        handle_bwd.remove()
        model.zero_grad(set_to_none=True)


def overlay_gradcam(image_rgb: np.ndarray, cam: np.ndarray, *, alpha: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """Return (heatmap_rgb, blended_overlay_rgb)."""
    heatmap = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]))
    heatmap_u8 = (heatmap * 255.0).round().astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap_rgb + (1.0 - alpha) * image_rgb).clip(0, 255).astype(np.uint8)
    return heatmap_rgb, overlay


# ── Helpers for Input Validation & Transformation ────────────────────────────

def _decode_image_rgb(path: Path) -> np.ndarray:
    """Validate extension and decode image into RGB uint8 numpy array."""
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{suffix}'. Supported formats: JPG, JPEG, PNG, WEBP."
        )
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable image file '{path.name}': {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise ValueError(f"Image dimensions are invalid or too small: {rgb.shape}")
    return rgb


def _draw_face_box(rgb: np.ndarray, bbox: tuple[int, int, int, int] | None, crop_rect: tuple[int, int, int, int], used_fallback: bool) -> np.ndarray:
    vis = rgb.copy()
    h, w = vis.shape[:2]
    thickness = max(2, min(h, w) // 160)
    # Draw padded square crop box in dark/muted tone
    cx0, cy0, cx1, cy1 = crop_rect
    cv2.rectangle(vis, (cx0, cy0), (cx1, cy1), (107, 96, 87), thickness)
    if bbox is not None and not used_fallback:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (196, 90, 0), thickness)
    return vis


def _prepare_model_tensor(cropped_rgb: np.ndarray, config: dict[str, Any]) -> Tensor:
    size = int(config["model"]["input_size"])
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config["model"]["normalization_mean"],
            std=config["model"]["normalization_std"],
        ),
    ])
    pil_crop = Image.fromarray(cropped_rgb)
    return tfm(pil_crop).to(DEVICE)


def _apply_condition_to_tensor(
    model: nn.Module,
    clean_tensor: Tensor,
    *,
    condition: str,
    epsilon_255: int,
    sample_id: str,
    config: dict[str, Any],
) -> tuple[Tensor, dict[str, Any] | None]:
    """Apply Clean, CSM-only, FGSM-only, or CAR (FGSM -> CSM) to a single CHW tensor."""
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}. Choose from {VALID_CONDITIONS}.")
    if condition in ("clean", "compressed") and epsilon_255 != 0:
        epsilon_255 = 0

    x = clean_tensor.unsqueeze(0)
    csm_info: dict[str, Any] | None = None

    # Step 1: Adversarial FGSM
    if condition in ("adversarial", "car") and epsilon_255 > 0:
        x = fgsm_attack(
            model,
            x,
            None,
            epsilon=float(epsilon_255) / 255.0,
            config=config,
            label_source="pred",
            use_amp=False,
        )

    # Step 2: Compression Simulation Module (CSM)
    if condition in ("compressed", "car"):
        specs = sample_compression_specs([sample_id], config=config, seed=DEFAULT_SEED)
        x = apply_compression(x, specs, config=config)
        spec = specs[0]
        csm_info = {
            "jpeg_quality": int(spec.jpeg_quality),
            "downscale": float(spec.downscale),
            "blur": bool(spec.blur),
            "blur_kernel_size": int(config["compression"]["blur_kernel_size"]),
        }

    return x.squeeze(0), csm_info


# ── Main Public Inference API ────────────────────────────────────────────────

def analyze_image(
    path: str,
    *,
    condition: str = "clean",
    epsilon_255: int = 0,
    skip_face_crop: bool = False,
    sample_id: str | None = None,
    with_comparison: bool = False,
    progress_cb=None,
) -> dict:
    """Analyse a still image for deepfake traces using the trained CADET XceptionNet model.

    Args:
        path: Path to JPG, JPEG, PNG, or WEBP image.
        condition: One of 'clean', 'compressed' (CSM-only), 'adversarial' (FGSM-only), 'car' (FGSM+CSM).
        epsilon_255: FGSM epsilon in {0, 1, 2, 4, 8, 16} (divided by 255 in pixel space).
        skip_face_crop: True for already face-cropped held-out test dataset samples.
        sample_id: Manifest sample_id for deterministic CSM parity on held-out test samples.
        with_comparison: If True, also compute Clean, CSM-only, FGSM-only, and CAR panels.
        progress_cb: Optional callback(stage_name, ms).

    Returns:
        Result dict matching the shared CADET-AR schema plus image-specific fields.
    """
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Unsupported condition {condition!r}.")
    if int(epsilon_255) not in EPSILON_GRID_255:
        raise ValueError(f"epsilon_255 must be one of {EPSILON_GRID_255}, got {epsilon_255!r}.")

    img_path = Path(path)
    stages: list[dict[str, float | str]] = []

    def _mark(stage_name: str, start_t: float) -> None:
        ms = (time.time() - start_t) * 1000.0
        stages.append({"name": stage_name, "ms": ms})
        if progress_cb is not None:
            progress_cb(stage_name, ms)

    # 1. Load model & config
    t0 = time.time()
    bundle = load_image_model()
    model = bundle["model"]
    nb_config = bundle["notebook_config"]
    deploy_cfg = bundle["deploy_config"]
    temperature = bundle["temperature"]
    threshold = bundle["threshold"]
    _mark("model_ready", t0)

    # 2. Ingest & decode RGB
    t0 = time.time()
    original_rgb = _decode_image_rgb(img_path)
    img_h, img_w = original_rgb.shape[:2]
    if sample_id is None:
        digest = hashlib.sha256(original_rgb.tobytes()).hexdigest()[:12]
        effective_sample_id = f"upload/{img_path.name}_{digest}"
    else:
        effective_sample_id = sample_id
    _mark("ingest", t0)

    # 3. Face detection & 320x320 crop
    t0 = time.time()
    crop_size = int(deploy_cfg.get("face_crop_size", 320))
    margin = float(deploy_cfg.get("face_margin", 1.3))
    if skip_face_crop:
        if original_rgb.shape[0] != crop_size or original_rgb.shape[1] != crop_size:
            interp = cv2.INTER_AREA if min(original_rgb.shape[:2]) >= crop_size else cv2.INTER_LINEAR
            cropped_rgb = cv2.resize(original_rgb, (crop_size, crop_size), interpolation=interp)
        else:
            cropped_rgb = original_rgb.copy()
        face_detected = True
        used_fallback_crop = False
        bbox = (0, 0, img_w, img_h)
        crop_rect = (0, 0, img_w, img_h)
        detector_used = "pre_cropped_test_sample"
        face_box_rgb = original_rgb.copy()
    else:
        cropper = get_face_cropper(crop_size=crop_size, margin=margin, detector="auto")
        cropped_rgb, face_detected, bbox, crop_rect, detector_used = cropper.crop_image(original_rgb)
        used_fallback_crop = not face_detected
        face_box_rgb = _draw_face_box(original_rgb, bbox, crop_rect, used_fallback_crop)
    _mark("face_detection", t0)

    # 4. Resize to 299x299 & ImageNet normalize + optional FGSM/CSM
    t0 = time.time()
    clean_tensor = _prepare_model_tensor(cropped_rgb, nb_config)
    eval_eps = 0 if condition in ("clean", "compressed") else int(epsilon_255)
    eval_tensor, csm_params = _apply_condition_to_tensor(
        model,
        clean_tensor,
        condition=condition,
        epsilon_255=eval_eps,
        sample_id=effective_sample_id,
        config=nb_config,
    )
    model_input_rgb = _denormalize_rgb(eval_tensor, config=nb_config)
    _mark("preprocess_condition", t0)

    # 5. Forward pass + temperature calibration
    t0 = time.time()
    with torch.no_grad():
        logit_tensor = model(eval_tensor.unsqueeze(0)).float().view(-1)[0]
        raw_logit = float(logit_tensor.item())
        prob_fake = float(logits_to_probabilities(logit_tensor, temperature=temperature).item())
        prob_real = float(1.0 - prob_fake)
    is_fake = prob_fake >= threshold
    verdict = "manipulated" if is_fake else "authentic"
    verdict_label = "FAKE" if is_fake else "REAL"
    _mark("classification", t0)

    # 6. Grad-CAM explainability (fake class score)
    t0 = time.time()
    target_layer = resolve_gradcam_target_layer(model)
    cam_map = compute_gradcam(model, eval_tensor, target_layer=target_layer, class_index=1)
    heatmap_rgb, overlay_rgb = overlay_gradcam(model_input_rgb, cam_map, alpha=0.45)
    _mark("explainability", t0)

    # Optional 4-condition comparison panels (Clean, CSM-only, FGSM-only, CAR)
    comparison_panels: list[dict[str, Any]] | None = None
    if with_comparison:
        t0 = time.time()
        comp_eps = int(epsilon_255) if int(epsilon_255) > 0 else 4
        comp_specs = [
            ("clean", 0, "Clean (ε=0)"),
            ("compressed", 0, "CSM-only (ε=0)"),
            ("adversarial", comp_eps, f"FGSM-only (ε={comp_eps}/255)"),
            ("car", comp_eps, f"CAR: FGSM→CSM (ε={comp_eps}/255)"),
        ]
        comparison_panels = []
        for c_name, c_eps, c_title in comp_specs:
            t_cond, c_csm = _apply_condition_to_tensor(
                model,
                clean_tensor,
                condition=c_name,
                epsilon_255=c_eps,
                sample_id=effective_sample_id,
                config=nb_config,
            )
            with torch.no_grad():
                c_logit = model(t_cond.unsqueeze(0)).float().view(-1)[0]
                c_prob = float(logits_to_probabilities(c_logit, temperature=temperature).item())
            c_cam = compute_gradcam(model, t_cond, target_layer=target_layer, class_index=1)
            c_rgb = _denormalize_rgb(t_cond, config=nb_config)
            c_heat, c_ov = overlay_gradcam(c_rgb, c_cam, alpha=0.45)
            comparison_panels.append({
                "condition": c_name,
                "epsilon_255": c_eps,
                "title": c_title,
                "prob_fake": c_prob,
                "prob_real": 1.0 - c_prob,
                "raw_logit": float(c_logit.item()),
                "verdict_label": "FAKE" if c_prob >= threshold else "REAL",
                "input_rgb": c_rgb,
                "heatmap_rgb": c_heat,
                "overlay_rgb": c_ov,
                "csm_params": c_csm,
            })
        _mark("four_condition_comparison", t0)

    total_ms = sum(float(s["ms"]) for s in stages)

    return {
        "verdict": verdict,
        "verdict_label": verdict_label,
        "probability": prob_fake,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "raw_logit": raw_logit,
        "threshold": threshold,
        "T": temperature,
        "temperature": temperature,
        "stages": stages,
        "total_ms": total_ms,
        "condition": {
            "name": condition,
            "epsilon_255": eval_eps,
            "label_source": "pred" if condition in ("adversarial", "car") and eval_eps > 0 else None,
            "csm_params": csm_params,
            "sample_id": effective_sample_id,
        },
        "evidence": {
            "frames": [cropped_rgb],
            "frame_indices": [0],
            "original_rgb": original_rgb,
            "face_box_rgb": face_box_rgb,
            "cropped_rgb": cropped_rgb,
            "model_input_rgb": model_input_rgb,
            "detected_box": list(bbox) if bbox is not None else None,
            "crop_rect": list(crop_rect),
            "detector_used": detector_used,
            "face_detect_rate": 1.0 if face_detected else 0.0,
            "used_fallback_crop": used_fallback_crop,
            "skip_face_crop": skip_face_crop,
            "video_meta": {
                "width": img_w,
                "height": img_h,
                "crop_size": crop_size,
                "input_size": int(deploy_cfg["img_size"]),
                "file_name": img_path.name,
            },
        },
        "explain": {
            "gradcam": [cam_map],
            "heatmap_rgb": heatmap_rgb,
            "overlay_rgb": overlay_rgb,
            "target_layer": type(target_layer).__name__,
            "comparison_panels": comparison_panels,
        },
        "stress": None,
        "model": {
            "name": "CADET (Image)",
            "variant": deploy_cfg["variant"],
            "architecture": deploy_cfg["backbone_name"],
            "version": bundle["training_info"].get("notebook_version", "CADET Image Training v5"),
            "run_id": bundle["run_id"],
            "threshold_reference": bundle["threshold_reference"],
            "trained_on": "FaceForensics++ C23 · Celeb-DF v2 · 140K Real & Fake Faces",
        },
    }
