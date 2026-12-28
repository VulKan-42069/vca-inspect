"""Deterministic tropical field degradations & VCA-Inspect multi-view perturbations.

All degradations are seeded deterministically from `(sample_id, degradation, severity)`
so every VLM architecture and inference backend evaluates identical degraded pixels.
"""

from __future__ import annotations

import hashlib
import math
from typing import Literal

import cv2
import numpy as np
from PIL import Image

DegradationType = Literal["clean", "low_light", "motion_blur", "rain_haze", "occlusion"]
ViewType = Literal["orig", "crop90", "gamma_up", "gamma_down", "mild_blur"]

VCA_VIEWS: tuple[ViewType, ...] = ("orig", "crop90", "gamma_up", "gamma_down", "mild_blur")


def _seed_from_key(sample_id: str, tag: str, severity: int) -> int:
    digest = hashlib.sha256(f"{sample_id}|{tag}|{severity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def apply_field_degradation(
    img: Image.Image,
    sample_id: str,
    degradation: DegradationType,
    severity: int = 0,
) -> Image.Image:
    """Apply reproducible tropical/field visual degradations (severity 1=mild, 2=moderate, 3=severe)."""
    if degradation == "clean" or severity <= 0:
        return img.convert("RGB")

    if severity not in (1, 2, 3):
        raise ValueError(f"severity must be 1, 2, or 3, got {severity}")

    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    rng = np.random.default_rng(_seed_from_key(sample_id, degradation, severity))

    if degradation == "low_light":
        # Non-linear darkening + realistic low-light sensor shot/read noise
        gamma = {1: 1.9, 2: 2.8, 3: 4.0}[severity]
        gain = {1: 0.78, 2: 0.56, 3: 0.36}[severity]
        noise_std = {1: 0.015, 2: 0.032, 3: 0.055}[severity]
        out = np.power(np.clip(arr, 1e-6, 1.0), gamma) * gain
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
        return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8))

    if degradation == "motion_blur":
        # Directional linear motion PSF (dashcam/UAV inspection blur)
        ksize = {1: 7, 2: 15, 3: 25}[severity]
        angle = float(rng.uniform(-35.0, 35.0))
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        s = float(kernel.sum())
        if s > 0:
            kernel /= s
        out = cv2.filter2D(arr, -1, kernel)
        return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8))

    if degradation == "rain_haze":
        # Atmospheric monsoon veiling haze + slanted semi-transparent rain streaks
        haze_alpha = {1: 0.22, 2: 0.42, 3: 0.62}[severity]
        veil_val = float(rng.uniform(0.76, 0.88))
        out = arr * (1.0 - haze_alpha) + veil_val * haze_alpha

        # Render slanted rain streaks on a canvas
        n_streaks = int(({1: 120, 2: 280, 3: 520}[severity]) * (h * w) / (512 * 512))
        n_streaks = max(40, min(n_streaks, 1200))
        streak_layer = np.zeros((h, w), dtype=np.float32)
        angle_rad = math.radians(float(rng.uniform(72.0, 84.0)))
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)
        for _ in range(n_streaks):
            x0 = int(rng.integers(0, w))
            y0 = int(rng.integers(0, h))
            length = int(rng.integers(max(8, h // 32), max(16, h // 12)))
            x1 = int(np.clip(x0 + dx * length, 0, w - 1))
            y1 = int(np.clip(y0 + dy * length, 0, h - 1))
            intensity = float(rng.uniform(0.20, 0.48))
            cv2.line(streak_layer, (x0, y0), (x1, y1), intensity, thickness=1, lineType=cv2.LINE_AA)
        streak_layer = cv2.GaussianBlur(streak_layer, (3, 3), 0.7)
        out = np.clip(out + streak_layer[:, :, None] * (0.45 + 0.15 * severity), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if degradation == "occlusion":
        # Soft organic shadow / lens-smudge elliptical occluders (physically realistic vs. boxy Cutout)
        n_patches = {1: 2, 2: 3, 3: 5}[severity]
        rad_frac = {1: 0.14, 2: 0.20, 3: 0.26}[severity]
        out = arr.copy()
        mask_total = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_patches):
            cx = int(rng.integers(int(w * 0.12), max(int(w * 0.12) + 1, int(w * 0.88))))
            cy = int(rng.integers(int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.88))))
            ax = max(8, int(w * rad_frac * rng.uniform(0.65, 1.25)))
            ay = max(8, int(h * rad_frac * rng.uniform(0.55, 1.15)))
            ang = float(rng.uniform(0.0, 180.0))
            cv2.ellipse(mask_total, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1)
        blur_k = max(9, (min(h, w) // 12) | 1)
        mask_total = np.clip(cv2.GaussianBlur(mask_total, (blur_k, blur_k), blur_k * 0.35), 0.0, 1.0)
        darkness = {1: 0.28, 2: 0.18, 3: 0.10}[severity]
        out = out * (1.0 - mask_total[:, :, None] * (1.0 - darkness))
        return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8))

    raise ValueError(f"Unknown degradation: {degradation}")


def apply_vca_view(img: Image.Image, view_id: ViewType) -> Image.Image:
    """Apply lightweight, label-preserving test-time visual view for VCA-Inspect consistency.

    Note: We deliberately avoid horizontal/vertical flips that could turn a longitudinal
    crack into something ambiguous on rotated frames, and instead use gentle scale,
    exposure, and optical-focus perturbations that preserve civil defect semantics.
    """
    rgb = img.convert("RGB")
    if view_id == "orig":
        return rgb

    w, h = rgb.size
    if view_id == "crop90":
        dx = int(round(w * 0.05))
        dy = int(round(h * 0.05))
        cropped = rgb.crop((dx, dy, max(dx + 16, w - dx), max(dy + 16, h - dy)))
        return cropped.resize((w, h), Image.Resampling.BICUBIC)

    if view_id == "gamma_up":
        lut = [int(round(((i / 255.0) ** 0.80) * 255.0)) for i in range(256)] * 3
        return rgb.point(lut)

    if view_id == "gamma_down":
        lut = [int(round(((i / 255.0) ** 1.25) * 255.0)) for i in range(256)] * 3
        return rgb.point(lut)

    if view_id == "mild_blur":
        arr = np.asarray(rgb, dtype=np.uint8)
        out = cv2.GaussianBlur(arr, (3, 3), 0.85)
        return Image.fromarray(out)

    raise ValueError(f"Unknown view_id: {view_id}")
