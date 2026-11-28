"""Frame quality filters for video preprocessing."""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Phone camera + heavy JPEG/WebM compression often scores low Laplacian variance.
BLUR_THRESHOLD = float(os.getenv("BLUR_THRESHOLD", "12.0"))


def laplacian_variance(frame: np.ndarray) -> float:
    """Compute Laplacian variance as a blur metric. Higher = sharper."""
    if frame is None or frame.size == 0:
        return 0.0
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# Capture-quality gate uses a fixed longest-side scale so tall iPhone portrait
# JPEGs (e.g. 1280x2276) are not falsely rejected vs 720p / VGA streams.
# QUALITY_MIN_BLUR stays the same; only the measured scale is stabilized.
_QUALITY_BLUR_LONG_SIDE = int(os.getenv("QUALITY_BLUR_LONG_SIDE", "720"))


def downscale_long_side(
    frame: np.ndarray,
    max_long: int,
) -> np.ndarray:
    """Downscale so the longest side is at most max_long (no upscale)."""
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    long = max(h, w)
    if long <= 0 or long <= max_long:
        return frame
    scale = float(max_long) / float(long)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


def laplacian_variance_normalized(
    frame: np.ndarray,
    target_long: int | None = None,
) -> float:
    """Laplacian variance after resizing longest side to a fixed length."""
    if frame is None or frame.size == 0:
        return 0.0
    target = int(target_long or _QUALITY_BLUR_LONG_SIDE)
    frame = downscale_long_side(frame, target) if max(frame.shape[:2]) != target else frame
    # Match prior behavior: also upscale tiny frames to the target long side.
    h, w = frame.shape[:2]
    long = max(h, w)
    if long > 0 and long < target:
        scale = target / float(long)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return laplacian_variance(frame)


# ----------------------------------------------------------- face ROI metrics
# Quality must be judged on the face, not the whole frame: a sharp background
# can hide a soft face, and a plain wall can sink a sharp face. Haar ships with
# OpenCV (no extra model files); it is only used to locate the ROI.
FACE_ROI_SIZE = int(os.getenv("QUALITY_FACE_ROI_SIZE", "160"))
_FACE_DETECT_LONG = 320
_face_cascade = None


def _get_cascade():
    global _face_cascade
    if _face_cascade is None:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        cascade = cv2.CascadeClassifier(path)
        _face_cascade = cascade if not cascade.empty() else False
    return _face_cascade or None


def detect_face_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest frontal face as (x, y, w, h) in full-frame pixels, or None."""
    if frame is None or frame.size == 0:
        return None
    cascade = _get_cascade()
    if cascade is None:
        return None
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = min(1.0, _FACE_DETECT_LONG / float(max(h, w)))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    # 8% of the short side: arm's-length selfies put the face at ~10-15% of width.
    min_side = max(20, int(min(small.shape[:2]) * 0.08))
    faces = cascade.detectMultiScale(
        cv2.equalizeHist(small), scaleFactor=1.15, minNeighbors=5, minSize=(min_side, min_side)
    )
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    inv = 1.0 / scale
    return int(x * inv), int(y * inv), int(fw * inv), int(fh * inv)


def _center_face_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Fallback ROI where the oval guide puts the face (portrait selfie)."""
    h, w = frame.shape[:2]
    fw, fh = int(w * 0.35), int(h * 0.45)
    return max(0, w // 2 - fw // 2), max(0, int(h * 0.42) - fh // 2), fw, fh


def face_metrics(frame: np.ndarray, box: tuple[int, int, int, int] | None = None) -> dict:
    """Sharpness / lighting measured on the face ROI.

    face_blur: Laplacian variance of the face crop resized to FACE_ROI_SIZE —
      comparable across 480p and 1080p streams and across face distances.
    face_frac: face width / frame width (too small = too far / low detail).
    face_mean / surround_mean / delta: backlight cue from the real face box.
    """
    if frame is None or frame.size == 0:
        return {"face_found": False, "face_blur": 0.0, "face_frac": 0.0,
                "face_mean": 0.0, "surround_mean": 0.0, "delta": 0.0}
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = box is not None
    if box is None:
        box = detect_face_box(frame)
        found = box is not None
    if box is None:
        box = _center_face_box(frame)
    x, y, fw, fh = box
    H, W = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + fw), min(H, y + fh)
    face = gray[y0:y1, x0:x1]
    if face.size == 0:
        face = gray
    roi = cv2.resize(
        face,
        (FACE_ROI_SIZE, FACE_ROI_SIZE),
        interpolation=cv2.INTER_AREA if face.shape[0] > FACE_ROI_SIZE else cv2.INTER_CUBIC,
    )
    face_blur = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    face_mean = float(np.mean(face))
    # Surround: a band around the face box (not the whole frame), so a bright
    # window behind the head counts but a white shirt far below does not.
    pad_x, pad_y = int(fw * 0.6), int(fh * 0.4)
    sx0, sy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    sx1, sy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    ring = gray[sy0:sy1, sx0:sx1].astype(np.float64)
    ring_mask = np.ones(ring.shape, dtype=bool)
    ring_mask[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0] = False
    surround = float(ring[ring_mask].mean()) if ring_mask.any() else face_mean
    return {
        "face_found": found,
        "face_blur": face_blur,
        "face_frac": float(fw) / float(W) if W else 0.0,
        "face_mean": face_mean,
        "surround_mean": surround,
        "delta": surround - face_mean,
    }


def is_frame_sharp(frame: np.ndarray) -> bool:
    return laplacian_variance(frame) >= BLUR_THRESHOLD


def filter_sharp_frames(
    frames: list[np.ndarray],
    min_keep: int = 30,
    top_fraction: float = 0.5,
) -> list[np.ndarray]:
    """Keep only sharp frames for spatial/temporal models.

    Strategy:
      1. Prefer frames above BLUR_THRESHOLD.
      2. Also keep the sharpest top_fraction of the clip (relative quality).
      3. Intersection if large enough; else absolute-threshold set; else top-N.
    Never feed the blurriest frames into UAD / 3D-CNN when better ones exist.
    """
    if not frames:
        return []

    scored = [(laplacian_variance(f), i) for i, f in enumerate(frames)]
    scored.sort(key=lambda x: x[0], reverse=True)

    abs_idx = {i for v, i in scored if v >= BLUR_THRESHOLD}
    top_n = max(min_keep, int(len(scored) * top_fraction))
    rel_idx = {i for _, i in scored[:top_n]}

    chosen_idx = abs_idx & rel_idx
    if len(chosen_idx) < min_keep:
        chosen_idx = abs_idx if len(abs_idx) >= min_keep else rel_idx

    if not chosen_idx:
        keep_n = min(len(scored), max(min_keep, 30))
        chosen_idx = {i for _, i in scored[:keep_n]}
        best = scored[0][0] if scored else 0.0
        logger.warning(
            "No frames above blur threshold %.1f (best=%.2f); using top %d frames",
            BLUR_THRESHOLD,
            best,
            len(chosen_idx),
        )

    ordered = [frames[i] for i in sorted(chosen_idx)]
    worst_kept = min(laplacian_variance(frames[i]) for i in chosen_idx)
    print(
        f"[QUALITY] frames={len(frames)} kept={len(ordered)} "
        f"blur_thr={BLUR_THRESHOLD} best={scored[0][0]:.1f} worst_kept={worst_kept:.1f}",
        flush=True,
    )
    return ordered


QUALITY_BACKLIGHT_ENABLED = os.getenv(
    "QUALITY_BACKLIGHT_ENABLED", "true"
).strip().lower() in ("1", "true", "yes", "on")
QUALITY_FACE_MAX_BRIGHTNESS_FOR_BACKLIGHT = float(
    os.getenv("QUALITY_FACE_MAX_BRIGHTNESS_FOR_BACKLIGHT", "95")
)
QUALITY_BACKLIGHT_DELTA = float(os.getenv("QUALITY_BACKLIGHT_DELTA", "45"))
# Blur gate uses only the sharpest K frames (not a wide median that soft
# JPEG frames can drag down). Threshold QUALITY_MIN_BLUR stays firm.
QUALITY_BLUR_TOP_K = max(1, int(os.getenv("QUALITY_BLUR_TOP_K", "4")))


def _mean_brightness(frame: np.ndarray) -> float:
    if frame is None or frame.size == 0:
        return 0.0
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def face_surround_brightness(frame: np.ndarray) -> dict[str, float]:
    """Center face-ish ROI vs surrounding ring (proxy for backlight/silhouette).

    Returns face_mean, surround_mean, delta (surround - face). Higher delta with
    a dark face strongly indicates light behind the subject.
    """
    if frame is None or frame.size == 0:
        return {"face_mean": 0.0, "surround_mean": 0.0, "delta": 0.0}
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        m = float(np.mean(gray))
        return {"face_mean": m, "surround_mean": m, "delta": 0.0}

    # Portrait selfie: face roughly mid-upper center.
    fw, fh = int(w * 0.35), int(h * 0.45)
    cx, cy = w // 2, int(h * 0.42)
    x0 = max(0, cx - fw // 2)
    y0 = max(0, cy - fh // 2)
    x1 = min(w, x0 + fw)
    y1 = min(h, y0 + fh)
    face = gray[y0:y1, x0:x1]
    if face.size == 0:
        m = float(np.mean(gray))
        return {"face_mean": m, "surround_mean": m, "delta": 0.0}

    mask = np.ones((h, w), dtype=np.uint8)
    # Expand ring: ignore far corners a bit by cropping outer 8%
    m = int(min(h, w) * 0.08)
    if m > 0:
        mask[:m, :] = 0
        mask[-m:, :] = 0
        mask[:, :m] = 0
        mask[:, -m:] = 0
    mask[y0:y1, x0:x1] = 0

    surround_vals = gray[mask == 1]
    face_mean = float(np.mean(face))
    surround_mean = float(np.mean(surround_vals)) if surround_vals.size else face_mean
    return {
        "face_mean": face_mean,
        "surround_mean": surround_mean,
        "delta": surround_mean - face_mean,
    }


def is_backlit(
    frame: np.ndarray,
    *,
    face_max: float | None = None,
    delta_min: float | None = None,
) -> bool:
    face_max = (
        QUALITY_FACE_MAX_BRIGHTNESS_FOR_BACKLIGHT if face_max is None else float(face_max)
    )
    delta_min = QUALITY_BACKLIGHT_DELTA if delta_min is None else float(delta_min)
    metrics = face_surround_brightness(frame)
    return metrics["face_mean"] <= face_max and metrics["delta"] >= delta_min


def _spatial_rank_key(frame: np.ndarray) -> tuple[float, float]:
    """Higher is better: sharpness first, then low backlight delta / brighter face."""
    sharp = laplacian_variance(frame)
    metrics = face_surround_brightness(frame)
    lighting = metrics["face_mean"] - max(0.0, metrics["delta"])
    return (sharp, lighting)


def select_spatial_samples(frames: list[np.ndarray], max_samples: int = 10) -> list[np.ndarray]:
    """Sample sharp frames biased to high quality and better face lighting."""
    sharp = filter_sharp_frames(frames, min_keep=max(max_samples, 20))
    if not sharp:
        return []
    if len(sharp) <= max_samples:
        return sharp
    ranked = sorted(sharp, key=_spatial_rank_key, reverse=True)
    pool = ranked[: max(max_samples * 2, len(ranked) // 2)]
    step = max(1, len(pool) // max_samples)
    return pool[::step][:max_samples]


def get_best_quality_frame(frames: list[np.ndarray]) -> np.ndarray | None:
    """Return the sharpest frame."""
    if not frames:
        return None
    return max(frames, key=laplacian_variance)


def _assess_capture_quality_legacy(
    frames: list[np.ndarray],
    *,
    min_blur: float | None = None,
    min_brightness: float = 40.0,
    max_brightness: float = 220.0,
    sample_n: int = 12,
    blur_top_k: int | None = None,
) -> dict:
    """Strict capture-quality gate before treating a PAD fail as definitive.

    Poor blur/lighting should surface as CAPTURE_QUALITY (retry), not as a
    reason to bypass spatial checks.

    Blur is judged on the sharpest top-K frames only (median of that elite
    set). Soft mid-clip JPEGs no longer drag a wide median under the bar when
    clear faces exist. If even the sharpest K are soft, still fail.
    Lighting/backlight still use a broader sharp sample for stability.
    Scores are resolution-normalized (fixed longest side).
    """
    min_blur = BLUR_THRESHOLD if min_blur is None else float(min_blur)
    top_k = QUALITY_BLUR_TOP_K if blur_top_k is None else max(1, int(blur_top_k))
    if not frames:
        return {
            "adequate": False,
            "median_blur": 0.0,
            "topk_median_blur": 0.0,
            "mean_brightness": 0.0,
            "mean_face_brightness": 0.0,
            "mean_backlight_delta": 0.0,
            "frames_checked": 0,
            "blur_top_k": top_k,
            "reasons": ["NO_FRAMES"],
        }

    scored = [
        (laplacian_variance_normalized(f), _mean_brightness(f), f) for f in frames
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    keep_n = max(4, min(sample_n, len(scored)))
    # Prefer the sharpest half of the clip, capped at sample_n (lighting sample).
    keep_n = max(keep_n, min(sample_n, max(4, len(scored) // 2)))
    keep_n = min(keep_n, sample_n, len(scored))
    top = scored[:keep_n]
    blurs = [v for v, _, _ in top]
    brights = [b for _, b, _ in top]
    lighting = [face_surround_brightness(f) for _, _, f in top]
    face_means = [m["face_mean"] for m in lighting]
    deltas = [m["delta"] for m in lighting]
    median_blur = float(np.median(blurs))
    mean_brightness = float(np.mean(brights))
    mean_face = float(np.mean(face_means))
    mean_delta = float(np.mean(deltas))
    backlit_frac = float(np.mean([1.0 if is_backlit(f) else 0.0 for _, _, f in top]))
    best_blur = float(scored[0][0])

    # Elite blur set: sharpest K only.
    k = min(top_k, len(scored))
    topk_blurs = [v for v, _, _ in scored[:k]]
    topk_median_blur = float(np.median(topk_blurs))
    topk_min_blur = float(min(topk_blurs))
    topk_pass = sum(1 for v in topk_blurs if v >= min_blur)

    reasons: list[str] = []
    # Pass when the sharpest-K median clears the firm threshold.
    if topk_median_blur < min_blur:
        reasons.append("BLUR_TOO_LOW")
    if mean_brightness < min_brightness:
        reasons.append("TOO_DARK")
    if mean_brightness > max_brightness:
        reasons.append("TOO_BRIGHT")
    # Majority of sharp frames look like silhouette / strong backlight → retry.
    if (
        QUALITY_BACKLIGHT_ENABLED
        and backlit_frac >= 0.5
        and mean_face <= QUALITY_FACE_MAX_BRIGHTNESS_FOR_BACKLIGHT
        and mean_delta >= QUALITY_BACKLIGHT_DELTA
    ):
        reasons.append("BACKLIGHT")

    adequate = not reasons
    print(
        f"[QUALITY-GATE] adequate={adequate} topk_median={topk_median_blur:.1f} "
        f"topk_min={topk_min_blur:.1f} topk_pass={topk_pass}/{k} "
        f"(min={min_blur} top_k={k}) best={best_blur:.1f} "
        f"wide_median={median_blur:.1f} light_n={keep_n}/{len(frames)} "
        f"norm_long={_QUALITY_BLUR_LONG_SIDE} "
        f"brightness={mean_brightness:.1f} [{min_brightness},{max_brightness}] "
        f"face={mean_face:.1f} backlight_delta={mean_delta:.1f} "
        f"backlit_frac={backlit_frac:.2f} reasons={reasons}",
        flush=True,
    )
    return {
        "adequate": adequate,
        "median_blur": median_blur,
        "topk_median_blur": topk_median_blur,
        "topk_min_blur": topk_min_blur,
        "topk_pass_count": topk_pass,
        "best_blur": best_blur,
        "mean_brightness": mean_brightness,
        "mean_face_brightness": mean_face,
        "mean_backlight_delta": mean_delta,
        "backlit_fraction": backlit_frac,
        "frames_checked": keep_n,
        "blur_top_k": k,
        "reasons": reasons,
    }


# ------------------------------------------------------- face-ROI quality gate
# Thresholds calibrated with scripts/calibrate_quality_gate.py on 586 stored
# sessions (2026-11-25): every real session that cleared liveness had
# face_blur_topk >= ~118 (p5); 68% of sessions the legacy full-frame gate
# rejected as BLUR_TOO_LOW were >= 70 on the face ROI (false rejects).
QUALITY_METRIC = os.getenv("QUALITY_METRIC", "face").strip().lower()
QUALITY_FACE_MIN_BLUR = float(os.getenv("QUALITY_FACE_MIN_BLUR", "70"))
QUALITY_FACE_SOFT_FLOOR = float(os.getenv("QUALITY_FACE_SOFT_FLOOR", "45"))
QUALITY_FACE_MIN_BRIGHTNESS = float(os.getenv("QUALITY_FACE_MIN_BRIGHTNESS", "50"))
QUALITY_FACE_MAX_BRIGHTNESS = float(os.getenv("QUALITY_FACE_MAX_BRIGHTNESS", "225"))
QUALITY_FACE_BACKLIGHT_MAX = float(os.getenv("QUALITY_FACE_BACKLIGHT_MAX", "85"))
QUALITY_FACE_BACKLIGHT_DELTA = float(os.getenv("QUALITY_FACE_BACKLIGHT_DELTA", "50"))
QUALITY_FACE_SAMPLE_N = int(os.getenv("QUALITY_FACE_SAMPLE_N", "12"))


def assess_face_quality(frames: list[np.ndarray], *, top_k: int | None = None) -> dict:
    """Quality gate on the detected face ROI.

    blur_band: "ok" (>= QUALITY_FACE_MIN_BLUR), "soft" (between soft floor and
    min — continue to PAD, approve only if every PAD modality clears), or
    "fail". All per-session metrics are returned so they can be logged on
    every session and the thresholds re-calibrated later.
    """
    k_req = QUALITY_BLUR_TOP_K if top_k is None else max(1, int(top_k))
    if not frames:
        return {"adequate": False, "reasons": ["NO_FRAMES"], "blur_band": "fail",
                "metric": "face", "frames_checked": 0}
    step = max(1, len(frames) // QUALITY_FACE_SAMPLE_N)
    sample = frames[::step][:QUALITY_FACE_SAMPLE_N]
    fm = [face_metrics(f) for f in sample]
    blurs = sorted((m["face_blur"] for m in fm), reverse=True)
    k = min(k_req, len(blurs))
    topk = float(np.median(blurs[:k]))
    found = [m for m in fm if m["face_found"]]
    light = found or fm  # Haar misses some faces; centre ROI is the fallback
    face_mean = float(np.mean([m["face_mean"] for m in light]))
    delta = float(np.mean([m["delta"] for m in light]))
    backlit_frac = float(np.mean([
        1.0 if (m["face_mean"] < QUALITY_FACE_BACKLIGHT_MAX and m["delta"] > QUALITY_FACE_BACKLIGHT_DELTA) else 0.0
        for m in light
    ]))

    if topk >= QUALITY_FACE_MIN_BLUR:
        band = "ok"
    elif topk >= QUALITY_FACE_SOFT_FLOOR:
        band = "soft"
    else:
        band = "fail"

    reasons: list[str] = []
    if band != "ok":
        reasons.append("BLUR_TOO_LOW")
    if face_mean < QUALITY_FACE_MIN_BRIGHTNESS:
        reasons.append("TOO_DARK")
    if face_mean > QUALITY_FACE_MAX_BRIGHTNESS:
        reasons.append("TOO_BRIGHT")
    if QUALITY_BACKLIGHT_ENABLED and backlit_frac >= 0.5:
        reasons.append("BACKLIGHT")

    info = {
        "metric": "face",
        "adequate": not reasons,
        "reasons": reasons,
        "blur_band": band,
        "topk_median_blur": round(topk, 2),
        "best_blur": round(blurs[0], 2),
        "blur_top_k": k,
        "min_blur": QUALITY_FACE_MIN_BLUR,
        "soft_floor": QUALITY_FACE_SOFT_FLOOR,
        "face_found_frac": round(len(found) / len(fm), 3),
        "face_frac": round(float(np.median([m["face_frac"] for m in light])), 3),
        "mean_face_brightness": round(face_mean, 2),
        "mean_backlight_delta": round(delta, 2),
        "backlit_fraction": round(backlit_frac, 3),
        "mean_brightness": round(float(np.mean([_mean_brightness(f) for f in sample])), 2),
        "frames_checked": len(sample),
    }
    print(f"[QUALITY-GATE] {info}", flush=True)
    return info


def assess_capture_quality(frames: list[np.ndarray], **kwargs) -> dict:
    """Dispatch to the face-ROI gate (default) or the legacy full-frame gate."""
    if QUALITY_METRIC == "legacy":
        kwargs.setdefault("min_blur", float(os.getenv("QUALITY_MIN_BLUR", "55")))
        kwargs.setdefault("min_brightness", float(os.getenv("QUALITY_MIN_BRIGHTNESS", "40")))
        kwargs.setdefault("max_brightness", float(os.getenv("QUALITY_MAX_BRIGHTNESS", "220")))
        info = _assess_capture_quality_legacy(frames, **kwargs)
        info["metric"] = "legacy"
        info["blur_band"] = "ok" if "BLUR_TOO_LOW" not in info.get("reasons", []) else (
            "soft" if float(info.get("topk_median_blur") or 0) >= float(os.getenv("QUALITY_BLUR_SOFT_FLOOR", "35")) else "fail"
        )
        return info
    return assess_face_quality(frames, top_k=kwargs.get("blur_top_k"))
