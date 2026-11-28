"""Pure liveness decision logic — shared by production and evaluation.

run_verification_pipeline (orchestrator) and scripts/holdout_eval.py both call
these functions, so an offline score is computed exactly the way a live
session is decided. Nothing here does I/O.
"""

from __future__ import annotations

import os
import random


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


SPATIAL_LIVENESS_THRESHOLD = float(os.getenv("SPATIAL_LIVENESS_THRESHOLD", "0.5"))
SPATIAL_MIN_PASS_FRACTION = float(os.getenv("SPATIAL_MIN_PASS_FRACTION", "0.6"))
TEMPORAL_LIVENESS_THRESHOLD = float(os.getenv("TEMPORAL_LIVENESS_THRESHOLD", "0.90"))
# Temporal is OFF by default: on the labeled DB it called 37/39 spoofs live
# (no discrimination). Re-enable only after retraining on 8 fps face-crop
# clips and passing holdout_eval.
REQUIRE_TEMPORAL = _flag("REQUIRE_TEMPORAL", "false")
REQUIRE_SPATIAL = _flag("REQUIRE_SPATIAL", "true")
REQUIRE_SCREEN = _flag("REQUIRE_SCREEN", "true")
LIVENESS_WEIGHT_SPATIAL = float(os.getenv("LIVENESS_WEIGHT_SPATIAL", "0.40"))
# A modality that is not trusted as a gate must not sway the composite either.
LIVENESS_WEIGHT_TEMPORAL = (
    float(os.getenv("LIVENESS_WEIGHT_TEMPORAL", "0.35")) if REQUIRE_TEMPORAL else 0.0
)
LIVENESS_WEIGHT_SCREEN = float(os.getenv("LIVENESS_WEIGHT_SCREEN", "0.25"))
COMPOSITE_LIVENESS_THRESHOLD = float(os.getenv("COMPOSITE_LIVENESS_THRESHOLD", "0.55"))
QUALITY_GATE_ENABLED = _flag("QUALITY_GATE_ENABLED", "true")
QUALITY_BLUR_SOFT_PASS = _flag("QUALITY_BLUR_SOFT_PASS", "true")
SPATIAL_BORDERLINE_LOW = float(os.getenv("SPATIAL_BORDERLINE_LOW", "0.45"))
SPATIAL_BORDERLINE_HIGH = float(os.getenv("SPATIAL_BORDERLINE_HIGH", "0.70"))
SPATIAL_BORDERLINE_PASS_FRAC_LOW = float(os.getenv("SPATIAL_BORDERLINE_PASS_FRAC_LOW", "0.30"))
STEP_UP_MIN_TEMPORAL = float(os.getenv("STEP_UP_MIN_TEMPORAL", "0.85"))
STEP_UP_ENABLED = _flag("STEP_UP_ENABLED", "true")

_CHALLENGE_PROMPTS = {
    "turn_left": "Slowly turn your head left, then face the camera again",
    "turn_right": "Slowly turn your head right, then face the camera again",
    "move_closer_hold": "Move slightly closer and hold still for a few seconds",
}


def pick_challenge() -> dict:
    code = random.SystemRandom().choice(list(_CHALLENGE_PROMPTS))
    return {"code": code, "prompt": _CHALLENGE_PROMPTS[code]}


def gates_snapshot() -> dict:
    """Active configuration, recorded with every result and eval report."""
    return {
        "require_spatial": REQUIRE_SPATIAL,
        "require_temporal": REQUIRE_TEMPORAL,
        "require_screen": REQUIRE_SCREEN,
        "spatial_thr": SPATIAL_LIVENESS_THRESHOLD,
        "spatial_min_pass": SPATIAL_MIN_PASS_FRACTION,
        "temporal_thr": TEMPORAL_LIVENESS_THRESHOLD,
        "screen_thr": float(os.getenv("SCREEN_SPOOF_THRESHOLD", "0.40")),
        "composite_thr": COMPOSITE_LIVENESS_THRESHOLD,
        "weights": [LIVENESS_WEIGHT_SPATIAL, LIVENESS_WEIGHT_TEMPORAL, LIVENESS_WEIGHT_SCREEN],
        "quality_metric": os.getenv("QUALITY_METRIC", "face"),
    }


def quality_gate(quality_info: dict) -> dict:
    """Map quality metrics to: hard fail (retry), soft blur (defer to PAD), or ok."""
    adequate = bool(quality_info.get("adequate", True))
    if not QUALITY_GATE_ENABLED or adequate:
        return {"hard_fail": False, "soft_blur": False, "reason_codes": []}
    reasons = list(quality_info.get("reasons") or [])
    if QUALITY_BLUR_SOFT_PASS and reasons == ["BLUR_TOO_LOW"] and quality_info.get("blur_band") == "soft":
        return {"hard_fail": False, "soft_blur": True, "reason_codes": []}
    return {
        "hard_fail": True,
        "soft_blur": False,
        "reason_codes": ["CAPTURE_QUALITY"] + [f"QUALITY_{r}" for r in reasons],
    }


SPATIAL_MIN_FACE_FRACTION = float(os.getenv("SPATIAL_MIN_FACE_FRACTION", "0.5"))


def spatial_from_scores(scores: list[float], face_detected: list[bool] | None = None) -> dict:
    """Median spoof score + majority vote over sampled frames WITH a face.

    Frames where the GPU found no face were scored on the whole frame, which
    says nothing about liveness (session 589: no face in view, scored 0.997
    live). They are excluded; if too few frames have a face the result is
    face_missing (a retry), never live.
    """
    flags = list(face_detected) if face_detected is not None else [True] * len(scores)
    face_fraction = (sum(flags) / len(flags)) if flags else 0.0
    used = [s for s, f in zip(scores, flags) if f]
    face_missing = bool(scores) and face_fraction < SPATIAL_MIN_FACE_FRACTION
    if not used or face_missing:
        return {"mean_spoof_score": 1.0, "median_spoof_score": 1.0, "mean_spoof_raw": 1.0,
                "is_live": False, "pass_fraction": 0.0,
                "frames_analyzed": len(scores), "scores": list(scores), "face_fraction": face_fraction,
                "face_missing": bool(scores)}
    ordered = sorted(used)
    n = len(ordered)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    pass_fraction = sum(1 for s in used if s < SPATIAL_LIVENESS_THRESHOLD) / n
    return {
        "mean_spoof_score": float(median),  # decision score (median), legacy key name
        "mean_spoof_raw": float(sum(used) / n),
        "median_spoof_score": float(median),
        "pass_fraction": pass_fraction,
        "is_live": median < SPATIAL_LIVENESS_THRESHOLD and pass_fraction >= SPATIAL_MIN_PASS_FRACTION,
        "frames_analyzed": len(scores),
        "scores": list(scores),
        "face_fraction": face_fraction,
        "face_missing": False,
    }


def _spatial_is_borderline(spatial: dict) -> bool:
    spoof = float(spatial.get("mean_spoof_score", 1.0))
    pass_frac = float(spatial.get("pass_fraction", 0.0))
    return (
        SPATIAL_BORDERLINE_LOW <= spoof < SPATIAL_BORDERLINE_HIGH
        or SPATIAL_BORDERLINE_PASS_FRAC_LOW <= pass_frac < SPATIAL_MIN_PASS_FRACTION
    )


def liveness_decision(
    spatial: dict,
    temporal: dict,
    screen: dict,
    *,
    soft_blur: bool = False,
    allow_step_up: bool = True,
) -> dict:
    """Combine PAD modalities into live_ok + liveness reason codes."""
    temporal_score = float(temporal.get("liveness_score", 0.0))
    temporal_live = temporal_score > TEMPORAL_LIVENESS_THRESHOLD
    spatial_live = bool(spatial.get("is_live", False))
    median_spoof = float(spatial.get("mean_spoof_score", 1.0))
    screen_score = float(screen.get("screen_spoof_score", 1.0))
    screen_live = not bool(screen.get("is_screen_replay", True))

    spatial_ok = spatial_live if REQUIRE_SPATIAL else True
    temporal_ok = temporal_live if REQUIRE_TEMPORAL else True
    screen_ok = screen_live if REQUIRE_SCREEN else True

    w_sum = max(1e-6, LIVENESS_WEIGHT_SPATIAL + LIVENESS_WEIGHT_TEMPORAL + LIVENESS_WEIGHT_SCREEN)
    composite = (
        LIVENESS_WEIGHT_SPATIAL * (1.0 - median_spoof)
        + LIVENESS_WEIGHT_TEMPORAL * temporal_score
        + LIVENESS_WEIGHT_SCREEN * max(0.0, 1.0 - screen_score)
    ) / w_sum
    composite_ok = composite >= COMPOSITE_LIVENESS_THRESHOLD

    # Borderline spatial + other modalities clear -> active challenge, never a soft pass.
    temporal_strong = temporal_score >= STEP_UP_MIN_TEMPORAL if REQUIRE_TEMPORAL else True
    step_up = bool(
        STEP_UP_ENABLED
        and allow_step_up
        and REQUIRE_SPATIAL
        and not spatial_ok
        and screen_ok
        and temporal_strong
        and _spatial_is_borderline(spatial)
        and median_spoof < SPATIAL_BORDERLINE_HIGH
    )
    pad_clear = spatial_ok and screen_ok and temporal_ok and not step_up
    live_ok = pad_clear and composite_ok

    face_missing = bool(spatial.get("face_missing"))
    if face_missing:
        step_up = False  # no face is a capture problem, not a borderline PAD score
        pad_clear = False
        live_ok = False

    reasons: list[str] = []
    if step_up:
        reasons.append("STEP_UP_REQUIRED")
    elif not live_ok:
        if face_missing:
            reasons.append("FACE_NOT_DETECTED")
        elif not spatial_ok:
            reasons.append("SPATIAL_NOT_LIVE")
        if not screen_ok:
            reasons.append("SCREEN_REPLAY")
        if not temporal_ok:
            reasons.append("TEMPORAL_NOT_LIVE")
        if pad_clear and not composite_ok:
            reasons.append("COMPOSITE_LIVENESS_LOW")
        if soft_blur and "SPATIAL_NOT_LIVE" not in reasons:
            reasons.append("QUALITY_BLUR_SOFT_HELD")

    return {
        "live_ok": live_ok,
        "step_up": step_up,
        "challenge": pick_challenge() if step_up else None,
        "spatial_ok": spatial_ok,
        "temporal_ok": temporal_ok,
        "screen_ok": screen_ok,
        "spatial_live": spatial_live,
        "temporal_live": temporal_live,
        "composite": composite,
        "composite_ok": composite_ok,
        "screen_score": screen_score,
        "temporal_score": temporal_score,
        "median_spoof": median_spoof,
        "reasons": reasons,
    }
