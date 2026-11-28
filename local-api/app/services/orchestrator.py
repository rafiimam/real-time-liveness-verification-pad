"""Concurrent pipeline orchestrator.

Runs injection check, spatial liveness, temporal liveness, screen-replay
heuristics, and face match, then aggregates into a composite decision.
"""

import asyncio
import logging
import os
from datetime import datetime, timezone

import numpy as np

from app.models.schemas import SessionStatus, VerificationResult
from app.services import gpu_client, quality, screen_replay, training_capture, internal_facematch
from app.services.internal_facematch import IDENTITY_REQUIRE_NID_WHEN_AVAILABLE
from app.db.pgvector import (
    get_active_face_match_provider,
    get_reference_image_b64,
    list_faceprints_for_account,
)
from app.db.audit import log_verification
from app.services.facematch import AZURE_MATCH_THRESHOLD, match_faces_routed

logger = logging.getLogger(__name__)

# Thresholds/gates live in decision.py (shared with offline evaluation).
from app.services.decision import (  # noqa: E402
    REQUIRE_SPATIAL,
    REQUIRE_TEMPORAL,
    SPATIAL_LIVENESS_THRESHOLD,
    TEMPORAL_LIVENESS_THRESHOLD,
    gates_snapshot,
    liveness_decision,
    quality_gate,
    spatial_from_scores,
)

IDENTITY_THRESHOLD = 0.85
SKIP_FACE_MATCH = os.getenv("SKIP_FACE_MATCH", "false").strip().lower() in (
    "1", "true", "yes", "on",
)


def _user_message_for_reasons(reason_codes: list[str] | None) -> str | None:
    """Short customer-facing retry copy for SDK / mobile UI."""
    codes = list(reason_codes or [])
    if not codes or codes == ["APPROVED"]:
        return None
    if "STEP_UP_REQUIRED" in codes:
        return "Additional motion check required. Follow the on-screen prompt."
    if "CAPTURE_QUALITY" in codes or any(c.startswith("QUALITY_") for c in codes):
        if any("BACKLIGHT" in c for c in codes):
            return (
                "Face is backlit. Face a light source, fill the oval, hold still, then try again."
            )
        if any("TOO_DARK" in c for c in codes):
            return "Too dark. Move to better light, fill the oval, hold still, then try again."
        if any("TOO_BRIGHT" in c for c in codes):
            return "Too bright. Reduce glare, fill the oval, hold still, then try again."
        return (
            "Image too soft or unclear. Hold still, face the light, fill the oval, then try again."
        )
    if "FACE_NOT_DETECTED" in codes:
        return "Face not found. Hold the phone at eye level and keep your whole face in the oval."
    if "SCREEN_REPLAY" in codes:
        return "Could not verify a live camera. Avoid screens and reflections, then try again."
    if "SPATIAL_NOT_LIVE" in codes or "TEMPORAL_NOT_LIVE" in codes:
        return "Liveness check did not pass. Hold still in good light and try again."
    if "IDENTITY_MISMATCH" in codes:
        return "Face did not match the bank photo on file. Try again in good light."
    if "NO_BANK_REFERENCE" in codes or "FACE_MATCH_UNAVAILABLE" in codes:
        return "Could not verify identity against bank records. Please try again later."
    if "INJECTION_FAILED" in codes:
        return "Capture was incomplete. Keep your face in the oval until verification finishes."
    return "Verification did not pass. Hold still in good light and try again."


def _select_face_match_frame(frames: list[np.ndarray]) -> dict:
    """Pick sharpest frame for face match; always log details to console."""
    max_candidates = max(1, int(os.getenv("FACE_MATCH_MAX_FRAMES", "2")))
    if not frames:
        print("[FACE MATCH] No frames available", flush=True)
        logger.warning("FACE_MATCH: no frames")
        return {
            "frame": None,
            "frame_index": None,
            "blur_score": 0.0,
            "candidate_frames": [],
        }

    scored = [(i, quality.laplacian_variance(f), f) for i, f in enumerate(frames)]
    scored.sort(key=lambda x: x[1], reverse=True)
    best_i, best_blur, best_f = scored[0]
    top = [(i, round(b, 2)) for i, b, _ in scored[:max_candidates]]
    candidates = [f for _, _, f in scored[:max_candidates]]
    print(
        f"[FACE MATCH] candidates top{max_candidates} (index, blur)={top} "
        f"-> selected index={best_i} blur={best_blur:.2f} shape={best_f.shape}",
        flush=True,
    )
    logger.info(
        "FACE_MATCH select index=%s blur=%.2f shape=%s top=%s",
        best_i,
        best_blur,
        best_f.shape,
        top,
    )
    return {
        "frame": best_f,
        "frame_index": best_i,
        "blur_score": float(best_blur),
        "candidate_frames": candidates,
    }


async def _injection_check(
    video_bytes: bytes,
    frames: list[np.ndarray],
    *,
    session_id: str | None = None,
) -> dict:
    live_ws = video_bytes == b"live-ws-stream"
    # Align with live_ws early-finish. Upload path still expects denser clips.
    min_frames = int(os.getenv("MIN_FRAMES", "20")) if live_ws else 30
    max_frames = int(os.getenv("MAX_FRAMES", "120")) if live_ws else 600

    ts_ok = True
    if session_id and live_ws:
        from app.routers.session import timestamps_monotonic

        ts_ok = timestamps_monotonic(session_id)

    checks = {
        "frame_count_valid": min_frames <= len(frames) <= max_frames,
        "consistent_resolution": True,
        "timestamp_monotonic": ts_ok,
        "live_ws": live_ws,
        "frame_count": len(frames),
        "min_frames": min_frames,
        "max_frames": max_frames,
    }

    if frames:
        h, w = frames[0].shape[:2]
        checks["resolution"] = f"{w}x{h}"
        for f in frames[1:]:
            if f.shape[0] != h or f.shape[1] != w:
                checks["consistent_resolution"] = False
                break

    checks["passed"] = all(
        v for k, v in checks.items()
        if k not in ("live_ws", "frame_count", "min_frames", "max_frames", "resolution")
    )
    print(f"[INJECTION] {checks}", flush=True)
    logger.info("INJECTION %s", checks)
    return checks


async def _face_match_against_b64(
    frames: list[np.ndarray],
    reference_b64: str,
    match_meta: dict,
    label: str,
    *,
    account_id: str | None = None,
) -> dict:
    """Match best frame against a specific base64 reference image."""
    best_frame = match_meta.get("frame")
    if best_frame is None:
        print(f"[{label}] FAIL — no usable frame", flush=True)
        return {"is_same_person": False, "confidence_score": 0.0}
    if not reference_b64:
        print(f"[{label}] FAIL — no reference image", flush=True)
        return {"is_same_person": False, "confidence_score": 0.0, "error": "no_reference"}

    print(f"[{label}] calling match APIs frame_index={match_meta.get('frame_index')}", flush=True)
    result = await match_faces_routed(
        best_frame, reference_b64, account_id=account_id
    )
    print(f"[{label}] result={result}", flush=True)
    logger.info("%s result=%s", label, result)
    return result


async def _face_match(frames: list[np.ndarray], account_id: str, match_meta: dict) -> dict:
    if SKIP_FACE_MATCH:
        print(
            f"[FACE MATCH] SKIP_FACE_MATCH=true — not calling APIs "
            f"(selected frame index={match_meta.get('frame_index')} still saved for training)",
            flush=True,
        )
        return {
            "is_same_person": True,
            "confidence_score": 1.0,
            "source": "skipped",
            "frame_index": match_meta.get("frame_index"),
            "blur_score": match_meta.get("blur_score"),
        }

    best_frame = match_meta.get("frame")
    if best_frame is None:
        print("[FACE MATCH] FAIL — no usable frame", flush=True)
        return {"is_same_person": False, "confidence_score": 0.0}

    reference_b64 = await get_reference_image_b64(account_id)
    templates = await list_faceprints_for_account(
        account_id,
        sources=["nid", "cbs_sign"],
        include_reference_image=False,
    )
    if reference_b64 is None and not templates:
        print(f"[FACE MATCH] FAIL — no reference for account={account_id}", flush=True)
        return {"is_same_person": False, "confidence_score": 0.0, "error": "no_reference"}

    print(
        f"[FACE MATCH] calling match APIs account={account_id} "
        f"frame_index={match_meta.get('frame_index')} blur={match_meta.get('blur_score'):.2f} "
        f"templates={len(templates)}",
        flush=True,
    )
    result = await match_faces_routed(
        best_frame, reference_b64, account_id=account_id
    )
    print(f"[FACE MATCH] result={result}", flush=True)
    logger.info("FACE_MATCH result=%s", result)
    result["frame_index"] = match_meta.get("frame_index")
    result["blur_score"] = match_meta.get("blur_score")
    return result


async def _internal_source_matches(
    best_frame: np.ndarray,
    account_id: str,
    *,
    has_nid: bool,
    has_cbs: bool,
    live_frames: list[np.ndarray] | None = None,
    precomputed_emb_lists: list | None = None,
    templates: list | None = None,
) -> tuple[dict, dict, dict]:
    """Template-based NID / CBS / overall matches (single embedding pass)."""
    split = await internal_facematch.match_live_split_by_source(
        best_frame,
        account_id,
        live_frames=live_frames or [best_frame],
        precomputed_emb_lists=precomputed_emb_lists,
        templates=templates,
    )
    nid_r = split["nid"] if has_nid else {"is_same_person": False, "confidence_score": 0.0, "error": "no_nid"}
    cbs_r = split["cbs"] if has_cbs else {"is_same_person": False, "confidence_score": 0.0, "error": "no_cbs"}
    if has_nid and nid_r.get("error") == "no_templates":
        nid_r = {"is_same_person": False, "confidence_score": 0.0, "error": "no_templates"}
    if has_cbs and cbs_r.get("error") == "no_templates":
        cbs_r = {"is_same_person": False, "confidence_score": 0.0, "error": "no_templates"}
    return nid_r, cbs_r, split["overall"]


async def prewarm_pad_checks(frames: list[np.ndarray]) -> dict:
    """Run spatial+temporal+screen early so results can overlap with stream.

    Also precomputes live face embeddings for the sharpest frames so the
    finish path does not wait on a cold GPU after PAD.
    """
    fm_meta = _select_face_match_frame(frames)
    fm_frames = list(fm_meta.get("candidate_frames") or [])
    if not fm_frames and fm_meta.get("frame") is not None:
        fm_frames = [fm_meta["frame"]]

    async def _fm_embs():
        if not fm_frames:
            return []
        return list(
            await asyncio.gather(
                *[internal_facematch._live_embeddings(f) for f in fm_frames]
            )
        )

    spatial, temporal, screen, fm_emb_lists = await asyncio.gather(
        _spatial_liveness(frames),
        _temporal_liveness(frames),
        _screen_replay_check(frames),
        _fm_embs(),
    )
    return {
        "spatial": spatial,
        "temporal": temporal,
        "screen": screen,
        "frame_count": len(frames),
        "fm_meta": fm_meta,
        "fm_emb_lists": fm_emb_lists,
    }


async def _spatial_liveness(frames: list[np.ndarray]) -> dict:
    import time as _time

    t0 = _time.perf_counter()
    sampled = quality.select_spatial_samples(
        frames, max_samples=int(os.getenv("SPATIAL_MAX_SAMPLES", "6"))
    )
    print(
        f"[SPATIAL] input_frames={len(frames)} sampled={len(sampled)} "
        f"threshold={SPATIAL_LIVENESS_THRESHOLD} require={REQUIRE_SPATIAL}",
        flush=True,
    )
    if not sampled:
        print("[SPATIAL] FAIL — no usable quality frames", flush=True)
        return {"mean_spoof_score": 1.0, "is_live": False, "frames_analyzed": 0, "elapsed_ms": 0.0}

    details = list(await asyncio.gather(*[gpu_client.get_spoof_detail(f) for f in sampled]))
    scores = [d["spoof_score"] for d in details]
    faces = [d["face_detected"] for d in details]
    for i, d in enumerate(details):
        print(f"[SPATIAL] sample[{i}] spoof_score={d['spoof_score']:.6f} face={d['face_detected']}", flush=True)

    result = spatial_from_scores(scores, faces)
    result["elapsed_ms"] = round((_time.perf_counter() - t0) * 1000, 1)
    print(
        f"[SPATIAL] mean_spoof={result['mean_spoof_raw']:.6f} "
        f"median_spoof={result['median_spoof_score']:.6f} "
        f"pass_frac={result['pass_fraction']:.2f} is_live={result['is_live']} "
        f"analyzed={len(sampled)} elapsed_ms={result['elapsed_ms']}",
        flush=True,
    )
    logger.info("SPATIAL %s", {k: v for k, v in result.items() if k != "scores"})
    return result


async def _temporal_liveness(frames: list[np.ndarray]) -> dict:
    import time as _time

    t0 = _time.perf_counter()
    sharp_frames = quality.filter_sharp_frames(frames)
    print(
        f"[TEMPORAL] input_frames={len(frames)} sharp={len(sharp_frames)} "
        f"threshold={TEMPORAL_LIVENESS_THRESHOLD} require={REQUIRE_TEMPORAL}",
        flush=True,
    )
    if not sharp_frames:
        print("[TEMPORAL] FAIL — no sharp frames", flush=True)
        return {"liveness_score": 0.0, "is_live": False, "elapsed_ms": 0.0}

    step = max(1, len(sharp_frames) // 60)
    max_temporal = int(os.getenv("TEMPORAL_MAX_FRAMES", "24"))
    sampled = sharp_frames[::step][:max_temporal]
    print(f"[TEMPORAL] sending {len(sampled)} frames to GPU", flush=True)

    result = await gpu_client.get_temporal_liveness(sampled)
    liveness_score = result["liveness_score"]
    is_live = liveness_score > TEMPORAL_LIVENESS_THRESHOLD
    elapsed_ms = round((_time.perf_counter() - t0) * 1000, 1)
    print(
        f"[TEMPORAL] liveness={liveness_score:.6f} is_live={is_live} "
        f"chunks={result.get('chunk_scores')} elapsed_ms={elapsed_ms}",
        flush=True,
    )
    logger.info("TEMPORAL result=%s", result)
    return {
        "liveness_score": liveness_score,
        "is_live": is_live,
        "chunk_scores": result.get("chunk_scores", []),
        "elapsed_ms": elapsed_ms,
    }


async def _screen_replay_check(frames: list[np.ndarray]) -> dict:
    import time as _time

    t0 = _time.perf_counter()
    result = await asyncio.to_thread(screen_replay.analyze_screen_replay, frames)
    result = dict(result)
    result["elapsed_ms"] = round((_time.perf_counter() - t0) * 1000, 1)
    print(
        f"[SCREEN] score={result.get('screen_spoof_score'):.4f} "
        f"is_replay={result.get('is_screen_replay')} "
        f"components={result.get('components')} strong={result.get('strong_cues')} "
        f"elapsed_ms={result['elapsed_ms']}",
        flush=True,
    )
    logger.info("SCREEN %s", result)
    return result


async def _capture_training_safe(**kwargs) -> None:
    try:
        await training_capture.capture_training_session(**kwargs)
    except Exception:
        logger.exception("Training capture failed session=%s", kwargs.get("session_id"))
        print(f"[TRAINING] ERROR capturing session {kwargs.get('session_id')}", flush=True)


async def run_verification_pipeline(
    session_id: str,
    account_id: str,
    frames: list[np.ndarray],
    video_bytes: bytes,
    reference_image: np.ndarray | None = None,
    source: str = "verify",
    nid_photo_b64: str | None = None,
    account_photo_b64: str | None = None,
    customer_name: str | None = None,
    nid_verified: bool = False,
    cbs_faces_detected: int | None = None,
    allow_step_up: bool = True,
    prewarm_pad: dict | None = None,
    timing_extra: dict | None = None,
    purpose: str = "both",
    channel: str | None = None,
) -> VerificationResult:
    """Execute verification layers according to purpose/channel.

    purpose: facematch | liveness | both
    channel: cbs | nid | hris | None (both bank channels when facematch/both)
    """
    import time as _time

    purpose = (purpose or "both").strip().lower()
    if purpose not in ("facematch", "liveness", "both"):
        purpose = "both"
    channel = (channel or "").strip().lower() or None
    if channel not in (None, "cbs", "nid", "hris"):
        channel = None

    need_facematch = purpose in ("facematch", "both")
    need_liveness = purpose in ("liveness", "both")
    use_nid = need_facematch and channel in (None, "nid")
    # HRIS photo is carried on account_photo_b64 and matched via CBS template path
    use_cbs = need_facematch and channel in (None, "cbs", "hris")

    # Drop unused bank refs so identity rules don't require them
    if not use_nid:
        nid_photo_b64 = None
    if not use_cbs:
        account_photo_b64 = None
        cbs_faces_detected = 0 if cbs_faces_detected else cbs_faces_detected

    pipeline_t0 = _time.perf_counter()
    timing: dict = dict(timing_extra or {})
    timing["purpose"] = purpose
    timing["channel"] = channel

    print(
        f"\n########## VERIFY START session={session_id} account={account_id} "
        f"frames={len(frames)} source={source} purpose={purpose} channel={channel} "
        f"step_up_allowed={allow_step_up} ##########",
        flush=True,
    )
    logger.info(
        "VERIFY START session=%s account=%s frames=%s source=%s purpose=%s channel=%s",
        session_id,
        account_id,
        len(frames),
        source,
        purpose,
        channel,
    )

    match_meta = _select_face_match_frame(frames)
    precomputed_fm_embs = None
    if (
        prewarm_pad
        and prewarm_pad.get("fm_emb_lists")
        and prewarm_pad.get("fm_meta")
        and abs(len(frames) - int(prewarm_pad.get("frame_count") or 0))
        <= int(os.getenv("PAD_REUSE_MAX_EXTRA_FRAMES", "24"))
    ):
        # Prefer embeddings computed during PAD prewarm (same sharp frames).
        pwm = prewarm_pad["fm_meta"]
        if pwm.get("frame") is not None:
            match_meta = pwm
            precomputed_fm_embs = prewarm_pad.get("fm_emb_lists")
            timing["facematch_prewarm_reuse"] = True
            print(
                f"[FACE MATCH] reusing prewarm embeddings "
                f"n={len(precomputed_fm_embs or [])} blur={match_meta.get('blur_score')}",
                flush=True,
            )
    if match_meta.get("frame") is not None:
        training_capture.save_face_match_frame(
            session_id,
            match_meta["frame"],
            match_meta["blur_score"],
            match_meta.get("frame_index"),
        )

    capture_trust = "live_ws" if video_bytes == b"live-ws-stream" else "upload"
    if source:
        if "websocket" in source:
            capture_trust = "live_ws"
        elif "upload" in source or "verify" in source:
            capture_trust = "upload"

    # --- Quality gate BEFORE PAD (fail-fast retry) — face-ROI metrics ---
    quality_info = await asyncio.to_thread(quality.assess_capture_quality, frames)
    # Recorded on EVERY session (not only failures) so thresholds can be
    # re-calibrated from real traffic.
    timing["quality"] = quality_info
    timing["gates"] = gates_snapshot()
    qgate = quality_gate(quality_info)
    quality_soft_blur = qgate["soft_blur"]
    if quality_soft_blur:
        print(
            f"[QUALITY] SOFT BLUR — defer to PAD topk={quality_info.get('topk_median_blur')} "
            f"band={quality_info.get('blur_band')}",
            flush=True,
        )
    if qgate["hard_fail"]:
        reason_codes = qgate["reason_codes"]
        print(
            f"[QUALITY] PREFLIGHT FAIL — skipping PAD reasons={reason_codes} "
            f"blur={quality_info.get('topk_median_blur')} "
            f"face_brightness={quality_info.get('mean_face_brightness')}",
            flush=True,
        )
        # Quality fail ≠ PAD fail: leave liveness null so clients show n/a, not "false".
        result = VerificationResult(
            session_id=session_id,
            status=SessionStatus.COMPLETED,
            face_match=None,
            face_match_confidence=None,
            nid_photo_match=None,
            account_photo_match=None,
            nid_verified=nid_verified if nid_photo_b64 else None,
            customer_name=customer_name,
            cbs_faces_detected=cbs_faces_detected,
            liveness=None,
            spatial_liveness_score=None,
            temporal_liveness_score=None,
            screen_spoof_score=None,
            composite_risk_score=0.75,
            is_approved=False,
            reason_codes=reason_codes,
            user_message=_user_message_for_reasons(reason_codes),
            capture_trust=capture_trust,
            challenge=None,
            completed_at=datetime.now(timezone.utc),
            timing={
                **timing,
                "pipeline_ms": round((_time.perf_counter() - pipeline_t0) * 1000, 1),
                "quality_preflight": quality_info,
            },
        )
        result_dict = result.model_dump(mode="json")
        await log_verification(session_id, account_id, result_dict)
        asyncio.create_task(
            _capture_training_safe(
                session_id=session_id,
                account_id=account_id,
                frames=frames,
                reference_image=reference_image,
                face_match_frame=match_meta.get("frame"),
                face_match_meta={
                    "frame_index": match_meta.get("frame_index"),
                    "blur_score": match_meta.get("blur_score"),
                    "quality_preflight": quality_info,
                },
                result=result_dict,
                source=source,
                nid_photo_b64=nid_photo_b64,
                account_photo_b64=account_photo_b64,
            )
        )
        print(
            f"########## VERIFY END session={session_id} approved=False "
            f"(CAPTURE_QUALITY) ##########\n",
            flush=True,
        )
        return result

    pad_reuse = False
    PAD_REUSE_MAX_EXTRA = int(os.getenv("PAD_REUSE_MAX_EXTRA_FRAMES", "24"))
    if (
        prewarm_pad
        and prewarm_pad.get("spatial")
        and prewarm_pad.get("temporal")
        and prewarm_pad.get("screen")
        and abs(len(frames) - int(prewarm_pad.get("frame_count") or 0)) <= PAD_REUSE_MAX_EXTRA
    ):
        pad_reuse = True
        timing["pad_prewarm_reuse"] = True
        print(
            f"[PAD] reusing prewarm frame_count={prewarm_pad.get('frame_count')} "
            f"final={len(frames)}",
            flush=True,
        )

    injection_task = asyncio.create_task(
        _injection_check(video_bytes, frames, session_id=session_id)
    )
    if not need_liveness:
        async def _pad_skip(kind: str):
            if kind == "spatial":
                return {"is_live": True, "mean_spoof_score": 0.0, "elapsed_ms": 0.0, "frames_analyzed": 0}
            if kind == "temporal":
                return {"is_live": True, "liveness_score": 1.0, "elapsed_ms": 0.0}
            return {"is_screen_replay": False, "screen_spoof_score": 0.0, "elapsed_ms": 0.0}

        spatial_task = asyncio.create_task(_pad_skip("spatial"))
        temporal_task = asyncio.create_task(_pad_skip("temporal"))
        screen_task = asyncio.create_task(_pad_skip("screen"))
        timing["pad_skipped"] = True
        print(f"[PAD] skipped purpose={purpose}", flush=True)
    elif pad_reuse:
        async def _ready(val):
            return val

        spatial_task = asyncio.create_task(_ready(prewarm_pad["spatial"]))
        temporal_task = asyncio.create_task(_ready(prewarm_pad["temporal"]))
        screen_task = asyncio.create_task(_ready(prewarm_pad["screen"]))
    else:
        spatial_task = asyncio.create_task(_spatial_liveness(frames))
        temporal_task = asyncio.create_task(_temporal_liveness(frames))
        screen_task = asyncio.create_task(_screen_replay_check(frames))

    # Multi-reference face matching: NID photo + account photo + stored faceprint
    nid_match_result: dict = {"is_same_person": False, "confidence_score": 0.0}
    acct_match_result: dict = {"is_same_person": False, "confidence_score": 0.0}
    provider_used: str | None = None
    active_provider = await get_active_face_match_provider()
    active_code = (active_provider.get("code") or "internal").lower()

    fm_t0 = _time.perf_counter()
    match_elapsed_ms = 0.0
    skip_identity = (not need_facematch) or SKIP_FACE_MATCH
    if skip_identity:
        match_result = {
            "is_same_person": True,
            "confidence_score": 1.0,
            "source": "skipped",
            "frame_index": match_meta.get("frame_index"),
            "blur_score": match_meta.get("blur_score"),
        }
        match_elapsed_ms = 0.0
        print(
            f"[FACE MATCH] skipped purpose={purpose} SKIP_FACE_MATCH={SKIP_FACE_MATCH}",
            flush=True,
        )
        if need_liveness:
            injection_result, spatial_result, temporal_result, screen_result = await asyncio.gather(
                injection_task, spatial_task, temporal_task, screen_task
            )
        else:
            injection_result = await injection_task
            spatial_result = {"is_live": True, "mean_spoof_score": 0.0, "elapsed_ms": 0.0}
            temporal_result = {"is_live": True, "liveness_score": 1.0, "elapsed_ms": 0.0}
            screen_result = {"is_screen_replay": False, "screen_spoof_score": 0.0, "elapsed_ms": 0.0}
            spatial_task.cancel()
            temporal_task.cancel()
            screen_task.cancel()
    else:
        best_frame = match_meta.get("frame")
        use_templates = active_code == "internal" and best_frame is not None
        nid_match_task = None
        acct_match_task = None
        match_task = None
        overall_from_split: dict | None = None
        match_result: dict = {}

        if use_templates and (nid_photo_b64 or account_photo_b64 or True):
            src_filter = []
            if use_nid:
                src_filter.append("nid")
            if use_cbs:
                src_filter.append("cbs_sign")
            templates = await list_faceprints_for_account(
                account_id,
                sources=src_filter or ["nid", "cbs_sign"],
                include_reference_image=False,
            )
            has_nid_t = use_nid and any(t.get("source") == "nid" for t in templates)
            has_cbs_t = use_cbs and any(t.get("source") == "cbs_sign" for t in templates)
            if has_nid_t or has_cbs_t:
                fm_max = max(1, int(os.getenv("FACE_MATCH_MAX_FRAMES", "2")))

                async def _split_match():
                    return await _internal_source_matches(
                        best_frame,
                        account_id,
                        has_nid=has_nid_t or bool(nid_photo_b64),
                        has_cbs=has_cbs_t or bool(account_photo_b64),
                        live_frames=(match_meta.get("candidate_frames") or [best_frame])[:fm_max],
                        precomputed_emb_lists=precomputed_fm_embs,
                        templates=templates,
                    )

                match_task = asyncio.create_task(_split_match())
                if cbs_faces_detected is None:
                    cbs_faces_detected = sum(
                        1 for t in templates if t.get("source") == "cbs_sign"
                    )
            else:
                use_templates = False

        if match_task is None and (not use_templates or overall_from_split is None):
            match_task = asyncio.create_task(_face_match(frames, account_id, match_meta))
            if not use_templates:
                if nid_photo_b64:
                    nid_match_task = asyncio.create_task(
                        _face_match_against_b64(
                            frames, nid_photo_b64, match_meta, "NID_MATCH",
                            account_id=account_id,
                        )
                    )
                if account_photo_b64:
                    acct_match_task = asyncio.create_task(
                        _face_match_against_b64(
                            frames, account_photo_b64, match_meta, "ACCT_MATCH",
                            account_id=account_id,
                        )
                    )

        gather_list = [injection_task, spatial_task, temporal_task, screen_task]
        split_task = match_task if use_templates and match_task is not None else None
        fm_tasks: list = []
        if match_task and not use_templates:
            fm_tasks.append(match_task)
            gather_list.append(match_task)
        elif split_task:
            fm_tasks.append(split_task)
            gather_list.append(split_task)
        if nid_match_task:
            fm_tasks.append(nid_match_task)
            gather_list.append(nid_match_task)
        if acct_match_task:
            fm_tasks.append(acct_match_task)
            gather_list.append(acct_match_task)

        if fm_tasks:
            await asyncio.wait(fm_tasks, return_when=asyncio.ALL_COMPLETED)
            match_elapsed_ms = (_time.perf_counter() - fm_t0) * 1000
        gathered = await asyncio.gather(*gather_list)
        injection_result = gathered[0]
        spatial_result = gathered[1]
        temporal_result = gathered[2]
        screen_result = gathered[3]
        gi = 4
        if split_task:
            nid_match_result, acct_match_result, overall_from_split = gathered[gi]
            gi += 1
            match_result = {
                **overall_from_split,
                "frame_index": match_meta.get("frame_index"),
                "blur_score": match_meta.get("blur_score"),
            }
            print(f"[FACE MATCH] split overall={match_result}", flush=True)
        elif match_task and not use_templates:
            match_result = gathered[gi]
            gi += 1
        if nid_match_task:
            nid_match_result = gathered[gi]
            gi += 1
        if acct_match_task:
            acct_match_result = gathered[gi]

    timing["facematch_ms"] = round(match_elapsed_ms, 1)
    timing["spatial_ms"] = spatial_result.get("elapsed_ms")
    timing["temporal_ms"] = temporal_result.get("elapsed_ms")
    timing["screen_ms"] = screen_result.get("elapsed_ms")
    timing["pipeline_ms"] = round((_time.perf_counter() - pipeline_t0) * 1000, 1)
    print(f"[TIMING] verify={timing}", flush=True)
    provider_used = (
        match_result.get("provider_used")
        or match_result.get("source")
        or active_code
    )
    face_matched = match_result.get("is_same_person", False)
    face_confidence = match_result.get("confidence_score", 0.0)
    match_source = match_result.get("source", "external_api")
    spatial_live = spatial_result.get("is_live", False)
    temporal_live = temporal_result.get("is_live", False)
    injection_passed = injection_result.get("passed", False)
    screen_score = float(screen_result.get("screen_spoof_score", 1.0))

    nid_matched = nid_match_result.get("is_same_person", False)
    nid_confidence = nid_match_result.get("confidence_score", 0.0)
    acct_matched = acct_match_result.get("is_same_person", False)
    acct_confidence = acct_match_result.get("confidence_score", 0.0)

    # Banking: if NID photo/templates were available, require NID match.
    # Weak CBS-only passes must not approve when an NID reference exists.
    nid_ref_present = bool(nid_photo_b64) or int(nid_match_result.get("template_count") or 0) > 0

    if SKIP_FACE_MATCH or match_source == "skipped" or not need_facematch:
        identity_ok = True
    elif match_result.get("fail_closed") or match_source == "fail_closed":
        identity_ok = False
    elif match_result.get("no_bank_reference"):
        identity_ok = False
    elif match_result.get("error") and not face_matched:
        if channel in ("cbs", "hris"):
            identity_ok = acct_matched
        elif channel == "nid":
            identity_ok = nid_matched
        elif IDENTITY_REQUIRE_NID_WHEN_AVAILABLE and nid_ref_present:
            identity_ok = nid_matched
        else:
            identity_ok = nid_matched or acct_matched
    else:
        matched_src = match_result.get("matched_source")
        bank_overall = face_matched and matched_src in ("cbs_sign", "nid")
        stored_ok = False
        if match_source == "azure":
            stored_ok = face_matched and face_confidence >= AZURE_MATCH_THRESHOLD
        elif match_source == "external_api":
            stored_ok = face_matched and face_confidence >= IDENTITY_THRESHOLD
        elif match_source == "internal":
            if channel in ("cbs", "hris"):
                stored_ok = acct_matched or (face_matched and matched_src == "cbs_sign")
            elif channel == "nid":
                stored_ok = nid_matched or (face_matched and matched_src == "nid")
            elif IDENTITY_REQUIRE_NID_WHEN_AVAILABLE and nid_ref_present:
                stored_ok = nid_matched or (face_matched and matched_src == "nid")
            else:
                stored_ok = bank_overall
        else:
            stored_ok = face_matched
        if channel in ("cbs", "hris"):
            identity_ok = acct_matched or (face_matched and matched_src == "cbs_sign")
        elif channel == "nid":
            identity_ok = nid_matched or (face_matched and matched_src == "nid")
        elif IDENTITY_REQUIRE_NID_WHEN_AVAILABLE and nid_ref_present:
            identity_ok = nid_matched or (face_matched and matched_src == "nid")
        else:
            identity_ok = stored_ok or nid_matched or acct_matched
    print(
        f"[IDENTITY] nid_ref={nid_ref_present} nid_ok={nid_matched} "
        f"cbs_ok={acct_matched} overall_ok={face_matched} "
        f"require_nid={IDENTITY_REQUIRE_NID_WHEN_AVAILABLE} -> identity_ok={identity_ok} "
        f"nid_cos={nid_match_result.get('cosine_similarity')} "
        f"cbs_cos={acct_match_result.get('cosine_similarity')}",
        flush=True,
    )

    if need_liveness:
        dec = liveness_decision(
            spatial_result,
            temporal_result,
            screen_result,
            soft_blur=quality_soft_blur,
            allow_step_up=allow_step_up,
        )
    else:
        dec = {
            "live_ok": True, "step_up": False, "challenge": None,
            "spatial_ok": True, "temporal_ok": True, "screen_ok": True,
            "composite": 1.0, "composite_ok": True, "reasons": [],
            "temporal_score": float(temporal_result.get("liveness_score", 1.0)),
        }
    live_ok = dec["live_ok"]
    step_up = dec["step_up"]
    challenge = dec["challenge"]
    spatial_ok = dec["spatial_ok"]
    temporal_ok = dec["temporal_ok"]
    screen_floor_ok = dec["screen_ok"]
    composite_liveness = dec["composite"]
    composite_ok = dec["composite_ok"]
    temporal_score = dec["temporal_score"]
    if step_up:
        print(
            f"[STEP-UP] borderline spatial spoof={spatial_result.get('mean_spoof_score'):.3f} "
            f"pass_frac={spatial_result.get('pass_fraction')} challenge={challenge}",
            flush=True,
        )
    if quality_soft_blur:
        print(f"[QUALITY] SOFT BLUR {'OVERRIDE — PAD clear' if live_ok else 'held'}", flush=True)
    # Persist every modality's raw detail for offline fusion training / audit.
    timing["pad"] = {
        "spatial_scores": [round(float(x), 6) for x in (spatial_result.get("scores") or [])],
        "spatial_pass_fraction": spatial_result.get("pass_fraction"),
        "spatial_face_fraction": spatial_result.get("face_fraction"),
        "temporal_chunks": temporal_result.get("chunk_scores"),
        "screen_components": screen_result.get("components"),
        "composite": round(float(composite_liveness), 4),
    }
    is_approved = (not step_up) and injection_passed and live_ok and identity_ok

    reason_codes: list[str] = []
    if is_approved:
        reason_codes.append("APPROVED")
        if quality_soft_blur:
            reason_codes.append("QUALITY_BLUR_SOFT_PASS")
    elif step_up:
        reason_codes.append("STEP_UP_REQUIRED")
    else:
        if not injection_passed:
            reason_codes.append("INJECTION_FAILED")
            if not injection_result.get("frame_count_valid", True):
                reason_codes.append("BAD_FRAME_COUNT")
            if not injection_result.get("consistent_resolution", True):
                reason_codes.append("INCONSISTENT_RESOLUTION")
            if not injection_result.get("timestamp_monotonic", True):
                reason_codes.append("TIMESTAMP_NOT_MONOTONIC")
        reason_codes.extend(dec["reasons"])
        if not identity_ok:
            if match_result.get("fail_closed") or match_source == "fail_closed":
                reason_codes.append("FACE_MATCH_UNAVAILABLE")
            elif match_result.get("no_bank_reference"):
                reason_codes.append("NO_BANK_REFERENCE")
            else:
                reason_codes.append("IDENTITY_MISMATCH")

    print(
        f"[DECISION] injection={injection_passed} "
        f"spatial={spatial_live}(req={REQUIRE_SPATIAL}->{spatial_ok}) "
        f"temporal={temporal_live}(req={REQUIRE_TEMPORAL}->{temporal_ok}) "
        f"screen_ok={screen_floor_ok}({screen_score:.3f}) "
        f"composite={composite_liveness:.3f}(ok={composite_ok}) "
        f"step_up={step_up} identity={identity_ok} "
        f"APPROVED={is_approved} reasons={reason_codes}",
        flush=True,
    )
    logger.info(
        "DECISION session=%s approved=%s injection=%s spatial=%s temporal=%s "
        "screen=%.3f composite=%.3f step_up=%s identity=%s reasons=%s",
        session_id,
        is_approved,
        injection_passed,
        spatial_result.get("mean_spoof_score", 1.0),
        temporal_result.get("liveness_score", 0.0),
        screen_score,
        composite_liveness,
        step_up,
        identity_ok,
        reason_codes,
    )

    risk_components = [
        spatial_result.get("mean_spoof_score", 1.0),
        1.0 - temporal_score,
        screen_score,
        1.0 - composite_liveness,
        1.0 - face_confidence,
        0.0 if injection_passed else 0.5,
    ]
    composite_risk = sum(risk_components) / len(risk_components)

    result = VerificationResult(
        session_id=session_id,
        status=SessionStatus.COMPLETED,
        purpose=purpose,
        channel=channel,
        face_match=face_matched if need_facematch else None,
        face_match_confidence=face_confidence if need_facematch else None,
        nid_photo_match=(
            nid_matched
            if nid_photo_b64 or nid_match_result.get("template_count")
            else None
        ),
        nid_photo_match_confidence=(
            nid_confidence
            if nid_photo_b64 or nid_match_result.get("template_count")
            else None
        ),
        account_photo_match=(
            None
            if acct_match_result.get("error") in ("no_cbs", "no_templates")
            and not account_photo_b64
            else acct_matched
            if account_photo_b64
            or acct_match_result.get("template_count")
            or cbs_faces_detected
            else None
        ),
        account_photo_match_confidence=(
            acct_confidence
            if account_photo_b64
            or acct_match_result.get("template_count")
            or cbs_faces_detected
            else None
        ),
        nid_verified=nid_verified if nid_photo_b64 else None,
        customer_name=customer_name,
        face_match_provider=str(provider_used) if provider_used else active_code,
        cbs_faces_detected=cbs_faces_detected,
        liveness=live_ok if need_liveness else None,
        spatial_liveness_score=1.0 - spatial_result.get("mean_spoof_score", 1.0),
        temporal_liveness_score=temporal_result.get("liveness_score", 0.0),
        screen_spoof_score=screen_score,
        composite_risk_score=composite_risk,
        is_approved=is_approved,
        reason_codes=reason_codes,
        user_message=_user_message_for_reasons(reason_codes),
        capture_trust=capture_trust,
        challenge=challenge,
        completed_at=datetime.now(timezone.utc),
        timing=timing,
    )

    result_dict = result.model_dump(mode="json")
    await log_verification(session_id, account_id, result_dict)

    # Persist training off the critical path so WS result is not blocked
    asyncio.create_task(
        _capture_training_safe(
            session_id=session_id,
            account_id=account_id,
            frames=frames,
            reference_image=reference_image,
            face_match_frame=match_meta.get("frame"),
            face_match_meta={
                "frame_index": match_meta.get("frame_index"),
                "blur_score": match_meta.get("blur_score"),
                "skip_face_match": SKIP_FACE_MATCH,
                "match_result": match_result,
            },
            result=result_dict,
            source=source,
            nid_photo_b64=nid_photo_b64,
            account_photo_b64=account_photo_b64,
        )
    )

    print(
        f"########## VERIFY END session={session_id} approved={is_approved} ##########\n",
        flush=True,
    )
    return result
