"""Internal face match: MTCNN multi-face templates + ArcFace cosine / pgvector.

Pipeline:
1. prepare_account_templates — extract faces from CBS signature card + NID, store in faceprints
2. match_live_to_account — embed live frame, cosine vs all templates (any-of for joint accounts)
3. match_live_to_reference_b64 — ad-hoc single-image internal match (NID-only path)
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from typing import Optional

import cv2
import numpy as np

from app.db import pgvector
from app.services import gpu_client
from app.services.facematch_adapter import adapt_embedding, adapt_embeddings
from app.services.identity_cache import (
    cache_key,
    get_cached_identity,
    set_cached_identity,
)

logger = logging.getLogger(__name__)

# Cosine on ArcFace buffalo_l — banking fraud floor (raise if FAR appears).
# Document↔selfie is harder than selfie↔selfie; NID is preferred over old CBS cards.
INTERNAL_FACE_MATCH_THRESHOLD = float(os.getenv("INTERNAL_FACE_MATCH_THRESHOLD", "0.48"))
INTERNAL_FACE_MATCH_THRESHOLD_CBS = float(
    os.getenv("INTERNAL_FACE_MATCH_THRESHOLD_CBS", "0.45")
)
INTERNAL_FACE_MATCH_THRESHOLD_NID = float(
    os.getenv("INTERNAL_FACE_MATCH_THRESHOLD_NID", "0.48")
)
# When NID templates exist, CBS alone must not approve (prevents weak signature-card FAR).
IDENTITY_REQUIRE_NID_WHEN_AVAILABLE = os.getenv(
    "IDENTITY_REQUIRE_NID_WHEN_AVAILABLE", "true"
).strip().lower() in ("1", "true", "yes", "on")
# Multi-frame: require this many frames >= threshold (in addition to median).
FACE_MATCH_MIN_PASS_FRAMES = int(os.getenv("FACE_MATCH_MIN_PASS_FRAMES", "2"))
FACE_MATCH_CONSENSUS = os.getenv("FACE_MATCH_CONSENSUS", "true").strip().lower() in (
    "1", "true", "yes", "on",
)


def _decode_b64_image(b64: str) -> Optional[np.ndarray]:
    try:
        raw = base64.b64decode(b64.split(",")[-1])
        arr = np.frombuffer(raw, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    return float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-8))


def _sim_to_confidence(sim: float) -> float:
    if sim < 0:
        return max(0.0, min(1.0, (sim + 1.0) / 2.0))
    return min(1.0, sim / 0.6) if sim < 0.6 else min(1.0, 0.85 + (sim - 0.6) * 0.375)


def _prepare_document_image(image: np.ndarray) -> np.ndarray:
    """Upscale small ID/card crops and add margin so MTCNN/InsightFace can lock on.

    Tight NID portraits (face filling the frame, ~240px) often yield zero detections
    until padded; with pad+upscale, same-person cosine jumps into the 0.5+ range.
    """
    if image is None or image.size == 0:
        return image
    img = image
    h, w = img.shape[:2]
    min_side = min(h, w)
    if min_side < 480:
        scale = 480.0 / min_side
        img = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        h, w = img.shape[:2]

    # ~20% gray margin — critical for edge-to-edge NID portraits
    pad_y = max(24, int(h * 0.20))
    pad_x = max(24, int(w * 0.20))
    img = cv2.copyMakeBorder(
        img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(180, 180, 180)
    )

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


async def _extract_doc_faces(
    image: np.ndarray,
    *,
    min_prob: float = 0.5,
    include_crop_jpeg: bool = True,
) -> list[dict]:
    """Document face templates with preprocess + progressive fallbacks."""
    prepared = _prepare_document_image(image)
    faces = await gpu_client.extract_face_templates(
        prepared,
        document_mode=True,
        min_prob=min_prob,
        include_crop_jpeg=include_crop_jpeg,
    )
    if faces:
        return faces
    faces = await gpu_client.extract_face_templates(
        image,
        document_mode=True,
        min_prob=max(0.35, min_prob - 0.15),
        include_crop_jpeg=include_crop_jpeg,
    )
    if faces:
        return faces
    emb = await gpu_client.get_embedding(prepared)
    if emb:
        return [{
            "embedding": emb,
            "face_index": 0,
            "bbox": None,
            "confidence": 0.0,
            "crop_jpeg_b64": None,
        }]
    emb = await gpu_client.get_embedding(image)
    if emb:
        return [{
            "embedding": emb,
            "face_index": 0,
            "bbox": None,
            "confidence": 0.0,
            "crop_jpeg_b64": None,
        }]
    return []


async def _live_embeddings(image: np.ndarray) -> list[list[float]]:
    """Prefer a single InsightFace embedding; fall back to MTCNN templates.

    Live selfies usually succeed on get_embedding. Trying templates first
    added a full GPU round-trip (and often a second fallback) and was the
    main reason face-match timing hit 7–9s under load.
    """
    embs: list[list[float]] = []
    try:
        emb = await gpu_client.get_embedding(image)
        if emb:
            embs.append(emb)
    except Exception:
        logger.exception("live embedding failed")
    if not embs:
        try:
            faces = await gpu_client.extract_face_templates(
                image, document_mode=False, min_prob=0.80, include_crop_jpeg=False
            )
            for f in faces:
                if f.get("embedding"):
                    embs.append(f["embedding"])
        except Exception:
            logger.exception("live template extract failed")
    return adapt_embeddings(embs)


def _threshold_for_source(source: Optional[str], override: Optional[float] = None) -> float:
    if override is not None:
        return override
    if source == "cbs_sign":
        return INTERNAL_FACE_MATCH_THRESHOLD_CBS
    if source == "nid":
        return INTERNAL_FACE_MATCH_THRESHOLD_NID
    return INTERNAL_FACE_MATCH_THRESHOLD


async def _store_cbs_templates(account_id: str, account_photo_b64: str) -> tuple[int, list[str]]:
    errors: list[str] = []
    img = _decode_b64_image(account_photo_b64)
    if img is None:
        errors.append("Invalid CBS signature card image")
        return 0, errors
    try:
        faces = await _extract_doc_faces(img, min_prob=0.5, include_crop_jpeg=True)
        rows = []
        for f in faces:
            emb = adapt_embedding(f.get("embedding"))
            if not emb:
                continue
            rows.append({
                "embedding": emb,
                "reference_image_b64": f.get("crop_jpeg_b64"),
                "face_index": int(f.get("face_index", len(rows))),
                "bbox": f.get("bbox"),
                "provider_code": "internal",
            })
        await pgvector.replace_account_faceprints(account_id, "cbs_sign", rows)
        if not rows:
            errors.append("Customer photo not found on signature card")
        print(f"[INTERNAL FM] cbs_sign account={account_id} faces={len(rows)}", flush=True)
        return len(rows), errors
    except Exception as e:
        logger.exception("CBS template extract failed")
        return 0, [f"CBS template extract failed: {e}"]


async def _store_nid_templates(account_id: str, nid_photo_b64: str) -> tuple[int, list[str]]:
    errors: list[str] = []
    img = _decode_b64_image(nid_photo_b64)
    if img is None:
        errors.append("Invalid NID photo")
        return 0, errors
    try:
        faces = await _extract_doc_faces(img, min_prob=0.45, include_crop_jpeg=True)
        rows = []
        for f in faces:
            emb = adapt_embedding(f.get("embedding"))
            if not emb:
                continue
            crop_b64 = f.get("crop_jpeg_b64") or nid_photo_b64.split(",")[-1]
            rows.append({
                "embedding": emb,
                "reference_image_b64": crop_b64,
                "face_index": int(f.get("face_index", len(rows))),
                "bbox": f.get("bbox"),
                "provider_code": "internal",
            })
        await pgvector.replace_account_faceprints(account_id, "nid", rows)
        if not rows:
            errors.append("No face detected on NID photo")
        print(f"[INTERNAL FM] nid account={account_id} faces={len(rows)}", flush=True)
        return len(rows), errors
    except Exception as e:
        logger.exception("NID template extract failed")
        return 0, [f"NID template extract failed: {e}"]


async def prepare_account_templates(
    account_id: str,
    *,
    nid_photo_b64: Optional[str] = None,
    account_photo_b64: Optional[str] = None,
    account_number: Optional[str] = None,
    force: bool = False,
) -> dict:
    """Extract and store face templates for CBS sign + NID (parallel GPU)."""
    result = {
        "cbs_faces_detected": 0,
        "nid_faces_detected": 0,
        "errors": [],
        "account_id": account_id,
        "cache_hit": False,
    }

    key = cache_key(account_number or account_id, account_id)
    if not force:
        cached = get_cached_identity(key)
        if cached and cached.get("templates_ready"):
            templates = await pgvector.list_faceprints_for_account(
                account_id,
                sources=["nid", "cbs_sign"],
                include_reference_image=False,
            )
            has_nid = any(t.get("source") == "nid" for t in templates)
            has_cbs = any(t.get("source") == "cbs_sign" for t in templates)
            want_nid = bool(nid_photo_b64)
            want_cbs = bool(account_photo_b64)
            if (not want_nid or has_nid) and (not want_cbs or has_cbs):
                result["cbs_faces_detected"] = int(cached.get("cbs_faces_detected") or 0)
                result["nid_faces_detected"] = int(cached.get("nid_faces_detected") or 0)
                result["cache_hit"] = True
                result["errors"] = list(cached.get("template_errors") or [])
                print(
                    f"[INTERNAL FM] cache hit account={account_id} "
                    f"cbs={result['cbs_faces_detected']} nid={result['nid_faces_detected']}",
                    flush=True,
                )
                return result

    tasks = []
    labels: list[str] = []
    if account_photo_b64:
        tasks.append(_store_cbs_templates(account_id, account_photo_b64))
        labels.append("cbs")
    else:
        result["errors"].append("Customer photo not found for this account")
        await pgvector.replace_account_faceprints(account_id, "cbs_sign", [])

    if nid_photo_b64:
        tasks.append(_store_nid_templates(account_id, nid_photo_b64))
        labels.append("nid")

    if tasks:
        outcomes = await asyncio.gather(*tasks)
        for label, (count, errs) in zip(labels, outcomes):
            if label == "cbs":
                result["cbs_faces_detected"] = count
            else:
                result["nid_faces_detected"] = count
            result["errors"].extend(errs)

    set_cached_identity(
        key,
        {
            "templates_ready": True,
            "account_id": account_id,
            "account_number": account_number or account_id,
            "cbs_faces_detected": result["cbs_faces_detected"],
            "nid_faces_detected": result["nid_faces_detected"],
            "template_errors": list(result["errors"]),
            "nid_photo_b64": nid_photo_b64,
            "account_photo_b64": account_photo_b64,
        },
    )
    return result


async def match_live_to_account(
    live_image: np.ndarray,
    account_id: str,
    *,
    sources: Optional[list[str]] = None,
    threshold: Optional[float] = None,
) -> dict:
    """Match live face against stored templates for account (any-of)."""
    src = sources if sources is not None else ["cbs_sign", "nid"]
    live_embs = await _live_embeddings(live_image)
    if not live_embs:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_embedding",
            "source": "internal",
            "provider_used": "internal",
        }

    best_hit: dict | None = None
    best_sim = -1.0
    for live_emb in live_embs:
        hit = await pgvector.match_embedding_to_account(
            account_id, live_emb, sources=src
        )
        if hit.get("template_count", 0) == 0:
            continue
        sim = float(hit.get("cosine_similarity") or 0.0)
        if sim > best_sim:
            best_sim = sim
            best_hit = hit

    if best_hit is None or best_hit.get("template_count", 0) == 0:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_templates",
            "source": "internal",
            "provider_used": "internal",
            "template_count": 0,
        }

    matched_source = best_hit.get("matched_source")
    thr = _threshold_for_source(matched_source, threshold)
    matched = best_sim >= thr
    conf = _sim_to_confidence(best_sim)
    return {
        "is_same_person": matched,
        "confidence_score": conf if matched else max(0.0, conf * 0.5),
        "cosine_similarity": best_sim,
        "matched_source": matched_source,
        "matched_face_index": best_hit.get("matched_face_index"),
        "template_count": best_hit.get("template_count"),
        "threshold": thr,
        "source": "internal",
        "provider_used": "internal",
    }


async def match_live_frames_to_account(
    live_frames: list[np.ndarray],
    account_id: str,
    *,
    sources: Optional[list[str]] = None,
    threshold: Optional[float] = None,
    max_frames: int = 5,
) -> dict:
    """Multi-frame consensus vs account templates (fraud-resistant).

    Uses median cosine across frames (not a single lucky max) and requires
    FACE_MATCH_MIN_PASS_FRAMES frames above threshold when enough frames exist.
    """
    if not live_frames:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_frames",
            "source": "internal",
            "provider_used": "internal",
        }

    scored: list[dict] = []
    for frame in live_frames[:max_frames]:
        r = await match_live_to_account(
            frame, account_id, sources=sources, threshold=threshold
        )
        if r.get("error") == "no_templates":
            return r
        if r.get("error") == "no_embedding":
            continue
        scored.append(r)

    if not scored:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_embedding",
            "source": "internal",
            "provider_used": "internal",
        }

    sims = [float(r.get("cosine_similarity") or -1.0) for r in scored]
    best = max(scored, key=lambda r: float(r.get("cosine_similarity") or -1.0))
    thr = float(best.get("threshold") or _threshold_for_source(
        best.get("matched_source"), threshold
    ))

    if FACE_MATCH_CONSENSUS and len(sims) >= 2:
        decision_sim = float(np.median(np.asarray(sims, dtype=np.float32)))
        pass_count = sum(1 for s in sims if s >= thr)
        need = min(FACE_MATCH_MIN_PASS_FRAMES, len(sims))
        matched = decision_sim >= thr and pass_count >= need
    else:
        decision_sim = float(best.get("cosine_similarity") or -1.0)
        matched = decision_sim >= thr
        pass_count = 1 if matched else 0

    conf = _sim_to_confidence(decision_sim)
    return {
        "is_same_person": matched,
        "confidence_score": conf if matched else max(0.0, conf * 0.5),
        "cosine_similarity": decision_sim,
        "cosine_best": float(best.get("cosine_similarity") or -1.0),
        "matched_source": best.get("matched_source"),
        "matched_face_index": best.get("matched_face_index"),
        "template_count": best.get("template_count"),
        "threshold": thr,
        "frames_scored": len(sims),
        "pass_frames": pass_count,
        "source": "internal",
        "provider_used": "internal",
    }


async def match_live_to_reference_b64(
    live_image: np.ndarray,
    reference_image_b64: str,
    *,
    threshold: Optional[float] = None,
    document_mode: bool = True,
) -> dict:
    """Ad-hoc internal match: live vs a single reference image (may contain multiple faces)."""
    thr = INTERNAL_FACE_MATCH_THRESHOLD if threshold is None else threshold
    ref = _decode_b64_image(reference_image_b64)
    if ref is None:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "bad_reference",
            "source": "internal",
            "provider_used": "internal",
        }

    live_embs = await _live_embeddings(live_image)
    if not live_embs:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_embedding",
            "source": "internal",
            "provider_used": "internal",
        }

    try:
        if document_mode:
            faces = await _extract_doc_faces(ref, min_prob=0.45, include_crop_jpeg=False)
        else:
            faces = await gpu_client.extract_face_templates(
                ref, document_mode=False, include_crop_jpeg=False
            )
    except Exception as e:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": f"template_extract_failed: {e}",
            "source": "internal",
            "provider_used": "internal",
        }

    embeddings = [adapt_embedding(f["embedding"]) for f in faces if f.get("embedding")]
    embeddings = [e for e in embeddings if e]
    if not embeddings:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_face_in_reference",
            "source": "internal",
            "provider_used": "internal",
        }

    best_sim = -1.0
    best_idx = 0
    for live_emb in live_embs:
        for i, emb in enumerate(embeddings):
            sim = _cosine(live_emb, emb)
            if sim > best_sim:
                best_sim = sim
                best_idx = i

    matched = best_sim >= thr
    conf = _sim_to_confidence(best_sim)
    return {
        "is_same_person": matched,
        "confidence_score": conf if matched else max(0.0, conf * 0.5),
        "cosine_similarity": best_sim,
        "matched_face_index": best_idx,
        "face_count_on_card": len(embeddings),
        "threshold": thr,
        "source": "internal",
        "provider_used": "internal",
    }


def _consensus_from_sims(
    sims: list[float],
    *,
    thr: float,
    matched_source: Optional[str],
    matched_face_index: Optional[int],
    template_count: int,
) -> dict:
    if not sims:
        return {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_embedding",
            "source": "internal",
            "provider_used": "internal",
            "template_count": template_count,
        }
    best_sim = float(max(sims))
    if FACE_MATCH_CONSENSUS and len(sims) >= 2:
        decision_sim = float(np.median(np.asarray(sims, dtype=np.float32)))
        pass_count = sum(1 for s in sims if s >= thr)
        need = min(FACE_MATCH_MIN_PASS_FRAMES, len(sims))
        matched = decision_sim >= thr and pass_count >= need
    else:
        decision_sim = best_sim
        matched = decision_sim >= thr
        pass_count = 1 if matched else 0
    conf = _sim_to_confidence(decision_sim)
    return {
        "is_same_person": matched,
        "confidence_score": conf if matched else max(0.0, conf * 0.5),
        "cosine_similarity": decision_sim,
        "cosine_best": best_sim,
        "matched_source": matched_source,
        "matched_face_index": matched_face_index,
        "template_count": template_count,
        "threshold": thr,
        "frames_scored": len(sims),
        "pass_frames": pass_count,
        "source": "internal",
        "provider_used": "internal",
    }


def _best_sim_vs_templates(
    live_embs: list[list[float]],
    templates: list[dict],
) -> tuple[float, Optional[str], Optional[int]]:
    best_sim = -1.0
    matched_source: Optional[str] = None
    matched_face_index: Optional[int] = None
    for live_emb in live_embs:
        for t in templates:
            emb = t.get("embedding") or []
            if not emb:
                continue
            sim = _cosine(live_emb, emb)
            if sim > best_sim:
                best_sim = sim
                matched_source = t.get("source")
                matched_face_index = t.get("face_index")
    return best_sim, matched_source, matched_face_index


async def match_live_split_by_source(
    live_image: np.ndarray,
    account_id: str,
    *,
    threshold: Optional[float] = None,
    live_frames: Optional[list[np.ndarray]] = None,
    max_frames: int = 5,
    precomputed_emb_lists: Optional[list[list[list[float]]]] = None,
    templates: Optional[list[dict]] = None,
) -> dict:
    """CBS + NID + overall from one embedding pass (same consensus math)."""
    frames = (live_frames if live_frames else [live_image])[:max_frames]
    if not frames and not precomputed_emb_lists:
        empty = {
            "is_same_person": False,
            "confidence_score": 0.0,
            "error": "no_frames",
            "source": "internal",
            "provider_used": "internal",
        }
        return {"overall": empty, "cbs": empty, "nid": empty, "cbs_faces": 0, "nid_faces": 0}

    if precomputed_emb_lists:
        emb_lists = list(precomputed_emb_lists)[:max_frames]
    else:
        emb_lists = list(await asyncio.gather(*[_live_embeddings(f) for f in frames]))
    if templates is None:
        templates = await pgvector.list_faceprints_for_account(
            account_id,
            sources=["nid", "cbs_sign"],
            include_reference_image=False,
        )
    cbs_t = [t for t in templates if t.get("source") == "cbs_sign"]
    nid_t = [t for t in templates if t.get("source") == "nid"]
    bank_t = cbs_t + nid_t

    def _score(src_templates: list[dict], thr: float) -> dict:
        if not src_templates:
            return {
                "is_same_person": False,
                "confidence_score": 0.0,
                "error": "no_templates",
                "source": "internal",
                "provider_used": "internal",
                "template_count": 0,
            }
        sims: list[float] = []
        best_src: Optional[str] = None
        best_idx: Optional[int] = None
        best_seen = -1.0
        for live_embs in emb_lists:
            if not live_embs:
                continue
            sim, src, idx = _best_sim_vs_templates(live_embs, src_templates)
            if sim < 0:
                continue
            sims.append(sim)
            if sim > best_seen:
                best_seen = sim
                best_src, best_idx = src, idx
        return _consensus_from_sims(
            sims,
            thr=thr,
            matched_source=best_src,
            matched_face_index=best_idx,
            template_count=len(src_templates),
        )

    cbs_thr = threshold if threshold is not None else INTERNAL_FACE_MATCH_THRESHOLD_CBS
    nid_thr = threshold if threshold is not None else INTERNAL_FACE_MATCH_THRESHOLD_NID
    overall_thr = threshold if threshold is not None else INTERNAL_FACE_MATCH_THRESHOLD

    cbs = _score(cbs_t, cbs_thr)
    nid = _score(nid_t, nid_thr)
    overall = _score(bank_t, overall_thr)
    if not overall.get("is_same_person"):
        if nid.get("is_same_person"):
            overall = {**nid, "matched_source": "nid"}
        elif cbs.get("is_same_person"):
            overall = {**cbs, "matched_source": "cbs_sign"}
    return {
        "overall": overall,
        "cbs": cbs,
        "nid": nid,
        "cbs_faces": len(cbs_t),
        "nid_faces": len(nid_t),
    }
