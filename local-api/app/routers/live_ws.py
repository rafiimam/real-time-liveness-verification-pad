"""WebSocket live liveness verification for mobile web clients."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.models.schemas import SessionStatus
from app.routers.session import (
    consume_session,
    create_session_record,
    ensure_session_active,
    record_frame_ts,
    update_session,
    validate_nonce,
)
from app.security.auth import AUTH_REQUIRED, verify_token_string
from app.services import gpu_client
from app.services.identity_cache import find_cached_identity, put_identity_aliases
from app.services.orchestrator import SKIP_FACE_MATCH, prewarm_pad_checks, run_verification_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()

MIN_FRAMES = int(os.getenv("MIN_FRAMES", "20"))
MAX_FRAMES = int(os.getenv("MAX_FRAMES", "120"))
EARLY_FINISH_SECONDS = float(os.getenv("EARLY_FINISH_SECONDS", "3.0"))
MAX_STREAM_SECONDS = float(os.getenv("MAX_STREAM_SECONDS", "8.0"))
PAD_PREWARM_SECONDS = float(os.getenv("PAD_PREWARM_SECONDS", "1.5"))
PAD_REUSE_MAX_EXTRA_FRAMES = int(os.getenv("PAD_REUSE_MAX_EXTRA_FRAMES", "24"))
PREWARM_MIN_FRAMES = int(os.getenv("PAD_PREWARM_MIN_FRAMES", "14"))
# Server-side cap so unrebuilt iOS apps sending 1280x2276 don't stall PAD/FM.
STREAM_MAX_LONG_SIDE = int(os.getenv("STREAM_MAX_LONG_SIDE", "960"))


def _decode_image(b64: str) -> np.ndarray | None:
    try:
        raw = base64.b64decode(b64.split(",")[-1])
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        from app.services.quality import downscale_long_side

        return downscale_long_side(img, STREAM_MAX_LONG_SIDE)
    except Exception:
        return None


def _auth_from_websocket(websocket: WebSocket, msg: dict | None = None) -> dict | None:
    """Validate auth from query string, Authorization header, or message token."""
    if not AUTH_REQUIRED:
        return {"sub": "anonymous", "role": "client", "auth": "disabled"}

    token = None
    qs = parse_qs(websocket.scope.get("query_string", b"").decode())
    if qs.get("access_token"):
        token = qs["access_token"][0]
    if not token:
        headers = {k.decode().lower(): v.decode() for k, v in websocket.scope.get("headers", [])}
        token = headers.get("authorization")
    if not token and msg:
        token = msg.get("access_token") or msg.get("token")
    try:
        return verify_token_string(token, admin=False)
    except Exception as e:
        detail = getattr(e, "detail", str(e))
        raise PermissionError(str(detail)) from e


async def _await_prep_bg(
    prep_bg_task: asyncio.Task | None,
    *,
    websocket: WebSocket,
    cbs_faces_detected: int | None,
    prep_ms: float | None,
) -> tuple[bool, int | None, float | None]:
    """Wait for background embedding/templates. Returns (ok, cbs_faces, prep_ms)."""
    if prep_bg_task is None:
        return True, cbs_faces_detected, prep_ms
    try:
        bg = await prep_bg_task
    except Exception as e:
        logger.exception("Background prep failed")
        await websocket.send_json({
            "type": "error",
            "message": f"Prep failed: {type(e).__name__}: {e}",
        })
        return False, cbs_faces_detected, prep_ms
    if not bg.get("ok", True):
        await websocket.send_json({
            "type": "error",
            "message": str(bg.get("error") or "Prep failed"),
        })
        return False, cbs_faces_detected, prep_ms
    if bg.get("cbs_faces_detected") is not None:
        cbs_faces_detected = int(bg["cbs_faces_detected"])
    if bg.get("prep_ms") is not None:
        prep_ms = float(bg["prep_ms"])
    return True, cbs_faces_detected, prep_ms


async def _finish_verification(
    websocket: WebSocket,
    *,
    session_id: str,
    account_id: str,
    frames: list[np.ndarray],
    reference_image: np.ndarray | None,
    nid_photo_b64: str | None = None,
    account_photo_b64: str | None = None,
    customer_name: str | None = None,
    nid_verified: bool = False,
    cbs_faces_detected: int | None = None,
    allow_step_up: bool = True,
    prewarm_task: asyncio.Task | None = None,
    prewarm_frame_count: int = 0,
    stream_ms: float | None = None,
    prep_ms: float | None = None,
    capture_source: str = "websocket_live",
    purpose: str = "both",
    channel: str | None = None,
) -> bool:
    """Run pipeline and send result. Returns True if a result/error was sent."""
    if len(frames) < MIN_FRAMES:
        update_session(session_id, status=SessionStatus.FAILED)
        consume_session(session_id)
        print(f"[WS] too few frames={len(frames)} need>={MIN_FRAMES}", flush=True)
        await websocket.send_json({
            "type": "error",
            "message": f"Too few frames ({len(frames)}). Hold still a bit longer.",
        })
        return True

    prewarm_pad = None
    if prewarm_task is not None:
        extra = len(frames) - prewarm_frame_count
        try:
            if not prewarm_task.done():
                if extra <= PAD_REUSE_MAX_EXTRA_FRAMES:
                    prewarm_pad = await prewarm_task
                else:
                    prewarm_task.cancel()
                    try:
                        await prewarm_task
                    except (asyncio.CancelledError, Exception):
                        pass
            else:
                prewarm_pad = prewarm_task.result()
                if extra > PAD_REUSE_MAX_EXTRA_FRAMES:
                    prewarm_pad = None
        except Exception:
            logger.exception("PAD prewarm failed — falling back to full verify")
            prewarm_pad = None

    video_bytes = b"live-ws-stream"
    print(
        f"[WS] finishing — pipeline frames={len(frames)} "
        f"purpose={purpose} channel={channel}",
        flush=True,
    )
    timing_extra = {}
    if stream_ms is not None:
        timing_extra["stream_ms"] = stream_ms
    if prep_ms is not None:
        timing_extra["prep_ms"] = prep_ms
    try:
        result = await run_verification_pipeline(
            session_id=session_id,
            account_id=account_id,
            frames=frames,
            video_bytes=video_bytes,
            reference_image=reference_image,
            source=capture_source,
            nid_photo_b64=nid_photo_b64,
            account_photo_b64=account_photo_b64,
            customer_name=customer_name,
            nid_verified=nid_verified,
            cbs_faces_detected=cbs_faces_detected,
            allow_step_up=allow_step_up,
            prewarm_pad=prewarm_pad,
            timing_extra=timing_extra,
            purpose=purpose,
            channel=channel,
        )
    except Exception as e:
        logger.exception("Live WS verification failed")
        update_session(session_id, status=SessionStatus.FAILED)
        consume_session(session_id)
        await websocket.send_json({
            "type": "error",
            "message": f"Verification failed: {type(e).__name__}: {e}",
        })
        return True

    update_session(session_id, status=SessionStatus.COMPLETED, result=result)
    consume_session(session_id)
    payload = result.model_dump(mode="json")
    payload["type"] = "result"
    payload["frames_received"] = len(frames)
    payload["source"] = capture_source
    print(f"[WS] result approved={payload.get('is_approved')} frames={len(frames)}", flush=True)
    await websocket.send_json(payload)
    return True


@router.websocket("/ws/live")
async def live_verify(websocket: WebSocket):
    """Real-time mobile stream protocol.

    Client messages (JSON):
  {"type":"start","purpose":"both|facematch|liveness","channel":"cbs|nid|hris",
   "account_number":"…","nid_number":"…","eid_number":"…",
   "photo_base64":"<jpeg b64>","platform":"android|ios","access_token":"..."}
  {"type":"frame","image_base64":"<jpeg b64>","ts": 123456,"nonce":"..."}
  {"type":"end","nonce":"..."}

purpose default=both (web app unchanged: account_number → match NID+CBS + liveness).
channel=cbs requires account_number; channel=nid needs account_number OR nid_number;
channel=hris requires eid_number (HRIS employee photo).
purpose=liveness: account/nid/eid/channel optional.
session_id is always generated by the server and returned in ready/result.
Auth: query ?access_token=, Authorization header, or start.access_token
"""
    await websocket.accept()
    session_id = None
    account_id = "MOBILE_USER"
    account_number = "MOBILE_USER"
    session_nonce: str | None = None
    frames: list[np.ndarray] = []
    reference_image: np.ndarray | None = None
    started_at: float | None = None
    finishing = False
    nid_photo_b64: str | None = None
    account_photo_b64: str | None = None
    customer_name: str | None = None
    nid_verified: bool = False
    cbs_faces_detected: int | None = None
    allow_step_up: bool = True
    prep_ms: float | None = None
    prewarm_task: asyncio.Task | None = None
    prewarm_frame_count: int = 0
    prep_bg_task: asyncio.Task | None = None
    capture_source = "websocket_live"
    purpose = "both"
    channel: str | None = None

    try:
        # Early auth check from query/header so attackers don't stream freely
        try:
            _auth_from_websocket(websocket)
        except PermissionError as e:
            await websocket.send_json({"type": "error", "message": f"Unauthorized: {e}"})
            await websocket.close(code=4401)
            return

        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            print(f"[WS] recv type={mtype} session={session_id} frames={len(frames)}", flush=True)

            if finishing:
                continue

            if mtype == "start":
                try:
                    _auth_from_websocket(websocket, msg)
                except PermissionError as e:
                    await websocket.send_json({"type": "error", "message": f"Unauthorized: {e}"})
                    continue

                from app.services.purpose_request import parse_purpose_request

                prep_t0 = time.perf_counter()
                req = parse_purpose_request(msg)
                if req.error:
                    await websocket.send_json({"type": "error", "message": req.error})
                    continue

                purpose = req.purpose
                channel = req.channel
                account_number = req.account_number or "MOBILE_USER"
                nid_photo_b64 = None
                account_photo_b64 = None
                customer_name = req.name_en
                nid_verified = False
                cbs_faces_detected = None
                account_id = account_number

                photo_b64 = msg.get("photo_base64") or ""
                reference_image = None
                if photo_b64:
                    image = _decode_image(photo_b64)
                    if image is None:
                        await websocket.send_json({"type": "error", "message": "Invalid reference photo"})
                        continue
                    reference_image = image
                elif req.need_facematch:
                    await websocket.send_json({
                        "type": "error",
                        "message": "photo_base64 required when purpose is facematch or both",
                    })
                    continue

                if req.need_facematch:
                    from app.services.account_lookup import (
                        resolve_account_number,
                        resolve_by_nid_number,
                    )

                    if req.channel == "hris":
                        from app.services.hris_lookup import resolve_by_eid_number

                        resolved = await resolve_by_eid_number(req.eid_number or "")
                        account_id = str(
                            resolved.get("subject_id") or f"hris:{req.eid_number}"
                        )
                        account_photo_b64 = resolved.get("account_photo_b64") or resolved.get(
                            "hris_photo_b64"
                        )
                        if resolved.get("errors"):
                            logger.info("HRIS resolve errors: %s", resolved["errors"])
                        if not account_photo_b64:
                            await websocket.send_json({
                                "type": "error",
                                "message": "Could not fetch employee photo from HRIS",
                            })
                            continue
                    elif req.channel == "nid" and not req.account_number and req.nid_number:
                        resolved = await resolve_by_nid_number(
                            req.nid_number,
                            name_en=req.name_en,
                            birth_year=req.birth_year,
                        )
                        account_id = str(resolved.get("subject_id") or f"nid:{req.nid_number}")
                        nid_photo_b64 = resolved.get("nid_photo_b64")
                        customer_name = resolved.get("customer_name") or req.name_en
                        nid_verified = bool(resolved.get("nid_verified"))
                        if resolved.get("errors"):
                            logger.info("NID resolve errors: %s", resolved["errors"])
                        if not nid_photo_b64:
                            await websocket.send_json({
                                "type": "error",
                                "message": "Could not fetch NID photo from EC verification",
                            })
                            continue
                    else:
                        cached = find_cached_identity(account_number)
                        used_cache = bool(
                            cached
                            and cached.get("templates_ready")
                            and (
                                (req.use_nid and (
                                    cached.get("nid_photo_b64")
                                    or int(cached.get("nid_faces_detected") or 0) > 0
                                ))
                                or (req.use_cbs and (
                                    cached.get("account_photo_b64")
                                    or int(cached.get("cbs_faces_detected") or 0) > 0
                                ))
                            )
                        )
                        if used_cache:
                            account_id = str(cached.get("account_id") or account_number)
                            if req.use_nid:
                                nid_photo_b64 = cached.get("nid_photo_b64")
                                nid_verified = bool(cached.get("nid_verified"))
                            if req.use_cbs:
                                account_photo_b64 = cached.get("account_photo_b64")
                                cbs_faces_detected = int(cached.get("cbs_faces_detected") or 0)
                            customer_name = cached.get("customer_name") or customer_name
                            print(
                                f"[WS] identity cache hit account={account_number} "
                                f"subject={account_id} channel={channel}",
                                flush=True,
                            )
                        else:
                            resolved = await resolve_account_number(
                                account_number,
                                fetch_nid=req.use_nid,
                                fetch_cbs=req.use_cbs,
                            )
                            account_id = (
                                str(resolved.get("subject_id") or account_number).strip()
                                or "MOBILE_USER"
                            )
                            cached2 = find_cached_identity(account_number, account_id)
                            if cached2 and cached2.get("templates_ready"):
                                if req.use_nid:
                                    nid_photo_b64 = cached2.get("nid_photo_b64") or resolved.get(
                                        "nid_photo_b64"
                                    )
                                    nid_verified = bool(
                                        cached2.get("nid_verified") or resolved.get("nid_verified")
                                    )
                                if req.use_cbs:
                                    account_photo_b64 = cached2.get("account_photo_b64") or resolved.get(
                                        "account_photo_b64"
                                    )
                                    cbs_faces_detected = int(cached2.get("cbs_faces_detected") or 0)
                                customer_name = (
                                    cached2.get("customer_name")
                                    or resolved.get("customer_name")
                                    or customer_name
                                )
                            else:
                                if req.use_nid:
                                    nid_photo_b64 = resolved.get("nid_photo_b64")
                                    nid_verified = bool(resolved.get("nid_verified"))
                                if req.use_cbs:
                                    account_photo_b64 = resolved.get("account_photo_b64")
                                customer_name = resolved.get("customer_name") or customer_name
                                if resolved.get("errors"):
                                    logger.info(
                                        "Account resolve partial errors: %s", resolved["errors"]
                                    )

                print(
                    f"[BANK PHOTO] purpose={purpose} channel={channel} "
                    f"nid={'yes' if nid_photo_b64 else 'no'} "
                    f"cbs/hris={'yes' if account_photo_b64 else 'no'} "
                    f"eid={req.eid_number!r} name={customer_name!r}",
                    flush=True,
                )
                if reference_image is not None:
                    print(
                        f"[WS] reference photo decoded shape={reference_image.shape} "
                        f"account_number={account_number} subject={account_id}",
                        flush=True,
                    )

                amount = msg.get("transaction_amount")
                try:
                    amount_f = float(amount) if amount is not None else None
                except (TypeError, ValueError):
                    amount_f = None
                record = create_session_record(
                    account_id=account_id,
                    transaction_id=msg.get("transaction_id"),
                    transaction_amount=amount_f,
                    status=SessionStatus.PROCESSING,
                    purpose=purpose,
                    channel=channel,
                )
                session_id = record["session_id"]
                session_nonce = record["nonce"]
                frames = []
                finishing = False
                prewarm_task = None
                prewarm_frame_count = 0
                allow_step_up = not bool(
                    msg.get("step_up_completed")
                    or msg.get("challenge_round")
                    or msg.get("is_step_up")
                )
                started_at = datetime.now(timezone.utc).timestamp()
                platform = str(msg.get("platform") or "").strip().lower()
                if platform in ("android", "ios"):
                    capture_source = f"sdk_{platform}"
                elif platform == "web":
                    capture_source = "websocket_web"
                else:
                    capture_source = "websocket_live"

                ready_ms = round((time.perf_counter() - prep_t0) * 1000, 1)
                prep_ms = ready_ms
                print(
                    f"[TIMING] ready_ms={ready_ms} (embedding/templates continue in background)",
                    flush=True,
                )
                print(
                    f"[WS] session ready id={session_id} purpose={purpose} "
                    f"channel={channel} allow_step_up={allow_step_up}",
                    flush=True,
                )
                ready_payload = {
                    "type": "ready",
                    "session_id": session_id,
                    "nonce": session_nonce,
                    "purpose": purpose,
                    "channel": channel,
                    "early_seconds": EARLY_FINISH_SECONDS,
                    "max_seconds": MAX_STREAM_SECONDS,
                    "min_frames": MIN_FRAMES,
                    "expires_at": record["expires_at"].isoformat(),
                }
                # Flutter header: only non-empty identity refs
                ready_payload.update(req.identity_header_fields())
                await websocket.send_json(ready_payload)

                async def _bg_prep(
                    img: np.ndarray | None,
                    acct_id: str,
                    acct_num: str,
                    nid_b64: str | None,
                    cbs_b64: str | None,
                    cust_name: str | None,
                    nid_ok: bool,
                    t0: float,
                    do_fm: bool,
                ) -> dict:
                    from app.services.internal_facematch import prepare_account_templates

                    if not do_fm:
                        total_prep = round((time.perf_counter() - t0) * 1000, 1)
                        print(f"[TIMING] prep_bg_done_ms={total_prep} (liveness-only)", flush=True)
                        return {"ok": True, "cbs_faces_detected": 0, "prep_ms": total_prep}
                    if img is not None:
                        embedding = await gpu_client.get_embedding(img)
                        if embedding is None:
                            if SKIP_FACE_MATCH:
                                print("[WS] No face in reference — continuing (SKIP_FACE_MATCH)", flush=True)
                            else:
                                return {"ok": False, "error": "No face in reference photo"}
                        else:
                            print(f"[WS] reference embedding dim={len(embedding)}", flush=True)
                    tmpl = await prepare_account_templates(
                        acct_id,
                        nid_photo_b64=nid_b64,
                        account_photo_b64=cbs_b64,
                        account_number=acct_num if acct_num != "MOBILE_USER" else None,
                        force=False,
                    )
                    cbs_n = int(tmpl.get("cbs_faces_detected") or 0)
                    if tmpl.get("errors"):
                        logger.info("Template prep messages: %s", tmpl["errors"])
                    print(
                        f"[WS] templates cbs={cbs_n} "
                        f"nid={tmpl.get('nid_faces_detected')} cache={tmpl.get('cache_hit')} "
                        f"errors={tmpl.get('errors')}",
                        flush=True,
                    )
                    put_identity_aliases(
                        {
                            "templates_ready": True,
                            "account_id": acct_id,
                            "account_number": acct_num,
                            "customer_name": cust_name,
                            "nid_verified": nid_ok,
                            "nid_photo_b64": nid_b64,
                            "account_photo_b64": cbs_b64,
                            "cbs_faces_detected": cbs_n,
                            "nid_faces_detected": int(tmpl.get("nid_faces_detected") or 0),
                            "template_errors": list(tmpl.get("errors") or []),
                        },
                        account_number=acct_num,
                        subject_id=acct_id,
                    )
                    total_prep = round((time.perf_counter() - t0) * 1000, 1)
                    print(f"[TIMING] prep_bg_done_ms={total_prep}", flush=True)
                    return {
                        "ok": True,
                        "cbs_faces_detected": cbs_n,
                        "prep_ms": total_prep,
                    }

                if prep_bg_task and not prep_bg_task.done():
                    prep_bg_task.cancel()
                prep_bg_task = asyncio.create_task(
                    _bg_prep(
                        reference_image,
                        account_id,
                        account_number,
                        nid_photo_b64,
                        account_photo_b64,
                        customer_name,
                        nid_verified,
                        prep_t0,
                        req.need_facematch,
                    )
                )

            elif mtype == "frame":
                if not session_id:
                    await websocket.send_json({"type": "error", "message": "Call start first"})
                    continue
                try:
                    ensure_session_active(session_id)
                    validate_nonce(session_id, msg.get("nonce"))
                except Exception as e:
                    detail = getattr(e, "detail", str(e))
                    await websocket.send_json({"type": "error", "message": str(detail)})
                    continue
                if len(frames) >= MAX_FRAMES:
                    continue

                if not record_frame_ts(session_id, msg.get("ts")):
                    print("[WS] non-monotonic ts — rejected frame", flush=True)
                    await websocket.send_json({
                        "type": "error",
                        "message": "Frame timestamps must be monotonic",
                    })
                    continue

                frame = _decode_image(msg.get("image_base64") or "")
                if frame is None:
                    print("[WS] frame decode failed — skipped", flush=True)
                    continue
                frames.append(frame)
                if len(frames) == 1 or len(frames) % 10 == 0:
                    print(f"[WS] frames received={len(frames)} last_shape={frame.shape}", flush=True)

                elapsed_ms = 0
                if started_at is not None:
                    elapsed_ms = int((datetime.now(timezone.utc).timestamp() - started_at) * 1000)
                elapsed_s = elapsed_ms / 1000.0
                can_finish = len(frames) >= MIN_FRAMES and elapsed_s >= EARLY_FINISH_SECONDS

                # Overlap PAD with mid-stream so wrap-up can reuse results.
                # Start early (default 2s / 16 frames); do not wait for can_finish.
                if (
                    prewarm_task is None
                    and len(frames) >= PREWARM_MIN_FRAMES
                    and elapsed_s >= PAD_PREWARM_SECONDS
                ):
                    snap = list(frames)
                    prewarm_frame_count = len(snap)
                    prewarm_task = asyncio.create_task(prewarm_pad_checks(snap))
                    print(
                        f"[WS] PAD prewarm start frames={prewarm_frame_count} "
                        f"elapsed_s={elapsed_s:.2f}",
                        flush=True,
                    )

                await websocket.send_json({
                    "type": "progress",
                    "frames": len(frames),
                    "elapsed_ms": elapsed_ms,
                    "can_finish": can_finish,
                })

                if can_finish or (len(frames) >= MIN_FRAMES and elapsed_s >= MAX_STREAM_SECONDS):
                    finishing = True
                    stream_ms = float(elapsed_ms)
                    await websocket.send_json({"type": "status", "message": "Checking…"})
                    ok_prep, cbs_faces_detected, prep_ms = await _await_prep_bg(
                        prep_bg_task,
                        websocket=websocket,
                        cbs_faces_detected=cbs_faces_detected,
                        prep_ms=prep_ms,
                    )
                    prep_bg_task = None
                    if ok_prep:
                        await _finish_verification(
                            websocket,
                            session_id=session_id,
                            account_id=account_id,
                            frames=list(frames),
                            reference_image=reference_image,
                            nid_photo_b64=nid_photo_b64,
                            account_photo_b64=account_photo_b64,
                            customer_name=customer_name,
                            nid_verified=nid_verified,
                            cbs_faces_detected=cbs_faces_detected,
                            allow_step_up=allow_step_up,
                            prewarm_task=prewarm_task,
                            prewarm_frame_count=prewarm_frame_count,
                            stream_ms=stream_ms,
                            prep_ms=prep_ms,
                            capture_source=capture_source,
                            purpose=purpose,
                            channel=channel,
                        )
                    session_id = None
                    session_nonce = None
                    frames = []
                    reference_image = None
                    prewarm_task = None
                    finishing = False

            elif mtype == "end":
                if not session_id:
                    await websocket.send_json({"type": "error", "message": "No active session"})
                    continue
                try:
                    ensure_session_active(session_id)
                    validate_nonce(session_id, msg.get("nonce"))
                except Exception as e:
                    detail = getattr(e, "detail", str(e))
                    await websocket.send_json({"type": "error", "message": str(detail)})
                    continue
                finishing = True
                stream_ms = None
                if started_at is not None:
                    stream_ms = (datetime.now(timezone.utc).timestamp() - started_at) * 1000.0
                await websocket.send_json({"type": "status", "message": "Checking…"})
                ok_prep, cbs_faces_detected, prep_ms = await _await_prep_bg(
                    prep_bg_task,
                    websocket=websocket,
                    cbs_faces_detected=cbs_faces_detected,
                    prep_ms=prep_ms,
                )
                prep_bg_task = None
                if ok_prep:
                    await _finish_verification(
                        websocket,
                        session_id=session_id,
                        account_id=account_id,
                        frames=list(frames),
                        reference_image=reference_image,
                        nid_photo_b64=nid_photo_b64,
                        account_photo_b64=account_photo_b64,
                        customer_name=customer_name,
                        nid_verified=nid_verified,
                        cbs_faces_detected=cbs_faces_detected,
                        allow_step_up=allow_step_up,
                        prewarm_task=prewarm_task,
                        prewarm_frame_count=prewarm_frame_count,
                        stream_ms=stream_ms,
                        prep_ms=prep_ms,
                        capture_source=capture_source,
                        purpose=purpose,
                        channel=channel,
                    )
                session_id = None
                session_nonce = None
                frames = []
                reference_image = None
                prewarm_task = None
                finishing = False

            elif mtype == "ping":
                await websocket.send_json({"type": "pong"})

            else:
                await websocket.send_json({"type": "error", "message": f"Unknown type: {mtype}"})

    except WebSocketDisconnect:
        logger.info("Live WS client disconnected session=%s", session_id)
        print(f"[WS] disconnect session={session_id}", flush=True)
        if session_id:
            consume_session(session_id)
    except Exception as e:
        logger.exception("Live WS error")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
        if session_id:
            consume_session(session_id)
