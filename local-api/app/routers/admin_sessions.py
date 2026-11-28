"""Admin panel API: session review, media, timing batches, relabel."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from app.db import training_store
from app.security.auth import require_admin

router = APIRouter(prefix="/admin", tags=["admin-sessions"])


class LabelRequest(BaseModel):
    label: str  # real | spoof


class BulkLabelRequest(BaseModel):
    pks: list[int]
    label: str  # real | spoof


class BulkDeleteRequest(BaseModel):
    pks: list[int]


@router.get("/dashboard")
async def dashboard(_auth: dict = Depends(require_admin)):
    return await training_store.admin_dashboard_stats()


@router.get("/production-bar")
async def production_bar(_auth: dict = Depends(require_admin)):
    return await training_store.production_bar()


@router.get("/sessions")
async def list_sessions(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    label: str | None = None,
    approved: bool | None = None,
    batch: str | None = None,
    account_id: str | None = None,
    q: str | None = None,
    _auth: dict = Depends(require_admin),
):
    return await training_store.list_training_sessions(
        limit=limit,
        offset=offset,
        label=label,
        approved=approved,
        batch=batch,
        account_id=account_id,
        q=q,
    )


@router.post("/sessions/bulk-label")
async def bulk_relabel(
    body: BulkLabelRequest,
    _auth: dict = Depends(require_admin),
):
    if not body.pks:
        raise HTTPException(status_code=400, detail="pks required")
    try:
        updated = await training_store.set_session_labels_bulk(body.pks, body.label)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {
        "updated": updated,
        "label": body.label.lower().strip(),
        "requested": len(body.pks),
    }


@router.post("/sessions/bulk-delete")
async def bulk_delete(
    body: BulkDeleteRequest,
    _auth: dict = Depends(require_admin),
):
    if not body.pks:
        raise HTTPException(status_code=400, detail="pks required")
    deleted = await training_store.delete_sessions_bulk(body.pks)
    return {"deleted": deleted, "requested": len(body.pks)}


@router.get("/sessions/{session_pk}")
async def get_session(session_pk: int, _auth: dict = Depends(require_admin)):
    detail = await training_store.get_training_session(session_pk)
    if not detail:
        raise HTTPException(status_code=404, detail="Session not found")
    return detail


@router.post("/sessions/{session_pk}/label")
async def relabel_session(
    session_pk: int,
    body: LabelRequest,
    _auth: dict = Depends(require_admin),
):
    """Correct human training label (real ↔ spoof) for a specific row."""
    try:
        ok = await training_store.set_session_label_by_pk(session_pk, body.label)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "pk": session_pk,
        "label": body.label.lower().strip(),
        "ok": True,
    }


@router.delete("/sessions/{session_pk}")
async def delete_session(session_pk: int, _auth: dict = Depends(require_admin)):
    """Remove a bad/noisy session from the training set (cascade images + video)."""
    ok = await training_store.delete_session_by_pk(session_pk)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"pk": session_pk, "deleted": True}


@router.get("/sessions/{session_pk}/images/{image_id}")
async def get_image(
    session_pk: int,
    image_id: int,
    _auth: dict = Depends(require_admin),
):
    data = await training_store.get_training_image_bytes(session_pk, image_id)
    if not data:
        raise HTTPException(status_code=404, detail="Image not found")
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.get("/sessions/{session_pk}/video")
async def get_video(
    session_pk: int,
    video_id: int | None = None,
    as_format: str = Query(
        "webp",
        alias="format",
        description="webp (browser) or mp4 (original)",
    ),
    _auth: dict = Depends(require_admin),
):
    import asyncio

    data = await training_store.get_training_video_bytes(session_pk, video_id)
    if not data:
        raise HTTPException(status_code=404, detail="Video not found")

    fmt = (as_format or "webp").lower().strip()
    if fmt in ("mp4", "raw", "original"):
        return Response(
            content=data,
            media_type="video/mp4",
            headers={
                "Cache-Control": "private, max-age=300",
                "Content-Disposition": f'inline; filename="session-{session_pk}.mp4"',
            },
        )

    # Stored clips are OpenCV mp4v — not playable in Chrome/Edge. Convert for preview.
    webp = await asyncio.to_thread(training_store.mp4_to_animated_webp, data)
    if webp:
        return Response(
            content=webp,
            media_type="image/webp",
            headers={
                "Cache-Control": "private, max-age=300",
                "Content-Disposition": f'inline; filename="session-{session_pk}.webp"',
            },
        )

    # Pillow missing or decode failed — still show a static contact sheet.
    sheet = await asyncio.to_thread(training_store.mp4_to_jpeg_contact_sheet, data)
    if not sheet:
        raise HTTPException(
            status_code=500,
            detail="Could not convert video for browser playback",
        )
    return Response(
        content=sheet,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, max-age=300",
            "Content-Disposition": f'inline; filename="session-{session_pk}.jpg"',
        },
    )
