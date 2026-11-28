"""Training sample storage in PostgreSQL (no local folder dependency)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


async def ensure_training_tables(conn) -> None:
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS training_sessions (
            id SERIAL PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            account_id VARCHAR(64) NOT NULL,
            source VARCHAR(64),
            auto_label VARCHAR(16),
            label VARCHAR(16),
            temporal_label VARCHAR(16),
            result JSONB,
            face_match_meta JSONB,
            frame_count INT,
            used_in_training_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    await conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_training_sessions_label
        ON training_sessions (label);
    """)
    await conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_training_sessions_unused
        ON training_sessions (used_in_training_at)
        WHERE used_in_training_at IS NULL;
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS training_images (
            id SERIAL PRIMARY KEY,
            session_pk INT REFERENCES training_sessions(id) ON DELETE CASCADE,
            kind VARCHAR(32) NOT NULL,
            frame_index INT,
            blur_score DOUBLE PRECISION,
            width INT,
            height INT,
            image_jpeg BYTEA NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    await conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_training_images_session
        ON training_images (session_pk);
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS training_videos (
            id SERIAL PRIMARY KEY,
            session_pk INT REFERENCES training_sessions(id) ON DELETE CASCADE,
            kind VARCHAR(32) NOT NULL,
            fps INT,
            frame_count INT,
            video_mp4 BYTEA NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    # Permanent "this session has influenced a model" mark. Unlike
    # used_in_training_at it is never reset by relabeling, so evaluation can
    # always exclude anything a model has seen.
    await conn.execute("""
        ALTER TABLE training_sessions
        ADD COLUMN IF NOT EXISTS ever_trained_at TIMESTAMPTZ;
    """)
    await conn.execute("""
        UPDATE training_sessions SET ever_trained_at = used_in_training_at
        WHERE ever_trained_at IS NULL AND used_in_training_at IS NOT NULL;
    """)
    # label defaults to auto_label (the system's own verdict, which only says
    # "spoof" when the screen heuristic fired). Only rows a human has set or
    # confirmed carry label_reviewed_at; training and evaluation use those.
    await conn.execute("""
        ALTER TABLE training_sessions
        ADD COLUMN IF NOT EXISTS label_reviewed_at TIMESTAMPTZ;
    """)
    await conn.execute("""
        UPDATE training_sessions SET label_reviewed_at = created_at
        WHERE label_reviewed_at IS NULL AND label IS DISTINCT FROM auto_label;
    """)
    # Person-level held-out set. Any account listed here is reserved for
    # evaluation: none of its sessions (past or future) may be used to train.
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS eval_holdout_accounts (
            account_id VARCHAR(64) PRIMARY KEY,
            split VARCHAR(32) NOT NULL DEFAULT 'test',
            note TEXT,
            frozen_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            id SERIAL PRIMARY KEY,
            model_name VARCHAR(64) NOT NULL,
            sample_count INT,
            metrics JSONB,
            notes TEXT,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)


def encode_jpeg(image: np.ndarray, quality: int = 90, max_long: int = 960) -> bytes:
    img = image
    if img is not None and getattr(img, "size", 0) > 0 and max_long > 0:
        h, w = img.shape[:2]
        long = max(h, w)
        if long > max_long:
            scale = max_long / float(long)
            img = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def encode_mp4(frames: list[np.ndarray], fps: int = 8, max_long: int = 720) -> bytes:
    import tempfile
    from pathlib import Path

    if not frames:
        return b""
    scaled: list[np.ndarray] = []
    for fr in frames:
        h, w = fr.shape[:2]
        long = max(h, w)
        if max_long > 0 and long > max_long:
            scale = max_long / float(long)
            fr = cv2.resize(
                fr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        scaled.append(fr)
    h, w = scaled[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in scaled:
        if fr.shape[0] != h or fr.shape[1] != w:
            fr = cv2.resize(fr, (w, h))
        writer.write(fr)
    writer.release()
    data = Path(path).read_bytes()
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:
        pass
    return data


def _read_mp4_bgr_frames(mp4_bytes: bytes, max_side: int = 480) -> tuple[list[np.ndarray], float]:
    """Decode OpenCV mp4v bytes → list of BGR frames + source fps."""
    import tempfile
    from pathlib import Path

    if not mp4_bytes:
        return [], 8.0

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(mp4_bytes)
        path = f.name

    frames: list[np.ndarray] = []
    src_fps = 8.0
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return [], 8.0
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 8.0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            scale = min(1.0, float(max_side) / float(max(h, w)))
            if scale < 1.0:
                fr = cv2.resize(fr, (max(1, int(w * scale)), max(1, int(h * scale))))
            frames.append(fr)
        cap.release()
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass
    return frames, src_fps


def mp4_to_jpeg_contact_sheet(mp4_bytes: bytes, *, max_side: int = 480, cols: int = 4) -> bytes:
    """OpenCV-only fallback preview when Pillow is unavailable."""
    frames, _ = _read_mp4_bgr_frames(mp4_bytes, max_side=max_side)
    if not frames:
        return b""
    # Sparse sample so the sheet stays readable
    step = max(1, len(frames) // 12)
    sample = frames[::step][:12]
    h, w = sample[0].shape[:2]
    cols = max(1, min(cols, len(sample)))
    rows = (len(sample) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, fr in enumerate(sample):
        r, c = divmod(i, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return bytes(buf) if ok else b""


def mp4_to_animated_webp(
    mp4_bytes: bytes,
    *,
    fps: int | None = None,
    max_side: int = 480,
    quality: int = 72,
) -> bytes:
    """Re-encode OpenCV mp4v clips to animated WebP for browser playback."""
    import io

    try:
        from PIL import Image
    except ImportError:
        logger.warning("Pillow missing — cannot build animated WebP preview")
        return b""

    frames, src_fps = _read_mp4_bgr_frames(mp4_bytes, max_side=max_side)
    if not frames:
        return b""

    out_fps = int(fps) if fps else max(1, int(round(src_fps)))
    pil_frames = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames]

    buf = io.BytesIO()
    duration_ms = max(40, int(round(1000.0 / max(out_fps, 1))))
    pil_frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        quality=quality,
        method=4,
    )
    return buf.getvalue()


async def store_training_session(
    *,
    session_id: str,
    account_id: str,
    source: str,
    frames: list[np.ndarray],
    reference_image: np.ndarray | None,
    face_match_frame: np.ndarray | None,
    face_match_meta: dict,
    result: dict,
    auto_label: str,
    temporal_label: str,
    nid_image: np.ndarray | None = None,
    cbs_image: np.ndarray | None = None,
) -> Optional[int]:
    """Insert one training session + images + video into Postgres. Returns session PK."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        logger.warning("DB unavailable — cannot store training session")
        return None

    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO training_sessions
                    (session_id, account_id, source, auto_label, label, temporal_label,
                     result, face_match_meta, frame_count)
                VALUES ($1,$2,$3,$4,$4,$5,$6::jsonb,$7::jsonb,$8)
                RETURNING id
                """,
                session_id,
                account_id,
                source,
                auto_label,
                temporal_label,
                json.dumps(result, default=str),
                json.dumps(face_match_meta, default=str),
                len(frames),
            )
            pk = int(row["id"])

            async def _ins_image(kind: str, img: np.ndarray, idx: int | None = None, blur: float | None = None):
                if img is None or img.size == 0:
                    return
                # Encode off the event loop — full-res phone frames were stalling verify.
                jpeg = await asyncio.to_thread(encode_jpeg, img)
                h, w = img.shape[:2]
                # Persist dimensions after the same long-side cap used by encode_jpeg.
                long = max(h, w)
                if long > 960:
                    scale = 960 / float(long)
                    w, h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                await conn.execute(
                    """
                    INSERT INTO training_images
                        (session_pk, kind, frame_index, blur_score, width, height, image_jpeg)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    pk, kind, idx, blur, w, h, jpeg,
                )

            if reference_image is not None:
                await _ins_image("reference", reference_image)
            if face_match_frame is not None:
                await _ins_image(
                    "face_match",
                    face_match_frame,
                    face_match_meta.get("frame_index"),
                    face_match_meta.get("blur_score"),
                )
            if nid_image is not None:
                await _ins_image("nid", nid_image)
            if cbs_image is not None:
                await _ins_image("cbs_sign", cbs_image)

            # Keep a sparse set of frames for FAS training (not every frame)
            if frames:
                step = max(1, len(frames) // 12)
                for i, fr in enumerate(frames[::step][:12]):
                    await _ins_image("frame", fr, i * step)

            video_bytes = await asyncio.to_thread(encode_mp4, frames, 8)
            if video_bytes:
                await conn.execute(
                    """
                    INSERT INTO training_videos (session_pk, kind, fps, frame_count, video_mp4)
                    VALUES ($1,'clip',8,$2,$3)
                    """,
                    pk, len(frames), video_bytes,
                )

    print(
        f"[TRAINING-DB] stored session_pk={pk} session={session_id} "
        f"label={auto_label}/{temporal_label} frames={len(frames)} "
        f"nid={'yes' if nid_image is not None else 'no'} "
        f"cbs={'yes' if cbs_image is not None else 'no'}",
        flush=True,
    )
    logger.info("Stored training session pk=%s label=%s", pk, auto_label)
    return pk


def _command_rowcount(status: str) -> int:
    """Parse asyncpg command status like 'DELETE 1' / 'UPDATE 0' → affected rows."""
    try:
        return int(str(status).rsplit(" ", 1)[-1])
    except (TypeError, ValueError, IndexError):
        return 0


async def set_session_label(session_id: str, label: str) -> bool:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return False
    label = label.lower().strip()
    if label not in ("real", "spoof"):
        raise ValueError("label must be real or spoof")
    temporal = "fake" if label == "spoof" else "real"
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE training_sessions
            SET label=$2, temporal_label=$3, used_in_training_at=NULL,
                label_reviewed_at=NOW()
            WHERE session_id=$1
            """,
            session_id, label, temporal,
        )
    return _command_rowcount(result) >= 1


async def set_session_label_by_pk(session_pk: int, label: str) -> bool:
    """Relabel a specific training row (session_id is not unique)."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return False
    label = label.lower().strip()
    if label not in ("real", "spoof"):
        raise ValueError("label must be real or spoof")
    temporal = "fake" if label == "spoof" else "real"
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE training_sessions
            SET label=$2, temporal_label=$3, used_in_training_at=NULL,
                label_reviewed_at=NOW()
            WHERE id=$1
            """,
            session_pk, label, temporal,
        )
    return _command_rowcount(result) == 1


async def delete_session_by_pk(session_pk: int) -> bool:
    """Hard-delete a training session (images/videos cascade)."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return False
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM training_sessions WHERE id=$1",
            session_pk,
        )
    return _command_rowcount(result) == 1


async def set_session_labels_bulk(session_pks: list[int], label: str) -> int:
    """Relabel many training rows. Returns number of rows updated."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available or not session_pks:
        return 0
    label = label.lower().strip()
    if label not in ("real", "spoof"):
        raise ValueError("label must be real or spoof")
    temporal = "fake" if label == "spoof" else "real"
    # Cap batch size for safety
    pks = [int(x) for x in session_pks[:200]]
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE training_sessions
            SET label=$2, temporal_label=$3, used_in_training_at=NULL,
                label_reviewed_at=NOW()
            WHERE id = ANY($1::int[])
            """,
            pks,
            label,
            temporal,
        )
    return _command_rowcount(result)


async def delete_sessions_bulk(session_pks: list[int]) -> int:
    """Hard-delete many training sessions. Returns number deleted."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available or not session_pks:
        return 0
    pks = [int(x) for x in session_pks[:200]]
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM training_sessions WHERE id = ANY($1::int[])",
            pks,
        )
    return _command_rowcount(result)


def wall_ms_from_result(result: Any) -> float | None:
    if not isinstance(result, dict):
        return None
    timing = result.get("timing") or {}
    if not isinstance(timing, dict):
        return None
    parts = []
    for k in ("prep_ms", "stream_ms", "pipeline_ms"):
        v = timing.get(k)
        if isinstance(v, (int, float)):
            parts.append(float(v))
    if not parts:
        return None
    return sum(parts)


def timing_batch(wall_ms: float | None) -> str:
    """Human-facing latency bucket for ops review."""
    if wall_ms is None:
        return "unknown"
    sec = wall_ms / 1000.0
    if sec <= 8.0:
        return "perfect"
    if sec <= 10.0:
        return "good"
    if sec <= 12.0:
        return "acceptable"
    if sec <= 15.0:
        return "slow"
    return "too_long"


def _row_summary(row) -> dict[str, Any]:
    result = row["result"]
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except Exception:
            result = {}
    if not isinstance(result, dict):
        result = {}
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    wall = wall_ms_from_result(result)
    return {
        "pk": row["id"],
        "session_id": row["session_id"],
        "account_id": row["account_id"],
        "source": row["source"],
        "auto_label": row["auto_label"],
        "label": row["label"],
        "temporal_label": row["temporal_label"],
        "frame_count": row["frame_count"],
        "used_in_training_at": row["used_in_training_at"].isoformat()
        if row["used_in_training_at"]
        else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "is_approved": result.get("is_approved"),
        "liveness": result.get("liveness"),
        "reason_codes": result.get("reason_codes") or [],
        "customer_name": result.get("customer_name"),
        "spatial_liveness_score": result.get("spatial_liveness_score"),
        "temporal_liveness_score": result.get("temporal_liveness_score"),
        "screen_spoof_score": result.get("screen_spoof_score"),
        "face_match": result.get("face_match"),
        "nid_photo_match": result.get("nid_photo_match"),
        "account_photo_match": result.get("account_photo_match"),
        "capture_trust": result.get("capture_trust"),
        "timing": timing,
        "wall_ms": wall,
        "wall_sec": round(wall / 1000.0, 2) if wall is not None else None,
        "timing_batch": timing_batch(wall),
        "image_count": int(row["image_count"]) if "image_count" in row.keys() else None,
        "has_video": bool(row["has_video"]) if "has_video" in row.keys() else None,
    }


_WALL_MS_SQL = """(
  COALESCE((ts.result->'timing'->>'prep_ms')::double precision, 0)
  + COALESCE((ts.result->'timing'->>'stream_ms')::double precision, 0)
  + COALESCE((ts.result->'timing'->>'pipeline_ms')::double precision, 0)
)"""


def _batch_sql_clause(batch: str) -> str | None:
    b = batch.lower().strip()
    wall = _WALL_MS_SQL
    has_timing = (
        f"(ts.result->'timing' ? 'prep_ms' OR ts.result->'timing' ? 'stream_ms' "
        f"OR ts.result->'timing' ? 'pipeline_ms')"
    )
    if b == "unknown":
        return f"NOT {has_timing}"
    if b == "perfect":
        return f"{has_timing} AND {wall} <= 8000"
    if b == "good":
        return f"{has_timing} AND {wall} > 8000 AND {wall} <= 10000"
    if b == "acceptable":
        return f"{has_timing} AND {wall} > 10000 AND {wall} <= 12000"
    if b == "slow":
        return f"{has_timing} AND {wall} > 12000 AND {wall} <= 15000"
    if b == "too_long":
        return f"{has_timing} AND {wall} > 15000"
    return None


async def list_training_sessions(
    *,
    limit: int = 50,
    offset: int = 0,
    label: str | None = None,
    approved: bool | None = None,
    batch: str | None = None,
    account_id: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return {"available": False, "total": 0, "items": []}

    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    clauses = ["TRUE"]
    args: list[Any] = []
    idx = 1

    def p(val: Any) -> str:
        nonlocal idx
        args.append(val)
        s = f"${idx}"
        idx += 1
        return s

    if label:
        lab = label.lower().strip()
        if lab == "null":
            clauses.append("ts.label IS NULL")
        elif lab in ("real", "spoof"):
            clauses.append(f"ts.label = {p(lab)}")
    if approved is True:
        clauses.append("(ts.result->>'is_approved') = 'true'")
    elif approved is False:
        clauses.append("(ts.result->>'is_approved') = 'false'")
    if account_id:
        clauses.append(f"ts.account_id = {p(account_id.strip())}")
    if q:
        qq = f"%{q.strip()}%"
        clauses.append(
            f"(ts.session_id ILIKE {p(qq)} OR ts.account_id ILIKE {p(qq)} "
            f"OR COALESCE(ts.result->>'customer_name','') ILIKE {p(qq)})"
        )
    if batch:
        batch_clause = _batch_sql_clause(batch)
        if batch_clause:
            clauses.append(batch_clause)

    where = " AND ".join(clauses)
    pool = await get_pool()
    async with pool.acquire() as conn:
        total = await conn.fetchval(
            f"SELECT COUNT(*) FROM training_sessions ts WHERE {where}",
            *args,
        )
        rows = await conn.fetch(
            f"""
            SELECT ts.*,
                   (SELECT COUNT(*) FROM training_images ti WHERE ti.session_pk = ts.id) AS image_count,
                   EXISTS(
                     SELECT 1 FROM training_videos tv WHERE tv.session_pk = ts.id
                   ) AS has_video
            FROM training_sessions ts
            WHERE {where}
            ORDER BY ts.id DESC
            LIMIT {p(limit)} OFFSET {p(offset)}
            """,
            *args,
        )

    return {
        "available": True,
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [_row_summary(r) for r in rows],
    }


async def get_result_by_session_id(session_id: str) -> dict[str, Any] | None:
    """Return stored verification result JSON for a session_id, if any."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available or not session_id:
        return None
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT result FROM training_sessions
            WHERE session_id = $1
            ORDER BY id DESC
            LIMIT 1
            """,
            session_id,
        )
    if not row or not row["result"]:
        return None
    res = row["result"]
    if isinstance(res, str):
        res = json.loads(res)
    if isinstance(res, dict):
        res.setdefault("session_id", session_id)
        return res
    return None


async def get_training_session(session_pk: int) -> dict[str, Any] | None:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return None
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT ts.*,
                   (SELECT COUNT(*) FROM training_images ti WHERE ti.session_pk = ts.id) AS image_count,
                   EXISTS(
                     SELECT 1 FROM training_videos tv WHERE tv.session_pk = ts.id
                   ) AS has_video
            FROM training_sessions ts
            WHERE ts.id = $1
            """,
            session_pk,
        )
        if not row:
            return None
        summary = _row_summary(row)
        result = row["result"]
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except Exception:
                result = {}
        images = await conn.fetch(
            """
            SELECT id, kind, frame_index, blur_score, width, height, created_at
            FROM training_images
            WHERE session_pk = $1
            ORDER BY
              CASE kind
                WHEN 'nid' THEN 0
                WHEN 'cbs_sign' THEN 1
                WHEN 'reference' THEN 2
                WHEN 'face_match' THEN 3
                WHEN 'frame' THEN 4
                ELSE 5
              END,
              frame_index NULLS LAST,
              id
            """,
            session_pk,
        )
        videos = await conn.fetch(
            """
            SELECT id, kind, fps, frame_count, created_at,
                   octet_length(video_mp4) AS size_bytes
            FROM training_videos
            WHERE session_pk = $1
            ORDER BY id
            """,
            session_pk,
        )
    summary["result"] = result if isinstance(result, dict) else {}
    fmm = row["face_match_meta"]
    if isinstance(fmm, str):
        try:
            fmm = json.loads(fmm)
        except Exception:
            fmm = {}
    summary["face_match_meta"] = fmm if isinstance(fmm, dict) else fmm
    summary["images"] = [
        {
            "id": i["id"],
            "kind": i["kind"],
            "frame_index": i["frame_index"],
            "blur_score": i["blur_score"],
            "width": i["width"],
            "height": i["height"],
            "created_at": i["created_at"].isoformat() if i["created_at"] else None,
        }
        for i in images
    ]
    summary["videos"] = [
        {
            "id": v["id"],
            "kind": v["kind"],
            "fps": v["fps"],
            "frame_count": v["frame_count"],
            "size_bytes": v["size_bytes"],
            "created_at": v["created_at"].isoformat() if v["created_at"] else None,
        }
        for v in videos
    ]
    return summary


async def get_training_image_bytes(session_pk: int, image_id: int) -> bytes | None:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return None
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT image_jpeg FROM training_images
            WHERE id = $1 AND session_pk = $2
            """,
            image_id,
            session_pk,
        )
    if not row:
        return None
    return bytes(row["image_jpeg"])


async def get_training_video_bytes(session_pk: int, video_id: int | None = None) -> bytes | None:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return None
    pool = await get_pool()
    async with pool.acquire() as conn:
        if video_id is not None:
            row = await conn.fetchrow(
                """
                SELECT video_mp4 FROM training_videos
                WHERE id = $1 AND session_pk = $2
                """,
                video_id,
                session_pk,
            )
        else:
            row = await conn.fetchrow(
                """
                SELECT video_mp4 FROM training_videos
                WHERE session_pk = $1
                ORDER BY id DESC
                LIMIT 1
                """,
                session_pk,
            )
    if not row:
        return None
    return bytes(row["video_mp4"])


async def admin_dashboard_stats() -> dict[str, Any]:
    base = await training_stats()
    if not base.get("available"):
        return base
    from app.db.pgvector import get_pool

    pool = await get_pool()
    async with pool.acquire() as conn:
        approved = await conn.fetchval(
            "SELECT COUNT(*) FROM training_sessions WHERE (result->>'is_approved') = 'true'"
        )
        rejected = await conn.fetchval(
            "SELECT COUNT(*) FROM training_sessions WHERE (result->>'is_approved') = 'false'"
        )
        recent = await conn.fetch(
            """
            SELECT result FROM training_sessions
            ORDER BY id DESC
            LIMIT 200
            """
        )
    batches: dict[str, int] = {
        "perfect": 0,
        "good": 0,
        "acceptable": 0,
        "slow": 0,
        "too_long": 0,
        "unknown": 0,
    }
    walls = []
    for r in recent:
        result = r["result"]
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except Exception:
                result = {}
        wall = wall_ms_from_result(result if isinstance(result, dict) else {})
        b = timing_batch(wall)
        batches[b] = batches.get(b, 0) + 1
        if wall is not None:
            walls.append(wall)
    base["approved"] = approved
    base["rejected"] = rejected
    base["timing_batches_recent"] = batches
    base["avg_wall_sec_recent"] = (
        round((sum(walls) / len(walls)) / 1000.0, 2) if walls else None
    )
    return base


async def production_bar() -> dict[str, Any]:
    """Checklist for go-live. Status is computed where possible; the rest stay open."""
    import os

    require_screen = os.getenv("REQUIRE_SCREEN", "true").strip().lower() in (
        "1", "true", "yes", "on",
    )
    bg_train = os.getenv("BACKGROUND_TRAINING", "false").strip().lower() in (
        "1", "true", "yes", "on",
    )
    recent = await list_training_sessions(limit=10, offset=0)
    items_recent = recent.get("items") or []
    walls = [i.get("wall_sec") for i in items_recent if i.get("wall_sec") is not None]
    under8 = sum(1 for w in walls if w <= 8.0)
    mostly_fast = len(walls) >= 10 and under8 >= 8

    logs = []
    for i in items_recent:
        t = i.get("timing") or {}
        logs.append({
            "pk": i.get("pk"),
            "created_at": i.get("created_at"),
            "source": i.get("source"),
            "account_id": i.get("account_id"),
            "approved": i.get("is_approved"),
            "label": i.get("label"),
            "wall_sec": i.get("wall_sec"),
            "timing_batch": i.get("timing_batch"),
            "reason_codes": i.get("reason_codes") or [],
            "prep_ms": t.get("prep_ms"),
            "stream_ms": t.get("stream_ms"),
            "pipeline_ms": t.get("pipeline_ms"),
            "spatial_ms": t.get("spatial_ms"),
            "temporal_ms": t.get("temporal_ms"),
            "facematch_ms": t.get("facematch_ms"),
            "screen_ms": t.get("screen_ms"),
            "line": (
                f"pk={i.get('pk')} src={i.get('source')} wall={i.get('wall_sec')}s "
                f"batch={i.get('timing_batch')} approved={i.get('is_approved')} "
                f"prep={t.get('prep_ms')} stream={t.get('stream_ms')} "
                f"pipe={t.get('pipeline_ms')} reasons={i.get('reason_codes') or []}"
            ),
        })

    audit_path = Path(__file__).resolve().parents[3] / "docs" / "locked_audit_report.json"
    audit_status = "open"
    audit_evidence = "Not run yet — next item to close."
    if audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            far = audit.get("FAR")
            frr = audit.get("FRR")
            ship = bool(audit.get("ship"))
            audit_status = "pass" if ship else "fail"
            audit_evidence = (
                f"pack={audit.get('pack')} FAR={far} ({audit.get('false_accepts')}/"
                f"{audit.get('n_replay')}) FRR={frr} ({audit.get('false_rejects')}/"
                f"{audit.get('n_live')}) ship={ship}"
            )
        except Exception as e:
            audit_status = "fail"
            audit_evidence = f"report unreadable: {e}"

    checklist = [
        {
            "id": "screen_required",
            "title": "Keep screen replay required",
            "detail": "Do not ship on the UAD / spatial score alone. REQUIRE_SCREEN must stay on.",
            "status": "pass" if require_screen else "fail",
            "evidence": f"REQUIRE_SCREEN={str(require_screen).lower()}",
        },
        {
            "id": "far_frr_pack",
            "title": "Fixed live + replay audit after the promoted finetune",
            "detail": "Ship only if replay FAR and live FRR meet the bank limits on a locked pack.",
            "status": audit_status,
            "evidence": audit_evidence,
        },
        {
            "id": "ten_live_under_8s",
            "title": "10 consecutive live runs mostly under 8s",
            "detail": "prepareIdentity must already be called. At least 8 of the last 10 timed sessions ≤ 8s.",
            "status": "pass" if mostly_fast else "fail",
            "evidence": f"{under8}/{len(walls)} of last {len(walls)} timed sessions ≤ 8s",
        },
        {
            "id": "freeze_weights",
            "title": "Freeze weights and keep labeling off the hot path",
            "detail": "Keep a previous-weights rollback. Do not auto-train from human labels until the audit passes.",
            "status": "pass" if not bg_train else "fail",
            "evidence": f"BACKGROUND_TRAINING={str(bg_train).lower()}",
        },
        {
            "id": "sdk_parity",
            "title": "SDK path matches web latency",
            "detail": "App SDKs must prefetch identity and stop frames on can_finish. Web is fast; SDK rebuild required.",
            "status": "open",
            "evidence": "Android now stops on can_finish and prefetches identity. Rebuild the SDK and retest.",
        },
    ]
    return {
        "ready": all(c["status"] == "pass" for c in checklist),
        "checklist": checklist,
        "logs": logs,
    }


async def fetch_untrained_batch(limit: int = 64) -> list[dict[str, Any]]:
    """Return untrained sessions with face_match / frame images for fine-tuning."""
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return []
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, session_id, label, temporal_label
            FROM training_sessions
            WHERE used_in_training_at IS NULL
              AND label IN ('real','spoof')
              AND label_reviewed_at IS NOT NULL
              AND account_id NOT IN (SELECT account_id FROM eval_holdout_accounts)
            ORDER BY id ASC
            LIMIT $1
            """,
            limit,
        )
        batch = []
        for r in rows:
            # Only live capture frames. 'reference' is the bank/NID photo and
            # must never be labeled with the session's live/spoof label;
            # 'face_match' duplicates a frame already in 'frame'.
            imgs = await conn.fetch(
                """
                SELECT kind, image_jpeg FROM training_images
                WHERE session_pk=$1 AND kind = 'frame'
                ORDER BY id ASC
                """,
                r["id"],
            )
            batch.append({
                "id": r["id"],
                "session_id": r["session_id"],
                "label": r["label"],
                "temporal_label": r["temporal_label"],
                "images": [{"kind": i["kind"], "jpeg": bytes(i["image_jpeg"])} for i in imgs],
            })
        return batch


async def mark_trained(session_pks: list[int], metrics: dict | None = None) -> None:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available or not session_pks:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE training_sessions
            SET used_in_training_at=NOW(),
                ever_trained_at=COALESCE(ever_trained_at, NOW())
            WHERE id = ANY($1::int[])
            """,
            session_pks,
        )
        await conn.execute(
            """
            INSERT INTO training_runs (model_name, sample_count, metrics, started_at, finished_at, notes)
            VALUES ('swin_uad_incremental', $1, $2::jsonb, NOW(), NOW(), 'background worker')
            """,
            len(session_pks),
            json.dumps(metrics or {}, default=str),
        )


async def training_stats() -> dict:
    from app.db.pgvector import get_pool, _db_available

    if not _db_available:
        return {"available": False}
    pool = await get_pool()
    async with pool.acquire() as conn:
        total = await conn.fetchval("SELECT COUNT(*) FROM training_sessions")
        by_label = await conn.fetch(
            "SELECT label, COUNT(*) c FROM training_sessions GROUP BY label ORDER BY 1"
        )
        unused = await conn.fetchval(
            "SELECT COUNT(*) FROM training_sessions WHERE used_in_training_at IS NULL"
        )
        imgs = await conn.fetchval("SELECT COUNT(*) FROM training_images")
        vids = await conn.fetchval("SELECT COUNT(*) FROM training_videos")
    return {
        "available": True,
        "sessions": total,
        "unused": unused,
        "images": imgs,
        "videos": vids,
        "by_label": {r["label"]: r["c"] for r in by_label},
    }
