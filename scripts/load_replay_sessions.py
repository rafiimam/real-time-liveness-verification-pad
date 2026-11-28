"""Replay the newest stored sessions through the verify pipeline at once.

Does not write new training rows (SAVE_TRAINING_DATA=false).
"""

from __future__ import annotations

import asyncio
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
load_dotenv(ROOT / "local-api" / ".env")
os.environ["SAVE_TRAINING_DATA"] = "false"


def _frames_from_mp4(data: bytes, max_frames: int = 20) -> list[np.ndarray]:
    if not data:
        return []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(data)
        path = f.name
    frames: list[np.ndarray] = []
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, total // max_frames) if total > max_frames else 1
        i = 0
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append(fr)
            i += 1
        cap.release()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return frames


async def _load_sessions(n: int) -> list[dict]:
    import asyncpg

    conn = await asyncpg.connect(os.getenv("DATABASE_URL"))
    rows = await conn.fetch(
        """
        SELECT ts.id, ts.session_id, ts.account_id,
               ts.result->>'customer_name' AS customer_name,
               tv.video_mp4
        FROM training_sessions ts
        JOIN training_videos tv ON tv.session_pk = ts.id
        ORDER BY ts.id DESC
        LIMIT $1
        """,
        n,
    )
    await conn.close()
    out = []
    for r in rows:
        frames = _frames_from_mp4(bytes(r["video_mp4"]), max_frames=20)
        if len(frames) < 8:
            print(f"skip pk={r['id']} frames={len(frames)}", flush=True)
            continue
        out.append(
            {
                "pk": r["id"],
                "session_id": f"load-{r['id']}-{int(time.time())}",
                "account_id": r["account_id"],
                "customer_name": r["customer_name"],
                "frames": frames,
            }
        )
    return out


async def _run_one(item: dict) -> dict:
    from app.services.orchestrator import run_verification_pipeline

    t0 = time.perf_counter()
    try:
        result = await run_verification_pipeline(
            session_id=item["session_id"],
            account_id=item["account_id"],
            frames=item["frames"],
            video_bytes=b"live-ws-stream",
            source="load_replay",
            customer_name=item.get("customer_name"),
            allow_step_up=False,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "pk": item["pk"],
            "ok": True,
            "ms": round(elapsed, 1),
            "approved": result.is_approved,
            "liveness": result.liveness,
            "reasons": result.reason_codes,
            "timing": result.timing or {},
        }
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "pk": item["pk"],
            "ok": False,
            "ms": round(elapsed, 1),
            "error": f"{type(e).__name__}: {e}",
        }


def _summary(n: int, results: list[dict], wall_s: float) -> None:
    ok = [r for r in results if r.get("ok")]
    bad = [r for r in results if not r.get("ok")]
    times = sorted(r["ms"] for r in ok)
    approved = sum(1 for r in ok if r.get("approved"))

    def pct(p: float) -> float | None:
        if not times:
            return None
        i = min(len(times) - 1, max(0, int(round((p / 100) * (len(times) - 1)))))
        return times[i]

    print(f"\n=== LOAD {n} ===", flush=True)
    print(
        f"requested={n} ran={len(results)} ok={len(ok)} errors={len(bad)} "
        f"approved={approved} rejected={len(ok) - approved}",
        flush=True,
    )
    print(f"wall_s={wall_s:.2f} throughput={len(results) / wall_s:.2f}/s", flush=True)
    if times:
        print(
            f"verify_ms min={times[0]:.0f} p50={pct(50):.0f} "
            f"p95={pct(95):.0f} max={times[-1]:.0f} mean={statistics.mean(times):.0f}",
            flush=True,
        )
    for r in bad[:8]:
        print(f"  ERR pk={r['pk']} ms={r['ms']} {r.get('error')}", flush=True)
    slow = sorted(ok, key=lambda x: -x["ms"])[:5]
    for r in slow:
        t = r.get("timing") or {}
        print(
            f"  slow pk={r['pk']} ms={r['ms']} approved={r.get('approved')} "
            f"spatial={t.get('spatial_ms')} temporal={t.get('temporal_ms')} "
            f"fm={t.get('facematch_ms')} reasons={r.get('reasons')}",
            flush=True,
        )


async def run_batch(n: int) -> None:
    print(f"\nloading last {n} sessions...", flush=True)
    items = await _load_sessions(n)
    print(f"decoded={len(items)} starting all at once", flush=True)
    t0 = time.perf_counter()
    results = await asyncio.gather(*[_run_one(it) for it in items])
    wall = time.perf_counter() - t0
    _summary(n, list(results), wall)


async def main() -> None:
    from app.db.pgvector import init_db

    await init_db()
    sizes = [int(x) for x in sys.argv[1:]] or [20, 50]
    for n in sizes:
        await run_batch(n)


if __name__ == "__main__":
    asyncio.run(main())
