"""Re-score the locked live/replay pack with current PAD gates.

FAR = labeled spoof predicted live
FRR = labeled live predicted reject
Identity/face-match is not part of this pack (liveness only).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
load_dotenv(ROOT / "local-api" / ".env")

from app.services.quality import filter_sharp_frames, select_spatial_samples  # noqa: E402
from app.services.screen_replay import analyze_screen_replay  # noqa: E402

PACK = ROOT / "docs" / "locked_audit_pack.json"
OUT = ROOT / "docs" / "locked_audit_report.json"
GPU = os.getenv("GPU_SERVER_URL", "http://localhost:8000")
SPATIAL_THR = float(os.getenv("SPATIAL_LIVENESS_THRESHOLD", "0.5"))
SPATIAL_MIN_PASS = float(os.getenv("SPATIAL_MIN_PASS_FRACTION", "0.6"))
SPATIAL_N = int(os.getenv("SPATIAL_MAX_SAMPLES", "6"))
TEMPORAL_THR = float(os.getenv("TEMPORAL_LIVENESS_THRESHOLD", "0.45"))
SCREEN_THR = float(os.getenv("SCREEN_SPOOF_THRESHOLD", "0.40"))
REQUIRE_SPATIAL = os.getenv("REQUIRE_SPATIAL", "true").strip().lower() in ("1", "true", "yes", "on")
REQUIRE_TEMPORAL = os.getenv("REQUIRE_TEMPORAL", "true").strip().lower() in ("1", "true", "yes", "on")
REQUIRE_SCREEN = os.getenv("REQUIRE_SCREEN", "true").strip().lower() in ("1", "true", "yes", "on")


def _frames_from_mp4(data: bytes) -> list[np.ndarray]:
    path = Path(tempfile.gettempdir()) / f"locked_audit_{os.getpid()}.mp4"
    path.write_bytes(data)
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


async def _spoof_scores(client: httpx.AsyncClient, frames: list[np.ndarray]) -> list[float]:
    sampled = select_spatial_samples(frames, SPATIAL_N)

    async def one(fr: np.ndarray) -> float:
        ok, buf = cv2.imencode(".jpg", fr)
        if not ok:
            return 1.0
        r = await client.post(
            f"{GPU}/spoof/frame",
            json={"image_base64": base64.b64encode(buf.tobytes()).decode()},
        )
        r.raise_for_status()
        return float(r.json()["spoof_score"])

    if not sampled:
        return []
    return list(await asyncio.gather(*[one(f) for f in sampled]))


async def _temporal(client: httpx.AsyncClient, frames: list[np.ndarray]) -> float:
    sharp = filter_sharp_frames(frames) or frames
    step = max(1, len(sharp) // 60)
    sampled = sharp[::step][:60]
    b64s = []
    for fr in sampled:
        ok, buf = cv2.imencode(".jpg", fr)
        if ok:
            b64s.append(base64.b64encode(buf.tobytes()).decode())
    if not b64s:
        return 0.0
    r = await client.post(f"{GPU}/spoof/temporal", json={"frames_base64": b64s})
    r.raise_for_status()
    return float(r.json().get("liveness_score", 0.0))


async def eval_one(conn, sid: int, expected: str, client: httpx.AsyncClient) -> dict:
    vid = await conn.fetchrow(
        "SELECT video_mp4 FROM training_videos WHERE session_pk=$1 ORDER BY id DESC LIMIT 1",
        sid,
    )
    if not vid or not vid["video_mp4"]:
        return {"id": sid, "label": expected, "error": "no_video"}
    frames = _frames_from_mp4(bytes(vid["video_mp4"]))
    if len(frames) < 8:
        return {"id": sid, "label": expected, "error": "too_few_frames"}

    screen = analyze_screen_replay(frames)
    screen_score = float(screen["screen_spoof_score"])
    screen_ok = screen_score < SCREEN_THR

    spoofs = await _spoof_scores(client, frames)
    median_spoof = float(np.median(spoofs)) if spoofs else 1.0
    pass_frac = (
        sum(1 for s in spoofs if s < SPATIAL_THR) / len(spoofs) if spoofs else 0.0
    )
    spatial_ok = median_spoof < SPATIAL_THR and pass_frac >= SPATIAL_MIN_PASS
    temporal_score = await _temporal(client, frames)
    temporal_ok = temporal_score > TEMPORAL_THR

    live_ok = True
    reasons = []
    if REQUIRE_SPATIAL and not spatial_ok:
        live_ok = False
        reasons.append("SPATIAL_NOT_LIVE")
    if REQUIRE_SCREEN and not screen_ok:
        live_ok = False
        reasons.append("SCREEN_REPLAY")
    if REQUIRE_TEMPORAL and not temporal_ok:
        live_ok = False
        reasons.append("TEMPORAL_NOT_LIVE")

    return {
        "id": sid,
        "label": expected,
        "live_ok": live_ok,
        "reasons": reasons,
        "spatial_median": round(median_spoof, 4),
        "spatial_pass_frac": round(pass_frac, 3),
        "spatial_ok": spatial_ok,
        "temporal": round(temporal_score, 4),
        "temporal_ok": temporal_ok,
        "screen": round(screen_score, 4),
        "screen_ok": screen_ok,
        "n_frames": len(frames),
    }


async def main() -> None:
    import asyncpg

    pack = json.loads(PACK.read_text(encoding="utf-8"))
    live_ids = [int(x) for x in pack["live_ids"]]
    replay_ids = [int(x) for x in pack["replay_ids"]]
    limits = pack["limits"]
    jobs = [(i, "real") for i in live_ids] + [(i, "spoof") for i in replay_ids]

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    results = []
    async with httpx.AsyncClient(timeout=180.0) as client:
        for n, (sid, label) in enumerate(jobs, 1):
            print(f"[{n}/{len(jobs)}] id={sid} label={label}", flush=True)
            try:
                row = await eval_one(conn, sid, label, client)
            except Exception as e:
                row = {"id": sid, "label": label, "error": f"{type(e).__name__}: {e}"}
                print(f"  ERROR {e}", flush=True)
            results.append(row)
            if row.get("error"):
                print(f"  ERROR {row['error']}", flush=True)
            else:
                pred = "LIVE" if row["live_ok"] else "REJECT"
                bad = (label == "real" and not row["live_ok"]) or (
                    label == "spoof" and row["live_ok"]
                )
                print(
                    f"  {'BAD' if bad else 'OK'} pred={pred} "
                    f"screen={row['screen']} spat={row['spatial_median']} temp={row['temporal']} "
                    f"reasons={row['reasons']}",
                    flush=True,
                )
    await conn.close()

    live = [r for r in results if r.get("label") == "real" and "live_ok" in r]
    replay = [r for r in results if r.get("label") == "spoof" and "live_ok" in r]
    fr = [r for r in live if not r["live_ok"]]
    fa = [r for r in replay if r["live_ok"]]
    frr = (len(fr) / len(live)) if live else None
    far = (len(fa) / len(replay)) if replay else None
    ship = (
        far is not None
        and frr is not None
        and far <= float(limits["far_max"])
        and frr <= float(limits["frr_max"])
        and len(live) == len(live_ids)
        and len(replay) == len(replay_ids)
    )
    report = {
        "pack": pack["name"],
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "limits": limits,
        "ship": ship,
        "n_live": len(live),
        "n_replay": len(replay),
        "false_rejects": len(fr),
        "false_accepts": len(fa),
        "FRR": frr,
        "FAR": far,
        "false_reject_ids": [r["id"] for r in fr],
        "false_accept_ids": [r["id"] for r in fa],
        "gates": {
            "require_spatial": REQUIRE_SPATIAL,
            "require_screen": REQUIRE_SCREEN,
            "require_temporal": REQUIRE_TEMPORAL,
            "spatial_thr": SPATIAL_THR,
            "spatial_min_pass": SPATIAL_MIN_PASS,
            "temporal_thr": TEMPORAL_THR,
            "screen_thr": SCREEN_THR,
        },
        "sessions": results,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n========== LOCKED AUDIT ==========")
    print(f"live={len(live)} replay={len(replay)}")
    print(f"FRR={frr} false_rejects={len(fr)} ids={report['false_reject_ids']}")
    print(f"FAR={far} false_accepts={len(fa)} ids={report['false_accept_ids']}")
    print(f"ship={ship} wrote {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
