"""Calibrate the face-ROI quality gate from stored sessions (read-only).

For every labeled session, recompute quality on its stored frames with both
the legacy full-frame metric and the face-ROI metric, then print the
distributions per outcome group, so QUALITY_FACE_MIN_BLUR etc. are chosen
from data instead of guessed.

Usage (from local-api/):
    .\\.venv\\Scripts\\python.exe ..\\scripts\\calibrate_quality_gate.py [--csv out.csv]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
load_dotenv(ROOT / "local-api" / ".env")

from app.services import quality  # noqa: E402

TOP_K = 4
LIVENESS_CODES = {"SPATIAL_NOT_LIVE", "SCREEN_REPLAY", "TEMPORAL_NOT_LIVE"}


def group_of(label: str, codes: list[str]) -> str:
    if label == "spoof":
        return "spoof"
    if "CAPTURE_QUALITY" in codes:
        return "real_quality_reject"
    if "SPATIAL_NOT_LIVE" in codes:
        return "real_spatial_reject"
    if "SCREEN_REPLAY" in codes:
        return "real_screen_reject"
    if "APPROVED" in codes or "IDENTITY_MISMATCH" in codes or "NO_BANK_REFERENCE" in codes:
        return "real_liveness_ok"
    return "real_other"


def session_metrics(frames: list[np.ndarray]) -> dict:
    fm = [quality.face_metrics(f) for f in frames]
    legacy = sorted((quality.laplacian_variance_normalized(f) for f in frames), reverse=True)
    blurs = sorted((m["face_blur"] for m in fm), reverse=True)
    found = [m for m in fm if m["face_found"]]
    use = found or fm
    return {
        "n": len(frames),
        "face_found_frac": len(found) / len(fm) if fm else 0.0,
        "face_blur_topk": float(np.median(blurs[:TOP_K])) if blurs else 0.0,
        "face_blur_median": float(np.median(blurs)) if blurs else 0.0,
        "legacy_blur_topk": float(np.median(legacy[:TOP_K])) if legacy else 0.0,
        "face_frac": float(np.median([m["face_frac"] for m in use])) if use else 0.0,
        "face_mean": float(np.mean([m["face_mean"] for m in use])) if use else 0.0,
        "backlight_delta": float(np.mean([m["delta"] for m in use])) if use else 0.0,
    }


def pct(vals: list[float]) -> str:
    if not vals:
        return "-"
    p = np.percentile(vals, [5, 10, 25, 50, 75, 90])
    return " ".join(f"{v:7.1f}" for v in p)


async def main() -> None:
    import asyncpg

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    await conn.execute("SET default_transaction_read_only = on")
    sessions = await conn.fetch(
        """SELECT id, label, source, account_id, result->'reason_codes' rc
           FROM training_sessions WHERE label IN ('real','spoof') ORDER BY id"""
    )
    rows = []
    for i, s in enumerate(sessions, 1):
        imgs = await conn.fetch(
            "SELECT image_jpeg FROM training_images WHERE session_pk=$1 AND kind='frame' ORDER BY frame_index",
            s["id"],
        )
        frames = [
            cv2.imdecode(np.frombuffer(bytes(r["image_jpeg"]), np.uint8), cv2.IMREAD_COLOR)
            for r in imgs
        ]
        frames = [f for f in frames if f is not None]
        if not frames:
            continue
        codes = json.loads(s["rc"]) if s["rc"] else []
        m = session_metrics(frames)
        m.update(id=s["id"], label=s["label"], source=s["source"], group=group_of(s["label"], codes))
        rows.append(m)
        if i % 50 == 0:
            print(f"  {i}/{len(sessions)}", flush=True)
    await conn.close()

    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    cols = ["face_blur_topk", "legacy_blur_topk", "face_frac", "face_mean", "backlight_delta", "face_found_frac"]
    print("\npercentiles:            p5      p10     p25     p50     p75     p90")
    for col in cols:
        print(f"\n--- {col}")
        for g in sorted(groups):
            print(f"  {g:22s} n={len(groups[g]):3d} {pct([r[col] for r in groups[g]])}")
    print("\n--- face_blur_topk by source (real_liveness_ok)")
    for src in sorted({r["source"] for r in rows}):
        vals = [r["face_blur_topk"] for r in rows if r["source"] == src and r["group"] == "real_liveness_ok"]
        print(f"  {src:16s} n={len(vals):3d} {pct(vals)}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    asyncio.run(main())
