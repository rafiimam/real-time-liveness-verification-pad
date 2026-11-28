"""Held-out liveness evaluation (ISO/IEC 30107-3 style APCER / BPCER).

Scores stored sessions through the SAME code production uses
(quality.assess_capture_quality -> decision.quality_gate ->
spatial/screen/temporal -> decision.liveness_decision), so offline numbers
match live behaviour.

Session sets
  --set holdout        accounts in eval_holdout_accounts (the only set fit for
                       ship decisions: person-disjoint from all training)
  --set never-trained  sessions with ever_trained_at IS NULL (session-level
                       only — the same person may be in training; indicative)
  --set all            every labeled session (CONTAMINATED: regression check only)
  --ids 1,2,3          explicit session pks
Only sessions whose label a human reviewed (label_reviewed_at) are used,
unless --allow-unreviewed (labels then are the system's own verdicts).

Holdout management (writes to the DB, so it asks before changing anything)
  --freeze-accounts a,b,c     reserve accounts for evaluation
  --suggest-holdout           list accounts never used in training

Usage (from local-api/):
  .\\.venv\\Scripts\\python.exe ..\\scripts\\holdout_eval.py --set holdout
  .\\.venv\\Scripts\\python.exe ..\\scripts\\holdout_eval.py --set all --allow-unreviewed --out ..\\docs\\baseline.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
load_dotenv(ROOT / "local-api" / ".env")

from app.services import decision, gpu_client, quality, screen_replay  # noqa: E402

# Ship limits (override with env). Point estimates must be under the limit AND
# the set must be large enough for the estimate to mean something.
APCER_MAX = float(os.getenv("EVAL_APCER_MAX", "0.01"))
BPCER_MAX = float(os.getenv("EVAL_BPCER_MAX", "0.10"))
MIN_ATTACK = int(os.getenv("EVAL_MIN_ATTACK", "30"))
MIN_LIVE_PER_SOURCE = int(os.getenv("EVAL_MIN_LIVE_PER_SOURCE", "20"))
SPATIAL_N = int(os.getenv("SPATIAL_MAX_SAMPLES", "6"))
# Per-person fairness: an average BPCER hides people who fail almost always
# (hris:2013060507 was rejected 13/17 while the dominant account was 2/167).
PERSON_BPCER_MAX = float(os.getenv("EVAL_PERSON_BPCER_MAX", "0.25"))
PERSON_MIN_SESSIONS = int(os.getenv("EVAL_PERSON_MIN_SESSIONS", "5"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


async def load_frames(conn, pk: int) -> list[np.ndarray]:
    vid = await conn.fetchrow(
        "SELECT video_mp4 FROM training_videos WHERE session_pk=$1 ORDER BY id DESC LIMIT 1", pk
    )
    frames: list[np.ndarray] = []
    if vid and vid["video_mp4"]:
        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            Path(path).write_bytes(bytes(vid["video_mp4"]))
            cap = cv2.VideoCapture(path)
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
        finally:
            os.unlink(path)
    if len(frames) < 8:
        rows = await conn.fetch(
            "SELECT image_jpeg FROM training_images WHERE session_pk=$1 AND kind='frame' ORDER BY frame_index", pk
        )
        frames = [cv2.imdecode(np.frombuffer(bytes(r["image_jpeg"]), np.uint8), cv2.IMREAD_COLOR) for r in rows]
        frames = [f for f in frames if f is not None]
    return frames


async def score_session(frames: list[np.ndarray], *, model: str, with_temporal: bool) -> dict:
    q = await asyncio.to_thread(quality.assess_capture_quality, frames)
    gate = decision.quality_gate(q)
    out: dict = {"quality": {k: q.get(k) for k in ("blur_band", "topk_median_blur", "mean_face_brightness",
                                                     "mean_backlight_delta", "reasons")}}
    if gate["hard_fail"]:
        out.update(outcome="reject", reasons=gate["reason_codes"], live_ok=False)
        return out

    sampled = quality.select_spatial_samples(frames, max_samples=SPATIAL_N)
    details = list(await asyncio.gather(*[gpu_client.get_spoof_detail(f, model=model) for f in sampled]))
    spatial = decision.spatial_from_scores([d["spoof_score"] for d in details], [d["face_detected"] for d in details])
    screen = await asyncio.to_thread(screen_replay.analyze_screen_replay, frames)
    temporal = {"liveness_score": 1.0}
    if with_temporal:
        sharp = quality.filter_sharp_frames(frames)
        temporal = await gpu_client.get_temporal_liveness(sharp[:: max(1, len(sharp) // 60)][:24])
    dec = decision.liveness_decision(spatial, temporal, screen, soft_blur=gate["soft_blur"], allow_step_up=True)
    out.update(
        outcome="accept" if dec["live_ok"] else ("step_up" if dec["step_up"] else "reject"),
        live_ok=dec["live_ok"],
        reasons=dec["reasons"],
        spatial_median=round(spatial["median_spoof_score"], 4),
        spatial_pass_frac=round(spatial["pass_fraction"], 3),
        screen=round(float(screen["screen_spoof_score"]), 4),
        temporal=round(float(temporal.get("liveness_score", 0.0)), 4),
    )
    return out


def summarize(rows: list[dict]) -> dict:
    live = [r for r in rows if r["label"] == "real" and "live_ok" in r]
    attack = [r for r in rows if r["label"] == "spoof" and "live_ok" in r]
    # Step-up counts as a reject for BPCER (user friction) and as a reject for
    # APCER (the attacker still has to pass the challenge).
    bpcer = _rate(sum(1 for r in live if not r["live_ok"]), len(live))
    apcer = _rate(sum(1 for r in attack if r["live_ok"]), len(attack))
    per_source = {}
    for src in sorted({r["source"] for r in rows}):
        lv = [r for r in live if r["source"] == src]
        at = [r for r in attack if r["source"] == src]
        per_source[src] = {
            "bpcer": _rate(sum(1 for r in lv if not r["live_ok"]), len(lv)),
            "bpcer_quality_only": _rate(sum(1 for r in lv if "CAPTURE_QUALITY" in r["reasons"]), len(lv)),
            "apcer": _rate(sum(1 for r in at if r["live_ok"]), len(at)),
        }
    per_person = {}
    for acct in sorted({r["account"] for r in live}):
        lv = [r for r in live if r["account"] == acct]
        per_person[acct] = _rate(sum(1 for r in lv if not r["live_ok"]), len(lv))
    worst = sorted(
        ((a, m) for a, m in per_person.items() if m["n"] >= PERSON_MIN_SESSIONS),
        key=lambda x: -(x[1]["rate"] or 0),
    )
    reasons: dict[str, int] = {}
    for r in live:
        for c in r["reasons"]:
            reasons[c] = reasons.get(c, 0) + 1
    return {"n_live": len(live), "n_attack": len(attack), "apcer": apcer, "bpcer": bpcer,
            "per_source": per_source, "live_reject_reasons": reasons,
            "per_person_bpcer": per_person,
            "worst_people": [{"account": a, **m} for a, m in worst[:10]],
            "false_accept_ids": [r["id"] for r in attack if r["live_ok"]],
            "false_reject_ids": [r["id"] for r in live if not r["live_ok"]]}


def ship_verdict(summary: dict, holdout: bool) -> tuple[bool, list[str]]:
    why: list[str] = []
    if not holdout:
        why.append("not a person-disjoint holdout set")
    if summary["n_attack"] < MIN_ATTACK:
        why.append(f"only {summary['n_attack']} attacks (< {MIN_ATTACK})")
    if summary["apcer"]["rate"] is None or summary["apcer"]["rate"] > APCER_MAX:
        why.append(f"APCER {summary['apcer']['rate']} > {APCER_MAX}")
    for src, m in summary["per_source"].items():
        n = m["bpcer"]["n"]
        if n == 0:
            continue
        if n < MIN_LIVE_PER_SOURCE:
            why.append(f"{src}: only {n} live sessions (< {MIN_LIVE_PER_SOURCE})")
        elif m["bpcer"]["rate"] > BPCER_MAX:
            why.append(f"{src}: BPCER {m['bpcer']['rate']:.3f} > {BPCER_MAX}")
    for p in summary.get("worst_people", []):
        if p["rate"] is not None and p["rate"] > PERSON_BPCER_MAX:
            why.append(f"person {p['account']}: BPCER {p['rate']:.2f} ({p['k']}/{p['n']}) > {PERSON_BPCER_MAX}")
    return (not why), why


async def select_sessions(conn, args) -> list:
    reviewed = "" if args.allow_unreviewed else "AND ts.label_reviewed_at IS NOT NULL"
    base = f"""SELECT ts.id, ts.label, ts.source, ts.account_id FROM training_sessions ts
               WHERE ts.label IN ('real','spoof') {reviewed}"""
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
        return await conn.fetch(base + " AND ts.id = ANY($1::int[]) ORDER BY ts.id", ids)
    if args.set == "holdout":
        return await conn.fetch(base + " AND ts.account_id IN (SELECT account_id FROM eval_holdout_accounts) ORDER BY ts.id")
    if args.set == "never-trained":
        return await conn.fetch(base + " AND ts.ever_trained_at IS NULL AND ts.used_in_training_at IS NULL ORDER BY ts.id")
    return await conn.fetch(base + " ORDER BY ts.id")


async def run_eval(args) -> dict:
    import asyncpg

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    await conn.execute("SET default_transaction_read_only = on")
    sessions = await select_sessions(conn, args)
    if args.limit:
        sessions = sessions[: args.limit]
    print(f"evaluating {len(sessions)} sessions set={args.ids and 'ids' or args.set} model={args.model}", flush=True)
    rows = []
    for i, s in enumerate(sessions, 1):
        row = {"id": s["id"], "label": s["label"], "source": s["source"], "account": s["account_id"]}
        try:
            frames = await load_frames(conn, s["id"])
            if len(frames) < 8:
                row["error"] = "too_few_frames"
            else:
                row.update(await score_session(frames, model=args.model, with_temporal=args.with_temporal))
        except Exception as e:  # keep going; errors are reported
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
        bad = ("live_ok" in row) and ((row["label"] == "real") != row["live_ok"])
        if i % 25 == 0 or bad or "error" in row:
            print(f"  [{i}/{len(sessions)}] id={row['id']} {row['label']:5s} {row.get('outcome', row.get('error'))} "
                  f"{row.get('reasons', '')}{'  <-- WRONG' if bad else ''}", flush=True)
    await conn.close()

    summary = summarize(rows)
    holdout = args.set == "holdout" and not args.ids
    ship, why = ship_verdict(summary, holdout)
    report = {
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "set": "ids" if args.ids else args.set,
        "holdout": holdout,
        "reviewed_labels_only": not args.allow_unreviewed,
        "model": args.model,
        "gates": decision.gates_snapshot(),
        "limits": {"apcer_max": APCER_MAX, "bpcer_max": BPCER_MAX, "min_attack": MIN_ATTACK,
                   "person_bpcer_max": PERSON_BPCER_MAX, "person_min_sessions": PERSON_MIN_SESSIONS,
                   "min_live_per_source": MIN_LIVE_PER_SOURCE},
        "ship": ship,
        "ship_blockers": why,
        **summary,
        "errors": [r for r in rows if "error" in r],
        "sessions": rows,
    }
    return report


def print_report(rep: dict) -> None:
    def fmt(m):
        return "n/a" if m["rate"] is None else f"{m['rate']:.3f} ({m['k']}/{m['n']}, 95% CI {m['ci95'][0]:.3f}-{m['ci95'][1]:.3f})"

    print("\n=========== HOLDOUT EVAL ===========")
    print(f"set={rep['set']} model={rep['model']} reviewed_only={rep['reviewed_labels_only']} gates={rep['gates']}")
    print(f"APCER (attacks accepted)   {fmt(rep['apcer'])}")
    print(f"BPCER (real users rejected) {fmt(rep['bpcer'])}")
    for src, m in rep["per_source"].items():
        print(f"  {src:15s} BPCER {fmt(m['bpcer'])} | quality-only {fmt(m['bpcer_quality_only'])} | APCER {fmt(m['apcer'])}")
    print(f"live reject reasons: {rep['live_reject_reasons']}")
    print("worst people (BPCER, >= %d live sessions):" % PERSON_MIN_SESSIONS)
    for p in rep.get("worst_people", [])[:8]:
        print(f"  {p['account']:22s} {p['rate']:.2f} ({p['k']}/{p['n']})")
    print(f"errors: {len(rep['errors'])}")
    print(f"SHIP={rep['ship']}  blockers={rep['ship_blockers']}")


async def freeze_accounts(accounts: list[str], note: str) -> None:
    import asyncpg

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    try:
        trained = await conn.fetch(
            """SELECT account_id, count(*) n FROM training_sessions
               WHERE account_id = ANY($1::text[]) AND (ever_trained_at IS NOT NULL OR used_in_training_at IS NOT NULL)
               GROUP BY 1""",
            accounts,
        )
        if trained:
            print("WARNING: these accounts already influenced a model (their holdout numbers will be optimistic):")
            for r in trained:
                print(f"  {r['account_id']}: {r['n']} trained sessions")
        ans = input(f"Reserve {len(accounts)} account(s) for evaluation permanently? [y/N] ").strip().lower()
        if ans != "y":
            print("aborted")
            return
        for a in accounts:
            await conn.execute(
                "INSERT INTO eval_holdout_accounts (account_id, note) VALUES ($1, $2) ON CONFLICT DO NOTHING", a, note
            )
        print(f"reserved: {accounts}")
    finally:
        await conn.close()


async def suggest_holdout() -> None:
    import asyncpg

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    await conn.execute("SET default_transaction_read_only = on")
    rows = await conn.fetch(
        """SELECT account_id, count(*) n, count(*) FILTER (WHERE label='spoof') spoof,
                  array_agg(DISTINCT source) sources
           FROM training_sessions GROUP BY account_id
           HAVING bool_and(ever_trained_at IS NULL AND used_in_training_at IS NULL)
           ORDER BY n DESC"""
    )
    await conn.close()
    print("accounts never used in training (candidates for the holdout):")
    for r in rows:
        print(f"  {r['account_id']:20s} sessions={r['n']:3d} spoof={r['spoof']} sources={r['sources']}")
    if not rows:
        print("  none — every enrolled person has been trained on. Collect NEW people for the holdout.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["holdout", "never-trained", "all"], default="holdout")
    ap.add_argument("--ids", default="")
    ap.add_argument("--model", choices=["prod", "candidate"], default="prod")
    ap.add_argument("--with-temporal", action="store_true", default=decision.REQUIRE_TEMPORAL)
    ap.add_argument("--allow-unreviewed", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--freeze-accounts", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--suggest-holdout", action="store_true")
    return ap


async def main() -> None:
    args = build_parser().parse_args()
    if args.suggest_holdout:
        await suggest_holdout()
        return
    if args.freeze_accounts:
        await freeze_accounts([a.strip() for a in args.freeze_accounts.split(",") if a.strip()], args.note)
        return
    rep = await run_eval(args)
    print_report(rep)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
