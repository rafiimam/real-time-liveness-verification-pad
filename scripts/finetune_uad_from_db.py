"""Fine-tune spatial UAD on labeled phone frames from Postgres (with SPSC).

Spoof-weighted by default: oversamples spoof frames (and SPSC augments) so
incremental finetunes do not drift soft after live-FRR fixes.

Usage:
    cd local-api
    .\\.venv\\Scripts\\python.exe ..\\scripts\\finetune_uad_from_db.py --human-labels-only
    .\\.venv\\Scripts\\python.exe ..\\scripts\\finetune_uad_from_db.py --train-stage3 --epochs 6 --lr 2e-5

The GPU saves the result as a *candidate* only, and accounts listed in
eval_holdout_accounts are never used. To ship a candidate:
    promote_checkpoint.py --candidate <name>   (runs held-out eval first)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
sys.path.insert(0, str(ROOT / "scripts"))
load_dotenv(ROOT / "local-api" / ".env")

# GPU /spoof/finetune caps payload size
MAX_PAYLOAD = 256
STAGE3_MAX_PAYLOAD = 384


HOLDOUT_FILTER = "AND ts.account_id NOT IN (SELECT account_id FROM eval_holdout_accounts)"

# Session pks whose frames were sent to the GPU in this run (marked afterwards).
USED_SESSION_PKS: set[int] = set()


async def mark_ever_trained(pks: set[int]) -> None:
    """Permanently record that these sessions influenced a model."""
    if not pks:
        return
    import asyncpg

    conn = await asyncpg.connect(os.getenv("DATABASE_URL"))
    try:
        await conn.execute(
            "UPDATE training_sessions SET ever_trained_at = COALESCE(ever_trained_at, NOW()) "
            "WHERE id = ANY($1::int[])",
            sorted(pks),
        )
    finally:
        await conn.close()


def _decode_rows(rows) -> tuple[list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]]]:
    """Decode rows to (image, session_pk) lists split by label."""
    real: list[tuple[np.ndarray, int]] = []
    spoof: list[tuple[np.ndarray, int]] = []
    for row in rows:
        arr = np.frombuffer(bytes(row["image_jpeg"]), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        item = (img, int(row["session_pk"]))
        if int(row["y"]) == 1:
            spoof.append(item)
        else:
            real.append(item)
    return real, spoof


async def load_samples(
    *,
    real_n: int,
    spoof_n: int,
    use_spsc: bool,
    human_labels_only: bool,
    min_pk: int | None = None,
    max_pk: int | None = None,
) -> list[tuple[np.ndarray, int]]:
    import asyncpg
    from spsc_augment import augment_for_label

    conn = await asyncpg.connect(os.getenv("DATABASE_URL"))
    await conn.execute("SET statement_timeout = '120s'")
    if human_labels_only:
        label_expr = "ts.label"
        # label defaults to the system's own verdict; only reviewed rows count.
        where_lab = "ts.label IN ('real', 'spoof') AND ts.label_reviewed_at IS NOT NULL"
    else:
        label_expr = "COALESCE(ts.label, ts.auto_label)"
        where_lab = "COALESCE(ts.label, ts.auto_label) IN ('real', 'spoof')"

    base_sql = f"""
        SELECT ts.id AS session_pk, ti.image_jpeg,
               CASE WHEN {label_expr} = 'spoof' THEN 1 ELSE 0 END AS y
        FROM training_images ti
        JOIN training_sessions ts ON ts.id = ti.session_pk
        WHERE ti.kind = 'frame'
          AND {where_lab}
          {HOLDOUT_FILTER}
    """

    lo = hi = None
    if min_pk is not None or max_pk is not None:
        lo = min_pk if min_pk is not None else 1
        hi = max_pk if max_pk is not None else 2_147_483_647
    all_rows = await conn.fetch(base_sql + " ORDER BY ti.id DESC")
    await conn.close()
    real_all, spoof_all = _decode_rows(all_rows)

    def _in_focus(item) -> bool:
        return lo is not None and lo <= item[1] <= hi

    # Focus-window frames first (each frame once), then the shuffled rest.
    real_focus = [x for x in real_all if _in_focus(x)]
    spoof_focus = [x for x in spoof_all if _in_focus(x)]
    rest_real = [x for x in real_all if not _in_focus(x)]
    rest_spoof = [x for x in spoof_all if not _in_focus(x)]
    random.shuffle(rest_real)
    random.shuffle(rest_spoof)
    real = real_focus + rest_real
    spoof = spoof_focus + rest_spoof
    if lo is not None:
        print(f"focus pk {lo}-{hi}: real={len(real_focus)} spoof={len(spoof_focus)}")

    print(f"pool real={len(real)} spoof={len(spoof)} human_only={human_labels_only}")

    real_pick = real[:real_n]
    spoof_pick = spoof[: min(len(spoof), max(spoof_n, 1))]
    USED_SESSION_PKS.update(pk for _, pk in real_pick)
    USED_SESSION_PKS.update(pk for _, pk in spoof_pick)

    def _aug(im: np.ndarray, y: int) -> np.ndarray:
        if not use_spsc:
            return im
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil = augment_for_label(pil, y)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    samples: list[tuple[np.ndarray, int]] = []
    for im, _pk in real_pick:
        samples.append((_aug(im, 0), 0))

    if not spoof_pick:
        raise SystemExit("no spoof frames available — label phone-replay sessions as spoof first")
    i = 0
    while sum(1 for _, y in samples if y == 1) < spoof_n:
        im = spoof_pick[i % len(spoof_pick)][0]
        samples.append((_aug(im, 1), 1))
        i += 1

    random.shuffle(samples)
    if len(samples) > MAX_PAYLOAD:
        spoofs = [s for s in samples if s[1] == 1]
        reals = [s for s in samples if s[1] == 0]
        keep_spoof = min(len(spoofs), int(MAX_PAYLOAD * spoof_n / max(1, real_n + spoof_n)))
        keep_real = MAX_PAYLOAD - keep_spoof
        samples = spoofs[:keep_spoof] + reals[:keep_real]
        random.shuffle(samples)

    n_real = sum(1 for _, y in samples if y == 0)
    n_spoof = sum(1 for _, y in samples if y == 1)
    print(
        f"payload real={n_real} spoof={n_spoof} total={len(samples)} "
        f"ratio={n_spoof / max(1, n_real):.2f} spsc={use_spsc}"
    )
    return samples


async def load_stage3_upgrade_samples(
    *,
    live_ids: list[int],
    replay_ids: list[int],
    per_live: int,
    per_replay: int,
    use_spsc: bool,
) -> list[tuple[np.ndarray, int]]:
    """Balanced phone-live vs locked-replay frames for a stage-3 upgrade.

    Takes frames from every locked session so the already-passing live
    cluster and the false-reject cluster are both in the batch.
    """
    import asyncpg
    from spsc_augment import augment_for_label

    conn = await asyncpg.connect(os.getenv("DATABASE_URL"))
    await conn.execute("SET statement_timeout = '180s'")
    live_rows = await conn.fetch(
        f"""
        SELECT ts.id AS session_pk, ti.id AS image_id, ti.image_jpeg
        FROM training_images ti
        JOIN training_sessions ts ON ts.id = ti.session_pk
        WHERE ti.kind = 'frame'
          AND ts.id = ANY($1::int[])
          AND ts.label = 'real'
          {HOLDOUT_FILTER}
        ORDER BY ts.id, ti.id
        """,
        live_ids,
    )
    replay_rows = await conn.fetch(
        f"""
        SELECT ts.id AS session_pk, ti.id AS image_id, ti.image_jpeg
        FROM training_images ti
        JOIN training_sessions ts ON ts.id = ti.session_pk
        WHERE ti.kind = 'frame'
          AND ts.id = ANY($1::int[])
          AND COALESCE(ts.label, ts.auto_label) = 'spoof'
          {HOLDOUT_FILTER}
        ORDER BY ts.id, ti.id
        """,
        replay_ids,
    )
    await conn.close()

    def _pick(rows, per_session: int) -> list[np.ndarray]:
        by_session: dict[int, list] = {}
        for row in rows:
            by_session.setdefault(int(row["session_pk"]), []).append(row)
        picked: list[np.ndarray] = []
        for sid in sorted(by_session):
            group = by_session[sid]
            if len(group) > per_session:
                step = max(1, len(group) // per_session)
                group = group[::step][:per_session]
            for row in group:
                USED_SESSION_PKS.add(int(row["session_pk"]))
                arr = np.frombuffer(bytes(row["image_jpeg"]), dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    picked.append(img)
        return picked

    real = _pick(live_rows, per_live)
    spoof = _pick(replay_rows, per_replay)
    print(
        f"stage3 upgrade live_sessions={len({int(r['session_pk']) for r in live_rows})} "
        f"frames={len(real)} replay_sessions={len({int(r['session_pk']) for r in replay_rows})} "
        f"frames={len(spoof)}"
    )
    if len(real) < 8 or len(spoof) < 8:
        raise SystemExit("not enough locked live/replay frames for stage-3 upgrade")

    def _aug(im: np.ndarray, y: int) -> np.ndarray:
        if not use_spsc:
            return im
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil = augment_for_label(pil, y)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    samples: list[tuple[np.ndarray, int]] = [(_aug(im, 0), 0) for im in real]
    samples.extend((_aug(im, 1), 1) for im in spoof)
    random.shuffle(samples)
    if len(samples) > STAGE3_MAX_PAYLOAD:
        reals = [s for s in samples if s[1] == 0]
        spoofs = [s for s in samples if s[1] == 1]
        keep = STAGE3_MAX_PAYLOAD // 2
        samples = reals[:keep] + spoofs[:keep]
        random.shuffle(samples)
    n_real = sum(1 for _, y in samples if y == 0)
    n_spoof = sum(1 for _, y in samples if y == 1)
    print(
        f"payload real={n_real} spoof={n_spoof} total={len(samples)} "
        f"ratio={n_spoof / max(1, n_real):.2f} spsc={use_spsc}"
    )
    return samples


async def _after_train(result: dict) -> None:
    if result.get("status") == "trained":
        await mark_ever_trained(USED_SESSION_PKS)
        print(f"marked ever_trained_at on {len(USED_SESSION_PKS)} sessions")
        print(f"candidate: {result.get('weights')}  ->  next: "
              f"promote_checkpoint.py --candidate {result.get('weights')}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-n", type=int, default=80, help="unique real frames to include")
    parser.add_argument(
        "--spoof-ratio",
        type=float,
        default=2.0,
        help="spoof:real ratio in training payload (oversample spoofs)",
    )
    parser.add_argument("--per-class", type=int, default=0, help="legacy equal count; 0=use ratio")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--promote", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-spsc", action="store_true")
    parser.add_argument(
        "--human-labels-only",
        action="store_true",
        help="use only reviewed training_sessions.label (not auto_label)",
    )
    parser.add_argument("--min-pk", type=int, default=None, help="prefer sessions with id >= min")
    parser.add_argument("--max-pk", type=int, default=None, help="prefer sessions with id <= max")
    parser.add_argument(
        "--train-stage3",
        action="store_true",
        help="unfreeze Swin stage-3 and train on locked live vs replay frames",
    )
    parser.add_argument(
        "--pack",
        type=str,
        default=str(ROOT / "docs" / "locked_audit_pack.json"),
    )
    parser.add_argument("--per-live", type=int, default=6)
    parser.add_argument("--per-replay", type=int, default=5)
    args = parser.parse_args()

    from app.services import gpu_client

    if args.promote:
        print("NOTE: --promote is ignored. Fine-tunes produce a candidate; run "
              "scripts/promote_checkpoint.py --candidate <name> to evaluate and ship.")

    if args.train_stage3:
        pack = json.loads(Path(args.pack).read_text(encoding="utf-8"))
        samples = await load_stage3_upgrade_samples(
            live_ids=[int(x) for x in pack["live_ids"]],
            replay_ids=[int(x) for x in pack["replay_ids"]],
            per_live=args.per_live,
            per_replay=args.per_replay,
            use_spsc=not args.no_spsc,
        )
        result = await gpu_client.finetune_uad(
            samples,
            epochs=args.epochs,
            lr=args.lr,
            train_stage3=True,
            spoof_weight=1.0,
        )
        print(result)
        await _after_train(result)
        return

    if args.per_class > 0:
        real_n = spoof_n = args.per_class
    else:
        real_n = max(16, args.real_n)
        # Ratios below 1.0 are live-weighted (more real frames than spoofs).
        # Default spoof_ratio >= 1 keeps the historical spoof-heavy mix.
        ratio = max(0.25, float(args.spoof_ratio))
        spoof_n = max(8, int(round(real_n * ratio)))
        if ratio >= 1.0:
            spoof_n = max(real_n, spoof_n)

    samples = await load_samples(
        real_n=real_n,
        spoof_n=spoof_n,
        use_spsc=not args.no_spsc,
        human_labels_only=args.human_labels_only,
        min_pk=args.min_pk,
        max_pk=args.max_pk,
    )
    if len(samples) < 8:
        raise SystemExit("not enough labeled frames")

    result = await gpu_client.finetune_uad(
        samples,
        epochs=args.epochs,
        lr=args.lr,
    )
    print(result)
    await _after_train(result)


if __name__ == "__main__":
    asyncio.run(main())
