"""Fine-tune a small ArcFace embedding adapter on live<->NID pairs from Postgres.

Does NOT retrain buffalo_l. Trains Linear(512->512) so document/selfie cosine
separates better at high banking thresholds.

Usage (from local-api/):
  .\\.venv\\Scripts\\python.exe ..\\scripts\\finetune_facematch_adapter.py
  .\\.venv\\Scripts\\python.exe ..\\scripts\\finetune_facematch_adapter.py --epochs 30 --promote

Output: local-api/weights/facematch_adapter.pt  (auto-loaded by facematch_adapter.py)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local-api"))
load_dotenv(ROOT / "local-api" / ".env")

OUT_DEFAULT = ROOT / "local-api" / "weights" / "facematch_adapter.pt"


async def load_pairs(limit: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Positive pairs: face_match (or sharp frame) + NID from same real/approved session."""
    import asyncpg

    conn = await asyncpg.connect(os.getenv("DATABASE_URL"))
    rows = await conn.fetch(
        """
        SELECT ts.id AS pk,
               ts.session_id,
               ts.account_id,
               COALESCE(ts.label, ts.auto_label) AS lab,
               ts.result->>'is_approved' AS approved
        FROM training_sessions ts
        WHERE COALESCE(ts.label, ts.auto_label) = 'real'
           OR (ts.result->>'is_approved') = 'true'
        ORDER BY ts.id DESC
        LIMIT $1
        """,
        limit * 3,
    )
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for r in rows:
        imgs = await conn.fetch(
            """
            SELECT kind, image_jpeg
            FROM training_images
            WHERE session_pk=$1 AND kind IN ('nid', 'face_match', 'frame')
            ORDER BY kind, frame_index NULLS LAST, id
            """,
            r["pk"],
        )
        by: dict[str, list] = {}
        for im in imgs:
            arr = cv2.imdecode(np.frombuffer(bytes(im["image_jpeg"]), np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                continue
            by.setdefault(im["kind"], []).append(arr)
        nid = (by.get("nid") or [None])[0]
        live = (by.get("face_match") or by.get("frame") or [None])[0]
        if nid is None or live is None:
            continue
        pairs.append((live, nid))
        if len(pairs) >= limit:
            break
    await conn.close()
    return pairs


async def embed_many(images: list[np.ndarray]) -> list[np.ndarray | None]:
    from app.services import gpu_client
    from app.services.internal_facematch import _prepare_document_image

    out: list[np.ndarray | None] = []
    for i, img in enumerate(images):
        # Alternate: live as-is; treat odd as already prepared docs when flagged
        emb = await gpu_client.get_embedding(img)
        if emb is None:
            # try document prep (helps NID)
            emb = await gpu_client.get_embedding(_prepare_document_image(img))
        out.append(np.asarray(emb, dtype=np.float32) if emb else None)
        if (i + 1) % 10 == 0:
            print(f"  embedded {i + 1}/{len(images)}", flush=True)
    return out


def train_adapter(
    live_embs: list[np.ndarray],
    nid_embs: list[np.ndarray],
    *,
    epochs: int,
    lr: float,
    out_path: Path,
) -> dict:
    """Train Linear(512->512) with NumPy + proper L2-normalize backprop."""
    n = len(live_embs)
    assert n == len(nid_embs) and n >= 4

    def _norm_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nrm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return x / nrm, nrm

    def _norm_backward(y: np.ndarray, g_y: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        # d(x/||x||)/dx applied to upstream grad
        return (g_y - y * (g_y * y).sum(axis=1, keepdims=True)) / nrm

    live = live_embs_arr = np.stack(live_embs).astype(np.float64)
    nid = nid_embs_arr = np.stack(nid_embs).astype(np.float64)
    live, _ = _norm_rows(live)
    nid, _ = _norm_rows(nid)

    w = np.eye(512, dtype=np.float64) + np.random.randn(512, 512) * 0.001
    b = np.zeros(512, dtype=np.float64)
    temp = 0.07
    history = []

    for ep in range(epochs):
        # y = x @ W.T + b ; W is [out,in]
        a_pre = live @ w.T + b
        b_pre = nid @ w.T + b
        a, a_nrm = _norm_rows(a_pre)
        bb, b_nrm = _norm_rows(b_pre)

        logits = (a @ bb.T) / temp

        def ce(logits_mat: np.ndarray) -> tuple[float, np.ndarray]:
            m = logits_mat.max(axis=1, keepdims=True)
            e = np.exp(logits_mat - m)
            p = e / (e.sum(axis=1, keepdims=True) + 1e-8)
            loss = float(-np.mean(np.log(p[np.arange(n), np.arange(n)] + 1e-8)))
            g = p.copy()
            g[np.arange(n), np.arange(n)] -= 1.0
            g /= n
            return loss, g

        loss_i, g_i = ce(logits)
        loss_j, g_j = ce(logits.T)
        loss = 0.5 * (loss_i + loss_j)
        g_logits = 0.5 * (g_i + g_j.T)

        pos = (a * bb).sum(axis=1)
        loss = loss + 0.35 * (1.0 - float(pos.mean()))

        # d loss / d (a@b.T) then / temp for logits
        g_sim = g_logits / temp
        g_a = g_sim @ bb - (0.35 / n) * bb
        g_b = g_sim.T @ a - (0.35 / n) * a

        g_a_pre = _norm_backward(a, g_a, a_nrm)
        g_b_pre = _norm_backward(bb, g_b, b_nrm)

        g_w = g_a_pre.T @ live + g_b_pre.T @ nid
        g_bias = g_a_pre.sum(axis=0) + g_b_pre.sum(axis=0)

        # Adam-ish momentum
        w -= lr * g_w
        b -= lr * g_bias

        mask = ~np.eye(n, dtype=bool)
        neg_mean = float((a @ bb.T)[mask].mean()) if n > 1 else 0.0
        pos_mean = float(pos.mean())
        history.append({"epoch": ep + 1, "loss": loss, "pos": pos_mean, "neg": neg_mean})
        print(
            f"epoch {ep + 1}/{epochs} loss={loss:.4f} "
            f"pos_cos={pos_mean:.4f} neg_cos={neg_mean:.4f}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "weight": w.astype(np.float32),
        "bias": b.astype(np.float32),
        "dim": 512,
        "history": history,
    }
    import pickle

    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    return {"path": str(out_path), "n_pairs": n, "final": history[-1] if history else {}}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    ap.add_argument(
        "--promote",
        action="store_true",
        help="Write to default FACEMATCH_ADAPTER_PATH location",
    )
    args = ap.parse_args()

    print(f"Loading up to {args.pairs} live<->NID pairs from DB...", flush=True)
    pairs = await load_pairs(args.pairs)
    print(f"Got {len(pairs)} pairs", flush=True)
    if len(pairs) < 4:
        raise SystemExit("Need at least 4 live<->NID pairs (label=real or approved sessions)")

    lives = [p[0] for p in pairs]
    nids = [p[1] for p in pairs]
    from app.services.internal_facematch import _prepare_document_image

    nids_prep = [_prepare_document_image(n) for n in nids]

    print("Embedding live faces via GPU...", flush=True)
    live_embs_raw = await embed_many(lives)
    print("Embedding NID faces via GPU...", flush=True)
    nid_embs_raw = await embed_many(nids_prep)

    live_embs, nid_embs = [], []
    for le, ne in zip(live_embs_raw, nid_embs_raw):
        if le is not None and ne is not None:
            live_embs.append(le)
            nid_embs.append(ne)
    print(f"Usable embedded pairs: {len(live_embs)}", flush=True)
    if len(live_embs) < 4:
        raise SystemExit("Too few successful embeddings")

    out = Path(args.out)
    if args.promote:
        out = OUT_DEFAULT
    metrics = train_adapter(live_embs, nid_embs, epochs=args.epochs, lr=args.lr, out_path=out)
    print("Done:", metrics, flush=True)
    print(
        "Restart local-api to load adapter. Keep INTERNAL_FACE_MATCH_THRESHOLD_NID>=0.48.",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
