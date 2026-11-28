"""Checkpoint registry: candidates, promotion with backup, rollback.

Fine-tunes never write the production checkpoint. They land in
``weights/candidates/``. Promotion is a separate, admin-keyed call that the
local-api ``promote_checkpoint.py`` script makes only after the candidate
passes the held-out evaluation. Every promotion backs up the previous
production file and appends to ``weights/promotions.jsonl`` so a bad model
can be rolled back in one call.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone

from app.config import SWIN_UAD_WEIGHTS, WEIGHTS_DIR

CANDIDATE_DIR = os.path.join(WEIGHTS_DIR, "candidates")
BACKUP_DIR = os.path.join(WEIGHTS_DIR, "backups")
HISTORY = os.path.join(WEIGHTS_DIR, "promotions.jsonl")
PROD_PATH = SWIN_UAD_WEIGHTS


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_candidate_path(tag: str = "uad") -> str:
    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    safe = "".join(c for c in tag if c.isalnum() or c in "-_")[:32] or "uad"
    return os.path.join(CANDIDATE_DIR, f"swin_{safe}_{_ts()}.pth")


def resolve_candidate(name: str) -> str:
    """Map a bare candidate filename to its path; reject path traversal."""
    base = os.path.basename(name or "")
    if not base.endswith(".pth") or base != name:
        raise ValueError("candidate must be a bare .pth filename from /spoof/candidates")
    path = os.path.join(CANDIDATE_DIR, base)
    if not os.path.isfile(path):
        raise FileNotFoundError(base)
    return path


def list_candidates() -> list[dict]:
    if not os.path.isdir(CANDIDATE_DIR):
        return []
    out = []
    for f in sorted(os.listdir(CANDIDATE_DIR), reverse=True):
        if f.endswith(".pth"):
            p = os.path.join(CANDIDATE_DIR, f)
            out.append({"name": f, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    return out


def _append_history(entry: dict) -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def history(limit: int = 20) -> list[dict]:
    if not os.path.isfile(HISTORY):
        return []
    with open(HISTORY, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    return [json.loads(ln) for ln in lines[-limit:]]


PROMOTE_APCER_MAX = float(os.getenv("PROMOTE_APCER_MAX", "0.01"))
PROMOTE_BPCER_MAX = float(os.getenv("PROMOTE_BPCER_MAX", "0.10"))
PROMOTE_MIN_ATTACK = int(os.getenv("PROMOTE_MIN_ATTACK", "30"))
PROMOTE_MIN_LIVE = int(os.getenv("PROMOTE_MIN_LIVE", "40"))


def check_report(eval_report: dict) -> list[str]:
    """Re-check the numbers server-side; a self-declared ship flag is not enough.

    On 2026-11-25 two checkpoints were promoted with hand-built reports that
    said ship=true while showing BPCER 0.28-0.32 on a non-holdout set.
    """
    r = eval_report or {}
    why: list[str] = []
    if not r.get("ship"):
        why.append("ship is not true")
    if r.get("holdout") is not True:
        why.append("report is not from the person-disjoint holdout")
    ap, bp = r.get("apcer") or {}, r.get("bpcer") or {}
    if not isinstance(r.get("per_source"), dict) or not r["per_source"]:
        why.append("per_source breakdown missing (report not produced by promote_checkpoint.py)")
    if int(ap.get("n") or 0) < PROMOTE_MIN_ATTACK:
        why.append(f"attacks n={ap.get('n')} < {PROMOTE_MIN_ATTACK}")
    if int(bp.get("n") or 0) < PROMOTE_MIN_LIVE:
        why.append(f"live n={bp.get('n')} < {PROMOTE_MIN_LIVE}")
    if ap.get("rate") is None or float(ap["rate"]) > PROMOTE_APCER_MAX:
        why.append(f"APCER {ap.get('rate')} > {PROMOTE_APCER_MAX}")
    if bp.get("rate") is None or float(bp["rate"]) > PROMOTE_BPCER_MAX:
        why.append(f"BPCER {bp.get('rate')} > {PROMOTE_BPCER_MAX}")
    return why


def promote(candidate_name: str, eval_report: dict, break_glass_reason: str = "") -> dict:
    """Copy candidate over prod after backing prod up. Caller reloads model.

    break_glass_reason (>= 20 chars) overrides failed metric checks for an
    emergency fix; it is written to the promotion history permanently.
    """
    src = resolve_candidate(candidate_name)
    if (eval_report or {}).get("candidate_sha256") != sha256(src):
        raise PermissionError("eval_report was produced for a different candidate file")
    problems = check_report(eval_report)
    reason = (break_glass_reason or "").strip()
    if problems and len(reason) < 20:
        raise PermissionError("promotion refused: " + "; ".join(problems))
    os.makedirs(BACKUP_DIR, exist_ok=True)
    backup = None
    if os.path.isfile(PROD_PATH):
        backup = os.path.join(BACKUP_DIR, f"{os.path.basename(PROD_PATH)}.{_ts()}.bak")
        shutil.copy2(PROD_PATH, backup)
    tmp = PROD_PATH + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, PROD_PATH)  # atomic on same filesystem
    entry = {
        "at": _ts(),
        "action": "promote",
        "candidate": candidate_name,
        "sha256": sha256(PROD_PATH),
        "backup": backup,
        "eval": {k: eval_report.get(k) for k in ("holdout", "apcer", "bpcer", "per_source", "n_live", "n_attack")},
        "check_failures": problems,
        "break_glass_reason": reason if problems else None,
    }
    _append_history(entry)
    return entry


def rollback() -> dict:
    """Restore the most recent backup over prod."""
    if not os.path.isdir(BACKUP_DIR):
        raise FileNotFoundError("no backups")
    backups = sorted(f for f in os.listdir(BACKUP_DIR) if f.endswith(".bak"))
    if not backups:
        raise FileNotFoundError("no backups")
    latest = os.path.join(BACKUP_DIR, backups[-1])
    tmp = PROD_PATH + ".tmp"
    shutil.copy2(latest, tmp)
    os.replace(tmp, PROD_PATH)
    # Consume the backup so a second rollback goes one step further back.
    os.replace(latest, latest + ".restored")
    entry = {"at": _ts(), "action": "rollback", "restored": latest, "sha256": sha256(PROD_PATH)}
    _append_history(entry)
    return entry
