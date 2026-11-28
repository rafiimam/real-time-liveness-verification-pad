"""Short-TTL in-memory cache for bank identity + face templates."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

TEMPLATE_CACHE_TTL_SEC = float(os.getenv("TEMPLATE_CACHE_TTL_SEC", "600"))

# account_key -> payload
_cache: dict[str, dict[str, Any]] = {}


def cache_key(account_number: str, subject_id: str | None = None) -> str:
    acct = (account_number or "").strip()
    subj = (subject_id or "").strip()
    return f"{acct}|{subj or acct}"


def get_cached_identity(key: str) -> Optional[dict[str, Any]]:
    entry = _cache.get(key)
    if not entry:
        return None
    if float(entry.get("expires_at") or 0) <= time.time():
        _cache.pop(key, None)
        return None
    return entry


def set_cached_identity(key: str, data: dict[str, Any], *, ttl_sec: float | None = None) -> None:
    ttl = TEMPLATE_CACHE_TTL_SEC if ttl_sec is None else float(ttl_sec)
    payload = dict(data)
    payload["expires_at"] = time.time() + ttl
    payload["cached_at"] = time.time()
    _cache[key] = payload


def put_identity_aliases(
    data: dict[str, Any],
    *,
    account_number: str | None = None,
    subject_id: str | None = None,
    ttl_sec: float | None = None,
) -> None:
    """Store the same identity payload under common lookup keys."""
    acct = (account_number or data.get("account_number") or "").strip()
    subj = (subject_id or data.get("account_id") or acct).strip()
    payload = dict(data)
    payload["account_id"] = subj
    if acct:
        payload["account_number"] = acct
    keys = {
        cache_key(subj, subj),
        cache_key(subj, None),
    }
    if acct:
        keys.add(cache_key(acct, subj))
        keys.add(cache_key(acct, None))
        keys.add(cache_key(acct, acct))
    for key in keys:
        set_cached_identity(key, payload, ttl_sec=ttl_sec)


def find_cached_identity(
    account_number: str, subject_id: str | None = None
) -> Optional[dict[str, Any]]:
    acct = (account_number or "").strip()
    subj = (subject_id or "").strip()
    probes: list[str] = []
    if acct:
        probes.extend([cache_key(acct, None), cache_key(acct, acct)])
        if subj:
            probes.append(cache_key(acct, subj))
    if subj:
        probes.extend([cache_key(subj, subj), cache_key(subj, None)])
    for key in probes:
        hit = get_cached_identity(key)
        if hit and hit.get("templates_ready"):
            return hit
    return None


def invalidate_identity(key: str) -> None:
    _cache.pop(key, None)
