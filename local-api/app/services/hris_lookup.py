"""HRIS employee photo lookup for channel=hris face-match."""

from __future__ import annotations

import base64
import logging
import os
import uuid
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

HRIS_PHOTOS_URL = os.getenv(
    "HRIS_PHOTOS_URL",
    "http://localhost:4030/hris/photos",
).rstrip("/")
HRIS_SERVICE_NAME = os.getenv("HRIS_SERVICE_NAME", "liveness")
HRIS_TIMEOUT = float(os.getenv("HRIS_TIMEOUT", "15"))


async def resolve_by_eid_number(eid_number: str) -> dict:
    """Fetch employee photo from HRIS by eid_number.

    Returns dict shaped like account_lookup results so live_ws can reuse the
    account_photo_b64 path for face-match.
    """
    eid = (eid_number or "").strip()
    result: dict = {
        "account_number": None,
        "subject_id": None,
        "resolved": False,
        "customer_name": None,
        "nid_number": None,
        "nid_photo_b64": None,
        "account_photo_b64": None,
        "hris_photo_b64": None,
        "eid_number": eid or None,
        "nid_verified": False,
        "errors": [],
    }
    if not eid:
        result["errors"].append("Empty eid_number")
        return result

    result["subject_id"] = f"hris:{eid}"
    url = f"{HRIS_PHOTOS_URL}/{eid}"
    headers = {
        "conversationId": str(uuid.uuid4()),
        "serviceName": HRIS_SERVICE_NAME,
    }
    print(f"[HRIS] GET {url} serviceName={HRIS_SERVICE_NAME}", flush=True)

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(HRIS_TIMEOUT, connect=5.0)) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code != 200:
                result["errors"].append(f"HRIS photo HTTP {resp.status_code}")
                logger.warning("HRIS photo failed eid=%s status=%s", eid, resp.status_code)
                return result

            content_type = (resp.headers.get("content-type") or "").lower()
            body = resp.content or b""
            if not body:
                result["errors"].append("HRIS returned empty photo body")
                return result

            # Prefer raw image bytes (observed: image/png). Fall back to JSON wrappers.
            if "image/" in content_type or body[:8].startswith(b"\x89PNG") or body[:2] == b"\xff\xd8":
                photo_b64 = base64.b64encode(body).decode("ascii")
            else:
                photo_b64 = _photo_from_json_body(body)
                if not photo_b64:
                    result["errors"].append("HRIS response is not a usable image")
                    return result

            result["hris_photo_b64"] = photo_b64
            # Reuse CBS/account face-match path (templates + account_photo_match fields)
            result["account_photo_b64"] = photo_b64
            result["resolved"] = True
            print(f"[HRIS] photo OK eid={eid} bytes={len(body)} ct={content_type}", flush=True)
            return result
    except (httpx.TimeoutException, httpx.TransportError):
        logger.warning("HRIS photo timed out eid=%s", eid)
        result["errors"].append("HRIS photo request timed out")
        return result
    except Exception as e:
        logger.exception("HRIS photo error eid=%s", eid)
        result["errors"].append(f"HRIS photo failed: {e}")
        return result


def _photo_from_json_body(body: bytes) -> Optional[str]:
    """Extract base64/URL photo if HRIS ever returns JSON instead of raw image."""
    import json

    try:
        data = json.loads(body.decode("utf-8", errors="ignore"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("photo", "photo_base64", "image", "image_base64", "data"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.split(",", 1)[-1].strip()
        if isinstance(val, dict):
            nested = val.get("photo") or val.get("image")
            if isinstance(nested, str) and nested.strip():
                return nested.split(",", 1)[-1].strip()
    success = data.get("success")
    if isinstance(success, dict):
        inner = success.get("data") if isinstance(success.get("data"), dict) else success
        if isinstance(inner, dict):
            for key in ("photo", "photo_base64", "image"):
                val = inner.get(key)
                if isinstance(val, str) and val.strip():
                    return val.split(",", 1)[-1].strip()
    return None
