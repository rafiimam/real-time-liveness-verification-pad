"""Prefetch bank identity + face templates before opening the live camera UI."""

from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.security.auth import require_api_auth
from app.services.account_lookup import resolve_account_number
from app.services.identity_cache import find_cached_identity, put_identity_aliases
from app.services.internal_facematch import prepare_account_templates

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["identity"])


class PrepareIdentityRequest(BaseModel):
    account_number: str = Field(..., min_length=1)
    force: bool = False


class PrepareIdentityResponse(BaseModel):
    ok: bool
    account_number: str
    subject_id: str
    customer_name: Optional[str] = None
    nid_verified: bool = False
    has_nid_photo: bool = False
    has_cbs_photo: bool = False
    nid_faces_detected: int = 0
    cbs_faces_detected: int = 0
    cache_hit: bool = False
    prep_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)


@router.post("/prepare-identity", response_model=PrepareIdentityResponse)
async def prepare_identity(
    body: PrepareIdentityRequest,
    _auth: dict = Depends(require_api_auth),
):
    """Resolve NID/CBS and extract ArcFace templates (cacheable).

    Call from the banking app when a high-value transaction is about to
    require face verify — before opening the SDK camera UI.
    """
    t0 = time.perf_counter()
    acct = body.account_number.strip()

    if not body.force:
        cached = find_cached_identity(acct)
        if cached:
            subject = str(cached.get("account_id") or acct)
            return PrepareIdentityResponse(
                ok=True,
                account_number=acct,
                subject_id=subject,
                customer_name=cached.get("customer_name"),
                nid_verified=bool(cached.get("nid_verified")),
                has_nid_photo=bool(cached.get("nid_photo_b64")),
                has_cbs_photo=bool(cached.get("account_photo_b64")),
                nid_faces_detected=int(cached.get("nid_faces_detected") or 0),
                cbs_faces_detected=int(cached.get("cbs_faces_detected") or 0),
                cache_hit=True,
                prep_ms=round((time.perf_counter() - t0) * 1000, 1),
                errors=list(cached.get("template_errors") or []),
            )

    resolved = await resolve_account_number(acct)
    subject_id = str(resolved.get("subject_id") or acct).strip() or acct

    if not body.force:
        cached = find_cached_identity(acct, subject_id)
        if cached and cached.get("templates_ready"):
            return PrepareIdentityResponse(
                ok=True,
                account_number=acct,
                subject_id=subject_id,
                customer_name=cached.get("customer_name") or resolved.get("customer_name"),
                nid_verified=bool(cached.get("nid_verified") or resolved.get("nid_verified")),
                has_nid_photo=bool(cached.get("nid_photo_b64") or resolved.get("nid_photo_b64")),
                has_cbs_photo=bool(
                    cached.get("account_photo_b64") or resolved.get("account_photo_b64")
                ),
                nid_faces_detected=int(cached.get("nid_faces_detected") or 0),
                cbs_faces_detected=int(cached.get("cbs_faces_detected") or 0),
                cache_hit=True,
                prep_ms=round((time.perf_counter() - t0) * 1000, 1),
                errors=list(cached.get("template_errors") or [])
                + list(resolved.get("errors") or []),
            )

    tmpl = await prepare_account_templates(
        subject_id,
        nid_photo_b64=resolved.get("nid_photo_b64"),
        account_photo_b64=resolved.get("account_photo_b64"),
        account_number=acct,
        force=body.force,
    )

    put_identity_aliases(
        {
            "templates_ready": True,
            "account_id": subject_id,
            "account_number": acct,
            "customer_name": resolved.get("customer_name"),
            "nid_verified": resolved.get("nid_verified", False),
            "nid_photo_b64": resolved.get("nid_photo_b64"),
            "account_photo_b64": resolved.get("account_photo_b64"),
            "cbs_faces_detected": tmpl.get("cbs_faces_detected") or 0,
            "nid_faces_detected": tmpl.get("nid_faces_detected") or 0,
            "template_errors": list(tmpl.get("errors") or []),
        },
        account_number=acct,
        subject_id=subject_id,
    )

    errors = list(resolved.get("errors") or []) + list(tmpl.get("errors") or [])
    return PrepareIdentityResponse(
        ok=bool(resolved.get("resolved")),
        account_number=acct,
        subject_id=subject_id,
        customer_name=resolved.get("customer_name"),
        nid_verified=bool(resolved.get("nid_verified")),
        has_nid_photo=bool(resolved.get("nid_photo_b64")),
        has_cbs_photo=bool(resolved.get("account_photo_b64")),
        nid_faces_detected=int(tmpl.get("nid_faces_detected") or 0),
        cbs_faces_detected=int(tmpl.get("cbs_faces_detected") or 0),
        cache_hit=bool(tmpl.get("cache_hit")),
        prep_ms=round((time.perf_counter() - t0) * 1000, 1),
        errors=errors,
    )
