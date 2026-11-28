"""Request purpose / channel validation for live verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


PURPOSES = frozenset({"facematch", "liveness", "both"})
CHANNELS = frozenset({"cbs", "nid", "hris"})


@dataclass
class PurposeRequest:
    purpose: str  # facematch | liveness | both
    channel: Optional[str]  # cbs | nid | hris | None
    account_number: Optional[str]
    nid_number: Optional[str]
    name_en: Optional[str]
    birth_year: Optional[str]
    eid_number: Optional[str]
    session_id: Optional[str]  # always server-generated; ignored if client sends one
    error: Optional[str] = None

    @property
    def need_facematch(self) -> bool:
        return self.purpose in ("facematch", "both")

    @property
    def need_liveness(self) -> bool:
        return self.purpose in ("liveness", "both")

    @property
    def use_cbs(self) -> bool:
        if not self.need_facematch:
            return False
        # HRIS photo is matched via the same account_photo_b64 / CBS template path
        return self.channel in (None, "cbs", "hris")

    @property
    def use_nid(self) -> bool:
        if not self.need_facematch:
            return False
        return self.channel in (None, "nid")

    @property
    def use_hris(self) -> bool:
        if not self.need_facematch:
            return False
        return self.channel == "hris"

    def identity_header_fields(self) -> dict[str, str]:
        """Non-empty identity refs for Flutter header display."""
        out: dict[str, str] = {}
        if self.account_number:
            out["account_number"] = self.account_number
        if self.nid_number:
            out["nid_number"] = self.nid_number
        if self.eid_number:
            out["eid_number"] = self.eid_number
        return out


def _norm(s: Any) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip()
    return t or None


def parse_nid_number(
    raw: str,
    *,
    birth_year: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (api_field, nid_for_api, error).

    Accepts 10 / 13 / 17 digit NIDs. 13-digit needs birth_year (YYYY) → 17-digit.
    """
    digits = "".join(ch for ch in (raw or "") if ch.isdigit())
    if len(digits) == 10:
        return "nid10Digit", digits, None
    if len(digits) == 17:
        return "nid17Digit", digits, None
    if len(digits) == 13:
        year = "".join(ch for ch in (birth_year or "") if ch.isdigit())
        if len(year) != 4:
            return None, None, "birth_year (YYYY) required for 13-digit NID"
        return "nid17Digit", year + digits, None
    return None, None, "nid_number must be 10, 13, or 17 digits"


def parse_purpose_request(msg: dict) -> PurposeRequest:
    """Parse and validate purpose/channel/account/nid/eid from a WS start body."""
    purpose = (_norm(msg.get("purpose")) or "both").lower()
    if purpose not in PURPOSES:
        return PurposeRequest(
            purpose="both",
            channel=None,
            account_number=None,
            nid_number=None,
            name_en=None,
            birth_year=None,
            eid_number=None,
            session_id=None,
            error=f"purpose must be one of: {', '.join(sorted(PURPOSES))}",
        )

    channel_raw = _norm(msg.get("channel"))
    channel = channel_raw.lower() if channel_raw else None
    if channel is not None and channel not in CHANNELS:
        return PurposeRequest(
            purpose=purpose,
            channel=None,
            account_number=None,
            nid_number=None,
            name_en=None,
            birth_year=None,
            eid_number=None,
            session_id=None,
            error=f"channel must be one of: {', '.join(sorted(CHANNELS))}",
        )

    account_number = _norm(
        msg.get("account_number")
        or msg.get("accountNumber")
        or msg.get("account_id")
    )
    # Treat sentinel / placeholder as empty for purpose rules
    if account_number and account_number.upper() in ("MOBILE_USER", "NULL", "NONE"):
        account_number = None

    nid_number = _norm(msg.get("nid_number") or msg.get("nidNumber") or msg.get("nid"))
    name_en = _norm(
        msg.get("nid_name_en")
        or msg.get("nidNameEn")
        or msg.get("name_en")
        or msg.get("nameEn")
        or msg.get("customer_name")
    )
    birth_year = _norm(msg.get("birth_year") or msg.get("birthYear"))
    eid_number = _norm(msg.get("eid_number") or msg.get("eidNumber") or msg.get("eid"))
    # session_id is always minted server-side — never accepted from the client
    session_id = None

    err: Optional[str] = None
    if purpose == "liveness":
        # account / nid / eid / channel all optional
        pass
    elif purpose in ("facematch", "both"):
        if channel == "cbs":
            if not account_number:
                err = "account_number is required when channel=cbs"
        elif channel == "nid":
            if not account_number and not nid_number:
                err = "provide account_number or nid_number when channel=nid"
            elif nid_number and not account_number:
                api_field, _, nid_err = parse_nid_number(nid_number, birth_year=birth_year)
                if nid_err:
                    err = nid_err
                elif not api_field:
                    err = "invalid nid_number"
        elif channel == "hris":
            if not eid_number:
                err = "eid_number is required when channel=hris"
        else:
            # Default / web: both bank channels — account number required
            if not account_number:
                err = (
                    "account_number is required when purpose is facematch/both "
                    "without channel (matches NID+CBS)"
                )

    return PurposeRequest(
        purpose=purpose,
        channel=channel,
        account_number=account_number,
        nid_number=nid_number,
        name_en=name_en,
        birth_year=birth_year,
        eid_number=eid_number,
        session_id=session_id,
        error=err,
    )
