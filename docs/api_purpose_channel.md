# Live WS API — purpose / channel contract

Base URL: `wss://your-liveness-api.example.com/ws/live?access_token=<key>`

Auth: query `access_token`, `Authorization` header, or `start.access_token`.

## Fields

| Field | Values | Notes |
|-------|--------|--------|
| `purpose` | `facematch` \| `liveness` \| `both` | Default **`both`** (current web app) |
| `channel` | `cbs` \| `nid` \| `hris` \| omit | Omit = match **both** NID + CBS when account is given. Not needed for `purpose=liveness` |
| `account_number` | string | Optional; required for `channel=cbs` and default both-channels web flow |
| `nid_number` | 10 / 13 / 17 digits | Optional; required when `channel=nid` and no account |
| `eid_number` | string | Optional; **required when `channel=hris`** — fetches HRIS employee photo |
| `birth_year` | `YYYY` | Optional; required only for **13-digit** NID |
| `nid_name_en` / `name_en` | string | Optional; helps EC NID photo lookup |
| `session_id` | — | **Not sent by client.** Backend generates it; returned in `ready` and `result`. Enquire later via `GET /session/{id}/result` |
| `photo_base64` | JPEG/PNG | Required for `facematch` / `both`; optional for `liveness` |
| `platform` | `android` \| `ios` \| `web` | Optional; used for capture source tagging |

`ready` echoes only non-empty identity refs among `account_number`, `nid_number`, `eid_number` (Flutter header). **Result body is unchanged.**

---

## 1) Web app today (unchanged) — both + account

**Request `start`**
```json
{
  "type": "start",
  "purpose": "both",
  "account_number": "1234567890123",
  "photo_base64": "<selfie jpeg base64>",
  "platform": "web",
  "access_token": "liveness-pilot-key"
}
```

**`ready`**
```json
{
  "type": "ready",
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "nonce": "f1e2d3c4b5a69788",
  "purpose": "both",
  "channel": null,
  "early_seconds": 3.0,
  "max_seconds": 8.0,
  "min_frames": 20,
  "expires_at": "2026-09-24T09:20:00+00:00"
}
```

**`result` (approved)**
```json
{
  "type": "result",
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "completed",
  "purpose": "both",
  "channel": null,
  "is_approved": true,
  "reason_codes": ["APPROVED"],
  "liveness": true,
  "face_match": true,
  "nid_photo_match": true,
  "nid_photo_match_confidence": 0.90,
  "account_photo_match": false,
  "account_photo_match_confidence": 0.0,
  "customer_name": "AL MAMUN BIN",
  "nid_verified": true,
  "spatial_liveness_score": 0.99,
  "temporal_liveness_score": 0.79,
  "screen_spoof_score": 0.36,
  "frames_received": 22,
  "source": "websocket_web"
}
```

---

## 2) Liveness only (no account)

**Request**
```json
{
  "type": "start",
  "purpose": "liveness",
  "account_number": "",
  "platform": "android"
}
```

**`result`**
```json
{
  "type": "result",
  "purpose": "liveness",
  "channel": null,
  "is_approved": true,
  "reason_codes": ["APPROVED"],
  "liveness": true,
  "face_match": null,
  "nid_photo_match": null,
  "account_photo_match": null
}
```

---

## 3) Face match — CBS only (account required)

**Request**
```json
{
  "type": "start",
  "purpose": "facematch",
  "channel": "cbs",
  "account_number": "1234567890123",
  "photo_base64": "<selfie jpeg base64>",
  "platform": "ios"
}
```

**`result`**
```json
{
  "type": "result",
  "purpose": "facematch",
  "channel": "cbs",
  "is_approved": true,
  "face_match": true,
  "account_photo_match": true,
  "account_photo_match_confidence": 0.88,
  "nid_photo_match": null,
  "liveness": null
}
```
*(PAD is skipped for `purpose=facematch`; `liveness` is `null`.)*

---

## 4) Face match — NID via account number

**Request**
```json
{
  "type": "start",
  "purpose": "facematch",
  "channel": "nid",
  "account_number": "1234567890123",
  "photo_base64": "<selfie jpeg base64>"
}
```

Flow: CBS enquire → NID number → EC photo → match live vs NID.

---

## 5) Face match — NID number only (no account)

**Request (10-digit)**
```json
{
  "type": "start",
  "purpose": "facematch",
  "channel": "nid",
  "nid_number": "1234567890",
  "name_en": "AL MAMUN BIN",
  "photo_base64": "<selfie jpeg base64>"
}
```

**Request (13-digit — needs birth year)**
```json
{
  "type": "start",
  "purpose": "facematch",
  "channel": "nid",
  "nid_number": "1234567890123",
  "birth_year": "1990",
  "photo_base64": "<selfie jpeg base64>"
}
```

**Request (17-digit)**
```json
{
  "type": "start",
  "purpose": "facematch",
  "channel": "nid",
  "nid_number": "19901234567890123",
  "photo_base64": "<selfie jpeg base64>"
}
```

---

## 6) Both purpose + single channel

```json
{
  "type": "start",
  "purpose": "both",
  "channel": "nid",
  "account_number": "1234567890123",
  "photo_base64": "<selfie jpeg base64>"
}
```
Runs liveness **and** NID face-match only (no CBS).

---

## 7) Face match / both — HRIS (`eid_number`)

Fetches employee photo from HRIS (`GET …/hris/photos/{eid}` with headers `conversationId`, `serviceName: liveness`) and matches live vs that photo. Result fields stay the same (`account_photo_match` reflects HRIS match).

**Request**
```json
{
  "type": "start",
  "purpose": "both",
  "channel": "hris",
  "eid_number": "2025040602",
  "account_number": "",
  "nid_number": "",
  "birth_year": "",
  "nid_name_en": "",
  "photo_base64": "<selfie jpg/jpeg/png base64>",
  "platform": "android"
}
```

**`ready` (header fields: only non-empty ids)**
```json
{
  "type": "ready",
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "nonce": "f1e2d3c4b5a69788",
  "purpose": "both",
  "channel": "hris",
  "eid_number": "2025040602",
  "early_seconds": 3.0,
  "max_seconds": 8.0,
  "min_frames": 20,
  "expires_at": "2026-09-24T09:20:00+00:00"
}
```

**`result`** — same schema as other channels (`face_match`, `account_photo_match`, scores, etc.).

---

## Session enquiry

`session_id` is generated by the backend on `start` and returned in `ready` / `result`.
Client never sends it. After verification (or while result is stored):

```http
GET /session/{session_id}/result
Authorization: Bearer <key>
```

Example:
```http
GET https://your-liveness-api.example.com/session/sdk-session-001/result
```

Response: same `VerificationResult` body as WS `result` (without `type` / `frames_received`). Falls back to durable training DB if the in-memory session expired.

---

## Validation errors (WS `error`)

| Situation | Message |
|-----------|---------|
| Bad purpose | `purpose must be one of: both, facematch, liveness` |
| Bad channel | `channel must be one of: cbs, hris, nid` |
| `channel=cbs` without account | `account_number is required when channel=cbs` |
| `channel=nid` without account or nid | `provide account_number or nid_number when channel=nid` |
| `channel=hris` without eid | `eid_number is required when channel=hris` |
| 13-digit NID without year | `birth_year (YYYY) required for 13-digit NID` |
| HRIS photo missing | `Could not fetch employee photo from HRIS` |
