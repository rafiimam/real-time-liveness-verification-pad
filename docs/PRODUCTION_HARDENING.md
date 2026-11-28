# Production hardening — runbook

Branch `prod-hardening`. This covers phase 1 (server) and phase 2 (Android capture).
Phase 3 (new models and fusion) needs new holdout data first; see section 4.

## 1. What changed and why

| Area | Before | After |
|---|---|---|
| Model promotion | Any `/spoof/finetune` call (no auth) could overwrite `swin_uad_finetuned.pth`. Five unaudited promotions happened on 2026-11-24. | Fine-tunes only write `weights/candidates/*.pth`. Production changes only through `POST /spoof/promote`, which needs `X-GPU-Admin-Key` and a passing held-out report whose SHA-256 matches the candidate. Prod is backed up first; `POST /spoof/rollback` restores it. History is kept in `weights/promotions.jsonl`. |
| Checkpoint loading | Mismatched UAD tensors were skipped silently, so the head could run on random weights. | `STRICT_WEIGHTS=true` (default) refuses to start if any UAD tensor is missing. `/health` reports `load_ok`, `missing_uad` and the checkpoint SHA-256. |
| Temporal model | 24 frames, zero-padded with 6 black frames. Required as a gate, but it called 37/39 spoofs live. | Short clips are resampled by index (no black frames). The gate is off by default (`REQUIRE_TEMPORAL=false`) and its weight is forced to 0 while off. |
| Quality gate | Laplacian on the whole frame (upscaled to 720); backlight from a fixed centre box. | Measured on the detected face (Haar, with the oval box as fallback), resized to 160 px. Thresholds were calibrated on 586 sessions (`scripts/calibrate_quality_gate.py`). About 68% of past `BLUR_TOO_LOW` rejects had sharp faces. `QUALITY_METRIC=legacy` switches back. |
| Decision logic | Inlined in the orchestrator; the audit script had its own copy. | `app/services/decision.py` is the single implementation, used by both production and `holdout_eval.py`. |
| Logging | Quality metrics were saved only on failure. | Every result's `timing` holds `quality`, `gates`, and `pad` (all spatial scores, screen components, temporal chunks), ready for training the fusion model later. |
| Labels | `label` defaulted to `auto_label` (the system's own verdict: "spoof" only when the screen heuristic fired). Attacks that beat it were stored as *real* and used for training. | New `label_reviewed_at` column, set by every admin relabel. Training and evaluation use only reviewed rows. Clicking the same label in the admin UI confirms a row. |
| Train/test leakage | The locked audit pack was also the stage-3 training set. | `eval_holdout_accounts` reserves **people**; no training query can read their sessions. A permanent `ever_trained_at` mark survives relabels. |
| Background trainer | Sent the bank/NID reference photo and the face-match frame, labelled with the session label. | Sends `frame` images from reviewed, non-holdout sessions only. Off by default, and it can only produce candidates. |
| CORS | Defaulted to `*`. | Defaults to same-origin; a warning is logged if `*` is set. |
| Android capture | The NV21 copy ignored row/pixel stride, and every frame was JPEG-encoded twice. | `ImageProxy.toBitmap()` (CameraX 1.4) does the conversion; one JPEG encode. |

## 2. Deploy order

1. **GPU server** (internal GPU host):
   - Set `GPU_ADMIN_KEY` to the same value as `GPU_ADMIN_KEY` in `local-api/.env`.
   - Pull the branch and restart uvicorn.
   - Check `curl :8000/health`. `spatial_model.load_ok` must be `true`.
   - If startup fails with `CheckpointMismatchError`, the current prod checkpoint really is missing UAD weights. Restore the last good checkpoint (for example the one from 2026-09-08, if you have it) rather than setting `STRICT_WEIGHTS=false`.
2. **Decision API**: restart. On first boot it adds `ever_trained_at`, `label_reviewed_at` and `eval_holdout_accounts`. All changes are additive.
3. **Rotate secrets.** The previous GPU admin key was committed in `README.md` and is in git history, so treat it as compromised. `VITE_API_KEY` ships inside the web bundle, so it is public by design. For production, the bank's backend should mint a short-lived JWT per transaction (`/auth/token/mint`), and the app should send that instead of a static key.
4. **Android SDK**: rebuild in Android Studio (the `FrameEncoder.kt` change), then test on 3+ devices.

## 3. Daily commands (from `local-api/`)

```powershell
# Unit tests
.\.venv\Scripts\python.exe -m pytest -q -p no:anyio tests

# Re-calibrate quality thresholds from stored traffic
.\.venv\Scripts\python.exe ..\scripts\calibrate_quality_gate.py

# Held-out evaluation (the only numbers fit for a ship decision)
.\.venv\Scripts\python.exe ..\scripts\holdout_eval.py --set holdout --out ..\docs\eval\holdout_latest.json

# Fine-tune -> candidate -> evaluate -> promote (asks before promoting)
.\.venv\Scripts\python.exe ..\scripts\finetune_uad_from_db.py --human-labels-only
.\.venv\Scripts\python.exe ..\scripts\promote_checkpoint.py --list
.\.venv\Scripts\python.exe ..\scripts\promote_checkpoint.py --candidate <name>
.\.venv\Scripts\python.exe ..\scripts\promote_checkpoint.py --rollback
```

Ship limits (env): `EVAL_APCER_MAX=0.01`, `EVAL_BPCER_MAX=0.10` per source, `EVAL_MIN_ATTACK=30`, `EVAL_MIN_LIVE_PER_SOURCE=20`.

## 4. Building a real holdout (prerequisite for phase 3)

Every person currently in the DB has been trained on, so the holdout must be **new people**:

- **People:** at least 50 who have never used the system. Mix ages and skin tones, glasses or none, and indoor, outdoor, dim and backlit settings.
- **Devices:** each person on at least 2 devices across Android, iOS and web, giving at least 20 live sessions per source.
- **Attacks:** at least 300, made against those same people's faces:
  - replay on a phone, a tablet and a laptop at 2–3 distances
  - glossy and matte prints
  - a printed cut-out with the eyes removed
  - a virtual-camera / OBS injection on web
  - a modified client that sends a recorded stream
- **Recording rules:**
  - Record with a dedicated account ID per person (e.g. `eval:P001`).
  - Run `holdout_eval.py --freeze-accounts eval:P001,...` **before** the first session.
  - Label every session in the admin UI so `label_reviewed_at` is set.
- **Using it:** don't tune against it. Score it once per candidate. If you look at its failures to make changes, collect a fresh holdout before you ship.
