# Liveness Verification System

Real-time face matching + liveness detection for high-value banking transactions.

## Architecture

- **local-api/** — FastAPI decision engine (session, orchestration, WebSocket live stream)
- **gpu-server/** — GPU inference (MTCNN, Swin+UAD, ArcFace, 3D ResNet)
- **mobile-web/** — Mobile browser app for live 10s camera streaming
- **scripts/** — Training, dataset merge, threshold calibration, smoke tests

## Run commands (copy-paste)

### GPU inference — `localhost:8000`

Project lives on `/var` (home was full). Prefer the real path; a symlink still exists at `/home/eai/LivenessVerification` → `/var/eai/LivenessVerification`.

SSH as `eai`, then:

```bash
cd /var/eai/LivenessVerification/gpu-server
# stop whatever is on 8000 (if needed)
fuser -k 8000/tcp 2>/dev/null || pkill -f "uvicorn app.main:app --host 0.0.0.0 --port 8000" || true
# start detached so it survives SSH disconnect
setsid .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 \
  >/tmp/gpu-8000.log 2>&1 < /dev/null &
# check
ss -lptn | grep 8000
curl -sS http://127.0.0.1:8000/health
```

Foreground alternative (same host):

```bash
cd /var/eai/LivenessVerification/gpu-server
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Decision API — this machine `:8001`

PowerShell from the repo:

```powershell
cd F:\Project\LivenessVerification\local-api
# if port is stuck: find and kill the old process
netstat -ano | findstr "LISTENING" | findstr ":8001"
# Stop-Process -Id <PID> -Force
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --env-file .env
```

### URLs after both are up

| URL | Purpose |
|-----|---------|
| `http://127.0.0.1:8001/health` | Decision API health |
| `http://127.0.0.1:8001/app/` | Mobile live web app |
| `http://127.0.0.1:8001/admin-ui/` | Admin panel (sessions, labels, production bar) |
| `http://localhost:8000/health` | GPU inference health |

Admin key header: `X-Admin-Key: <ADMIN_API_KEY from local-api/.env>`. Never commit real keys.

### Useful ops (same machines)

```powershell
# Locked live+replay audit (FAR/FRR ship gate)
cd F:\Project\LivenessVerification\local-api
.\.venv\Scripts\python.exe ..\scripts\run_locked_audit.py

# Stage-3 spatial upgrade (do NOT pass --promote until audit ships)
.\.venv\Scripts\python.exe ..\scripts\finetune_uad_from_db.py --train-stage3 --epochs 6 --lr 2e-5

# Head-only incremental (legacy; usually not enough for live FRR)
.\.venv\Scripts\python.exe ..\scripts\finetune_uad_from_db.py --human-labels-only --min-pk 273 --max-pk 304 --real-n 140 --spoof-ratio 0.8 --epochs 4 --lr 2e-5
```

**GPU memory note:** Qwen / `llama-server` on `:4002` can fill the card (~11GB). Pause it before finetune or TorchServe OCR (`:3333` / `text_recognizer`); resume after. Liveness on `:8000` and OCR share that GPU — keep only what you need.

### Dev mode: liveness only

Set in `local-api/.env`:

```
SKIP_FACE_MATCH=true
```

When enabled, face-match APIs are **not** called; `face_match` is always `true` and approval depends only on injection + spatial + temporal liveness. **Do not use in production.**

## Mobile live stream (real environment)

1. Open **`/app/`** on the phone (must be **HTTPS** when internet-exposed — browser camera requires secure context)
2. Confirm API URL (defaults to same origin)
3. **Open camera** → **Capture photo** → **Start 10s live stream**
4. App sends JPEG frames over WebSocket `/ws/live` in real time
5. Server returns match + liveness decision

### Internet deploy (recommended)

Expose the API with HTTPS (nginx + Let's Encrypt, Cloudflare Tunnel, or your reverse proxy).

Example nginx: [`deploy/nginx-liveness.conf`](deploy/nginx-liveness.conf)

Quick tunnel for testing:

```bash
cloudflared tunnel --url http://127.0.0.1:8001
```

### WebSocket protocol

- `start` + reference `photo_base64`
- many `frame` messages (~8 fps JPEG)
- `end` → server replies with `result`

## Training liveness models (GPU host)

Untrained UAD / temporal heads produce near-random scores (real users often fail). Train on the GPU machine, then place checkpoints under `gpu-server/weights/`.

### 1. Prepare data

Academic FAS datasets need registration (`scripts/download_datasets.sh`). Layout:

```
/data/fas_merged/{real,spoof}/*.jpg
/data/temporal_merged/{real,fake}/*.mp4
```

Merge helpers:

```bash
python scripts/merge_fas_dataset.py --sources /data/celeba_spoof /data/casia_fasd --output /data/fas_merged
python scripts/merge_temporal_dataset.py --sources /data/replay_attack --output /data/temporal_merged
```

Bootstrap pipeline data (replace before production):

```bash
python scripts/prepare_bootstrap_dataset.py --output /data --n-images 2000 --n-videos 40
```

### 2. Train

```bash
cd gpu-server && source .venv/bin/activate

python ../scripts/train_uad.py \
  --data-dir /data/fas_merged \
  --output-dir ./weights \
  --batch-size 32 --epochs 20 --finetune-epochs 10

python ../scripts/train_temporal.py \
  --data-dir /data/temporal_merged \
  --output-dir ./weights \
  --batch-size 8 --epochs 15
```

Checkpoints loaded automatically on GPU API start:

- `weights/swin_uad_finetuned.pth` (or `swin_uad_best.pth`)
- `weights/temporal_3dcnn_best.pth`

Override via `SWIN_UAD_WEIGHTS` / `TEMPORAL_WEIGHTS`.

For **bootstrap** synthetic datasets (no real faces for MTCNN), start the GPU API with:

```bash
export USE_FACE_CROP=false
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For production FAS face-crop datasets, keep the default `USE_FACE_CROP=true`.

### 3. Calibrate thresholds

```bash
python scripts/calibrate_thresholds.py \
  --fas-dir /data/fas_merged \
  --temporal-dir /data/temporal_merged \
  --gpu-url http://127.0.0.1:8000 \
  --target-far 0.01
```

Copy recommended values into `local-api/.env`:

```
SPATIAL_LIVENESS_THRESHOLD=...
TEMPORAL_LIVENESS_THRESHOLD=...
```

## API summary

| Endpoint | Purpose |
|----------|---------|
| `GET /app/` | Mobile live web app |
| `WS /ws/live` | Real-time frame stream + decision (preferred) |
| `POST /verify` | Photo + video upload (disable with `ALLOW_VERIFY_UPLOAD=false`) |
| `POST /session/create` | Create session (API key / JWT) |
| `POST /session/{id}/stream` | Upload recorded video |
| `POST /auth/token/mint` | Mint short-lived JWT (admin key) |
| `GET /auth/status` | Whether auth is required |

## Android Liveness SDK

Native Android client lives in [`android-sdk/`](android-sdk/). Public field is **account number**.

See [`android-sdk/README.md`](android-sdk/README.md) for integration (module / AAR / sample app).

See [docs/pilot-metrics.md](docs/pilot-metrics.md) and [docs/native-sdk-attestation.md](docs/native-sdk-attestation.md).

Required for pilot exposure:

- `AUTH_REQUIRED=true` + `API_KEY` / `ADMIN_API_KEY`
- `SKIP_FACE_MATCH=false`, `REQUIRE_SPATIAL=true`, `REQUIRE_TEMPORAL=true`
- `FACE_MATCH_FAIL_CLOSED=true`, `REQUIRE_NONCE=true`, `SESSION_TTL_SECONDS=120`
- HTTPS via [deploy/nginx-liveness.conf](deploy/nginx-liveness.conf)
- Mobile app: Settings → API key, or open `/app/?key=YOUR_API_KEY`

```powershell
# FAR/FRR on labeled DB sessions
cd local-api
.\.venv\Scripts\python.exe ..\scripts\pilot_metrics.py --ids 4,5,7,24,25,26,27,28
```

## Notes

- Face match: bank API → Azure Face → GPU ArcFace; **fail-closed** if all fail
- Spatial / temporal inference uses **MTCNN face crops** (aligned with FAS training)
- Camera on mobile **requires HTTPS** (or localhost) when not on a secure context
- Web capture is soft trust; native SDK + attestation is required for exact-device proof


cd F:\Project\LivenessVerification\local-api
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --env-file .env