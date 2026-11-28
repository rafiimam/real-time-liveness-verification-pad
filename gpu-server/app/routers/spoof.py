"""Spoof detection endpoints: per-frame (spatial) and temporal.

Spatial scoring prefers MTCNN-aligned face crops resized to 224x224 so
inference matches FAS training data. Falls back to full-frame resize when
no face is found (or USE_FACE_CROP=false for bootstrap checkpoints).
"""

import base64
import hmac
import logging
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

from app.config import (
    DEVICE,
    SPATIAL_SPOOF_THRESHOLD,
    SWIN_INPUT_SIZE,
    TEMPORAL_LIVENESS_THRESHOLD,
    USE_FACE_CROP,
)
from app.models.mtcnn_detector import get_detector
from app.models.swin_backbone import get_swin_model, reload_swin_model

logger = logging.getLogger(__name__)
router = APIRouter()

SPATIAL_FACE_CLAHE = os.getenv("SPATIAL_FACE_CLAHE", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
SPATIAL_FACE_CLAHE_CLIP = float(os.getenv("SPATIAL_FACE_CLAHE_CLIP", "2.0"))
SPATIAL_FACE_CLAHE_GRID = int(os.getenv("SPATIAL_FACE_CLAHE_GRID", "8"))

# Mutating endpoints (finetune / candidate / promote / rollback) require this
# key. Unset = those endpoints are disabled (fail closed), never open.
GPU_ADMIN_KEY = os.getenv("GPU_ADMIN_KEY", "").strip()


def require_admin(x_gpu_admin_key: str | None = Header(default=None)) -> None:
    if not GPU_ADMIN_KEY:
        raise HTTPException(status_code=503, detail="GPU_ADMIN_KEY not configured; admin endpoints disabled")
    if not x_gpu_admin_key or not hmac.compare_digest(x_gpu_admin_key, GPU_ADMIN_KEY):
        raise HTTPException(status_code=401, detail="invalid X-GPU-Admin-Key")


def _decode_bgr(image_b64: str) -> np.ndarray | None:
    img_bytes = base64.b64decode(image_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return image


def full_frame_to_swin_tensor(bgr: np.ndarray) -> torch.Tensor:
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (SWIN_INPUT_SIZE, SWIN_INPUT_SIZE))
    tensor = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0
    return (tensor - 0.5) / 0.5


def _apply_mild_clahe_bgr(bgr: np.ndarray) -> np.ndarray:
    """Light L-channel CLAHE to lift underexposed faces without washing texture."""
    if bgr is None or bgr.size == 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=max(0.5, SPATIAL_FACE_CLAHE_CLIP),
        tileGridSize=(max(2, SPATIAL_FACE_CLAHE_GRID), max(2, SPATIAL_FACE_CLAHE_GRID)),
    )
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def face_crop_to_swin_tensor(bgr: np.ndarray) -> torch.Tensor | None:
    """MTCNN-align best face, optional mild CLAHE, resize to 224x224 in [-1, 1]."""
    detector = get_detector()
    crop = detector.get_best_face(bgr)  # (3, 112, 112) in roughly [-1, 1]
    if crop is None:
        return None
    if SPATIAL_FACE_CLAHE:
        arr = (
            (crop.detach().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5
        ).clip(0, 255).astype(np.uint8)
        bgr_face = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        bgr_face = _apply_mild_clahe_bgr(bgr_face)
        rgb = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(SWIN_INPUT_SIZE, SWIN_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        return tensor.squeeze(0)

    crop = crop.unsqueeze(0)
    crop = F.interpolate(
        crop, size=(SWIN_INPUT_SIZE, SWIN_INPUT_SIZE), mode="bilinear", align_corners=False
    )
    return crop.squeeze(0)


def prepare_swin_input(bgr: np.ndarray) -> tuple[torch.Tensor, bool]:
    """Return (tensor, face_detected)."""
    if USE_FACE_CROP:
        crop = face_crop_to_swin_tensor(bgr)
        if crop is not None:
            return crop, True
        logger.warning("No face for spatial score — falling back to full frame")
    return full_frame_to_swin_tensor(bgr), False


def face_crop_to_temporal_rgb(bgr: np.ndarray) -> np.ndarray | None:
    detector = get_detector()
    crop = detector.get_best_face(bgr)
    if crop is None:
        return None
    arr = ((crop.detach().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def prepare_temporal_rgb(bgr: np.ndarray) -> np.ndarray:
    if USE_FACE_CROP:
        crop = face_crop_to_temporal_rgb(bgr)
        if crop is not None:
            return crop
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (112, 112))


class SpoofFrameRequest(BaseModel):
    image_base64: str
    # "prod" (default) or "candidate" — candidate is for shadow evaluation only.
    model: str = "prod"


class SpoofFrameResponse(BaseModel):
    spoof_score: float
    is_live: bool
    face_detected: bool = True
    model: str = "prod"


@router.post("/frame", response_model=SpoofFrameResponse)
async def spoof_frame(req: SpoofFrameRequest):
    from app.models.swin_backbone import get_candidate_model

    slot = (req.model or "prod").strip().lower()
    if slot == "candidate":
        model = get_candidate_model()
        if model is None:
            raise HTTPException(status_code=409, detail="no candidate loaded")
    else:
        slot = "prod"
        model = get_swin_model()
    bgr = _decode_bgr(req.image_base64)
    if bgr is None:
        return SpoofFrameResponse(spoof_score=1.0, is_live=False, face_detected=False, model=slot)

    tensor, face_detected = prepare_swin_input(bgr)
    tensor = tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        score = model.get_spoof_score(tensor)

    spoof_val = float(score[0])
    return SpoofFrameResponse(
        spoof_score=spoof_val,
        is_live=spoof_val < SPATIAL_SPOOF_THRESHOLD,
        face_detected=face_detected,
        model=slot,
    )


class SpoofTemporalRequest(BaseModel):
    frames_base64: list[str]


class SpoofTemporalResponse(BaseModel):
    liveness_score: float
    is_live: bool
    chunk_scores: list[float]
    faces_used: int = 0


@router.post("/temporal", response_model=SpoofTemporalResponse)
async def spoof_temporal(req: SpoofTemporalRequest):
    """Temporal liveness via 3D CNN on face crops (or full frames)."""
    from app.models.temporal_3dcnn import get_temporal_model, CHUNK_FRAMES

    model = get_temporal_model()
    frames = []
    faces_used = 0
    for b64 in req.frames_base64:
        bgr = _decode_bgr(b64)
        if bgr is None:
            continue
        if USE_FACE_CROP:
            crop = face_crop_to_temporal_rgb(bgr)
            if crop is not None:
                frames.append(crop)
                faces_used += 1
                continue
        frames.append(prepare_temporal_rgb(bgr))

    if not frames:
        return SpoofTemporalResponse(
            liveness_score=0.0,
            is_live=False,
            chunk_scores=[],
            faces_used=0,
        )

    frames_np = np.array(frames, dtype=np.float32) / 255.0

    # Build full CHUNK_FRAMES chunks. Short tails used to be zero-padded with
    # black frames (24 live frames -> 6 black), which the model reads as a
    # hard cut and scores as fake. Resample by index instead so every chunk is
    # real footage; the tail chunk overlaps the previous one when needed.
    from app.models.chunking import chunk_indices

    chunk_scores = []
    for idx in chunk_indices(len(frames_np), CHUNK_FRAMES):
        chunk = frames_np[idx]
        tensor = torch.from_numpy(chunk).permute(3, 0, 1, 2).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            score = model(tensor)
        chunk_scores.append(float(score[0]))

    avg_score = sum(chunk_scores) / len(chunk_scores) if chunk_scores else 1.0
    liveness = 1.0 - avg_score

    return SpoofTemporalResponse(
        liveness_score=liveness,
        is_live=liveness > TEMPORAL_LIVENESS_THRESHOLD,
        chunk_scores=chunk_scores,
        faces_used=faces_used,
    )


class FinetuneSample(BaseModel):
    image_base64: str
    label: int  # 0=real, 1=spoof


class FinetuneRequest(BaseModel):
    samples: list[FinetuneSample]
    epochs: int = 2
    lr: float = 1e-4
    promote: bool = False
    # Unfreeze Swin stage-3 blocks that feed UAD. Head-only cannot separate
    # this phone's live faces from screen replay.
    train_stage3: bool = False
    spoof_weight: float | None = None


class FinetuneResponse(BaseModel):
    status: str
    n_real: int = 0
    n_spoof: int = 0
    epochs: int = 0
    mean_loss: float | None = None
    weights: str | None = None
    device: str | None = None
    promoted: bool = False
    error: str | None = None


def _unfreeze_stage3(model, from_block_1based: int = 5) -> int:
    """Unfreeze Stage-3 blocks from the UAD attach point through the stage end."""
    for p in model.backbone.parameters():
        p.requires_grad = False
    blocks = model._stage3_blocks
    n = 0
    if blocks is not None and len(blocks) > 0:
        start = max(0, min(int(from_block_1based) - 1, len(blocks) - 1))
        for i, block in enumerate(blocks):
            if i < start:
                continue
            for p in block.parameters():
                p.requires_grad = True
                n += p.numel()
    else:
        # Parameter-name fallback when timm hides the stage ModuleList.
        start = max(0, int(from_block_1based) - 1)
        prefix_tuple = tuple(
            token
            for stem in ("layers", "stages", "layers_", "stages_")
            for i in range(start, 32)
            for token in (
                f"{stem}.2.blocks.{i}.",
                f"{stem}2.blocks.{i}.",
            )
        )
        matched = False
        for name, p in model.backbone.named_parameters():
            if any(tok in name for tok in prefix_tuple):
                p.requires_grad = True
                n += p.numel()
                matched = True
        if not matched:
            named = [name for name, _ in model.backbone.named_parameters()]
            sample = ", ".join(named[:12])
            raise RuntimeError(
                "Swin stage-3 blocks not found; cannot upgrade backbone. "
                f"param_sample={sample}"
            )
    for p in model.uad.parameters():
        p.requires_grad = True
    return n


def _run_uad_finetune(
    samples: list[FinetuneSample],
    epochs: int,
    lr: float,
    promote: bool = False,
    train_stage3: bool = False,
    spoof_weight: float | None = None,
) -> FinetuneResponse:
    """Fine-tune UAD (optionally Stage-3) and save the result as a candidate."""
    from app.config import SWIN_UAD_WEIGHTS
    from app.models.swin_backbone import SwinLivenessModel

    tensors: list[torch.Tensor] = []
    labels: list[float] = []
    n_real = n_spoof = 0
    for s in samples:
        bgr = _decode_bgr(s.image_base64)
        if bgr is None:
            continue
        tensor, _ = prepare_swin_input(bgr)
        tensors.append(tensor)
        y = 1.0 if int(s.label) == 1 else 0.0
        labels.append(y)
        if y >= 0.5:
            n_spoof += 1
        else:
            n_real += 1

    if n_real < 2 or n_spoof < 2:
        return FinetuneResponse(
            status="skipped_unbalanced",
            n_real=n_real,
            n_spoof=n_spoof,
            error="need at least 2 real and 2 spoof images",
        )
    if len(tensors) < 4:
        return FinetuneResponse(status="skipped_too_small", n_real=n_real, n_spoof=n_spoof)

    x = torch.stack(tensors).to(DEVICE)
    y = torch.tensor(labels, dtype=torch.float32, device=DEVICE)

    model = SwinLivenessModel(pretrained=True).to(DEVICE)
    if SWIN_UAD_WEIGHTS and os.path.isfile(SWIN_UAD_WEIGHTS):
        state = torch.load(SWIN_UAD_WEIGHTS, map_location=DEVICE, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        from app.models.swin_backbone import _load_compatible_state

        _load_compatible_state(model, state, label=SWIN_UAD_WEIGHTS)

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.uad.parameters():
        p.requires_grad = True

    if train_stage3:
        n_unfrozen = _unfreeze_stage3(model, from_block_1based=5)
        logger.info("Stage-3 upgrade: unfrozen params=%s from block 5", n_unfrozen)
        backbone_params = [
            p for p in model.backbone.parameters() if p.requires_grad
        ]
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * 0.25},
                {"params": list(model.uad.parameters()), "lr": lr},
            ],
            weight_decay=0.01,
        )
    else:
        opt = torch.optim.AdamW(model.uad.parameters(), lr=lr)
    # Spoof-weighted BCE: false accepts (missed spoofs) cost more than FRR.
    # Stage-3 live upgrade uses equal class weight so live faces are not
    # pushed back into the spoof cluster.
    if spoof_weight is not None:
        spoof_w = float(spoof_weight)
    elif train_stage3:
        spoof_w = 1.0
    else:
        spoof_w = float(os.getenv("SPOOF_LOSS_WEIGHT", "2.5"))
    # BCELoss does not take pos_weight; emulate per-sample weights.
    model.train()
    losses: list[float] = []
    bs = min(2 if train_stage3 else 8, len(tensors))
    epochs = max(1, min(int(epochs), 12 if train_stage3 else 10))

    for _ in range(epochs):
        perm = torch.randperm(len(tensors), device=DEVICE)
        for i in range(0, len(tensors), bs):
            idx = perm[i : i + bs]
            if int(idx.numel()) < 2:
                continue
            opt.zero_grad()
            out = model.get_spoof_score(x[idx])
            yb = y[idx]
            raw = torch.nn.functional.binary_cross_entropy(out, yb, reduction="none")
            w = torch.where(yb >= 0.5, torch.full_like(yb, spoof_w), torch.ones_like(yb))
            loss = (raw * w).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

    from app.models import registry

    # Fine-tunes ALWAYS land as a candidate. Production changes only through
    # POST /spoof/promote, which requires a passing held-out eval report.
    out_path = registry.new_candidate_path("stage3" if train_stage3 else "head")
    torch.save(model.state_dict(), out_path)
    if promote or os.getenv("PROMOTE_INCREMENTAL_WEIGHTS", "").strip():
        logger.warning(
            "promote flag / PROMOTE_INCREMENTAL_WEIGHTS ignored: run "
            "scripts/promote_checkpoint.py to evaluate and promote %s",
            os.path.basename(out_path),
        )

    mean_loss = float(sum(losses) / len(losses)) if losses else None
    logger.info(
        "UAD finetune done n_real=%s n_spoof=%s epochs=%s mean_loss=%.4f -> candidate %s",
        n_real,
        n_spoof,
        epochs,
        mean_loss or -1.0,
        out_path,
    )
    return FinetuneResponse(
        status="trained",
        n_real=n_real,
        n_spoof=n_spoof,
        epochs=epochs,
        mean_loss=mean_loss,
        weights=os.path.basename(out_path),
        device=str(DEVICE),
        promoted=False,
    )


# ---------------------------------------------------------------- registry

class CandidateRequest(BaseModel):
    candidate: str


class PromoteRequest(BaseModel):
    candidate: str
    eval_report: dict
    # Emergency override of failed metric checks; logged permanently.
    break_glass_reason: str = ""


@router.get("/candidates", dependencies=[Depends(require_admin)])
async def candidates():
    from app.models import registry
    from app.models.swin_backbone import LOAD_REPORTS, candidate_path

    return {
        "candidates": registry.list_candidates(),
        "loaded_candidate": os.path.basename(candidate_path() or "") or None,
        "prod": {"path": registry.PROD_PATH, "sha256": registry.sha256(registry.PROD_PATH)},
        "load_reports": LOAD_REPORTS,
        "history": registry.history(),
    }


@router.post("/candidate/load", dependencies=[Depends(require_admin)])
async def candidate_load(req: CandidateRequest):
    import asyncio

    from app.models import registry
    from app.models.swin_backbone import LOAD_REPORTS, CheckpointMismatchError, load_candidate_model

    try:
        path = registry.resolve_candidate(req.candidate)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    try:
        await asyncio.to_thread(load_candidate_model, path)
    except CheckpointMismatchError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"loaded": req.candidate, "sha256": registry.sha256(path), "report": LOAD_REPORTS.get("candidate")}


@router.post("/candidate/unload", dependencies=[Depends(require_admin)])
async def candidate_unload():
    from app.models.swin_backbone import unload_candidate_model

    unload_candidate_model()
    return {"unloaded": True}


@router.post("/promote", dependencies=[Depends(require_admin)])
async def promote_candidate(req: PromoteRequest):
    import asyncio

    from app.models import registry

    try:
        entry = registry.promote(req.candidate, req.eval_report, req.break_glass_reason)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    try:
        await asyncio.to_thread(reload_swin_model)
    except Exception as e:  # keep serving the old in-memory model; roll file back
        logger.exception("reload after promote failed — rolling back file")
        registry.rollback()
        raise HTTPException(status_code=500, detail=f"reload failed, rolled back: {e}")
    return entry


@router.post("/rollback", dependencies=[Depends(require_admin)])
async def rollback_prod():
    import asyncio

    from app.models import registry

    try:
        entry = registry.rollback()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    await asyncio.to_thread(reload_swin_model)
    return entry


@router.post("/finetune", response_model=FinetuneResponse, dependencies=[Depends(require_admin)])
async def spoof_finetune(req: FinetuneRequest):
    """Incremental UAD fine-tune from labeled phone captures (called by local-api)."""
    import asyncio

    if not req.samples:
        return FinetuneResponse(status="skipped_empty", error="no samples")
    # Cap payload size for safety. Stage-3 upgrade needs both fail-live and replay.
    cap = 384 if req.train_stage3 else 256
    samples = req.samples[:cap]
    try:
        return await asyncio.to_thread(
            _run_uad_finetune,
            samples,
            req.epochs,
            req.lr,
            req.promote,
            req.train_stage3,
            req.spoof_weight,
        )
    except Exception as e:
        logger.exception("UAD finetune failed")
        return FinetuneResponse(status="error", error=str(e))
