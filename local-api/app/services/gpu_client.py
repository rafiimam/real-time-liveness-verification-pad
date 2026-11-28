"""HTTP client for GPU inference server (shared connection pool)."""

from __future__ import annotations

import asyncio
import base64
import os
from typing import Optional

import cv2
import httpx
import numpy as np

GPU_SERVER_URL = os.getenv("GPU_SERVER_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = float(os.getenv("GPU_TIMEOUT", "120"))
TEMPORAL_TIMEOUT = float(os.getenv("GPU_TEMPORAL_TIMEOUT", "180"))
# Cap upload resolution — tall iPhone JPEGs (1280x2276) dominate encode+GPU time.
GPU_ENCODE_MAX_LONG = int(os.getenv("GPU_ENCODE_MAX_LONG", "720"))
GPU_JPEG_QUALITY = int(os.getenv("GPU_JPEG_QUALITY", "85"))

_client: httpx.AsyncClient | None = None
_client_lock = asyncio.Lock()


def _encode_jpeg_b64(image: np.ndarray, *, max_long: int | None = None) -> str:
    img = image
    cap = int(max_long if max_long is not None else GPU_ENCODE_MAX_LONG)
    if cap > 0 and img is not None and getattr(img, "size", 0) > 0:
        h, w = img.shape[:2]
        long = max(h, w)
        if long > cap:
            scale = cap / float(long)
            img = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
    ok, buf = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), GPU_JPEG_QUALITY]
    )
    if not ok:
        raise ValueError("JPEG encode failed")
    return base64.b64encode(buf).decode()


async def _get_client() -> httpx.AsyncClient:
    """Reuse one AsyncClient across calls (TCP keepalive)."""
    global _client
    if _client is not None and not _client.is_closed:
        return _client
    async with _client_lock:
        if _client is None or _client.is_closed:
            _client = httpx.AsyncClient(
                timeout=httpx.Timeout(TIMEOUT, connect=10.0),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return _client


async def detect_faces(image: np.ndarray) -> list[dict]:
    """Call GPU /detect endpoint."""
    b64 = _encode_jpeg_b64(image)
    client = await _get_client()
    resp = await client.post(f"{GPU_SERVER_URL}/detect", json={"image_base64": b64})
    resp.raise_for_status()
    return resp.json()["faces"]


async def get_embedding(image: np.ndarray) -> Optional[list[float]]:
    """Call GPU /embedding endpoint."""
    b64 = _encode_jpeg_b64(image, max_long=max(GPU_ENCODE_MAX_LONG, 960))
    client = await _get_client()
    resp = await client.post(f"{GPU_SERVER_URL}/embedding", json={"image_base64": b64})
    resp.raise_for_status()
    data = resp.json()
    if data["dimension"] == 0:
        return None
    return data["embedding"]


async def extract_face_templates(
    image: np.ndarray,
    *,
    document_mode: bool = True,
    min_prob: float = 0.85,
    include_crop_jpeg: bool = True,
) -> list[dict]:
    """Call GPU /faces/templates — MTCNN multi-face + ArcFace embeddings.

    Returns list of {face_index, bbox, confidence, embedding, crop_jpeg_b64?}.
    """
    b64 = _encode_jpeg_b64(image, max_long=max(GPU_ENCODE_MAX_LONG, 960))
    client = await _get_client()
    resp = await client.post(
        f"{GPU_SERVER_URL}/faces/templates",
        json={
            "image_base64": b64,
            "document_mode": document_mode,
            "min_prob": min_prob,
            "include_crop_jpeg": include_crop_jpeg,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    return list(data.get("faces") or [])


GPU_ADMIN_KEY = os.getenv("GPU_ADMIN_KEY", "").strip()


def _admin_headers() -> dict:
    if not GPU_ADMIN_KEY:
        raise RuntimeError("GPU_ADMIN_KEY not set — required for GPU training/registry calls")
    return {"X-GPU-Admin-Key": GPU_ADMIN_KEY}


async def get_spoof_detail(image: np.ndarray, model: str = "prod") -> dict:
    """Call GPU /spoof/frame; returns {spoof_score, face_detected}.

    face_detected=False means the GPU found no face and scored the whole
    frame instead. That score is meaningless for PAD and must not count as live.
    """
    b64 = _encode_jpeg_b64(image)
    client = await _get_client()
    resp = await client.post(
        f"{GPU_SERVER_URL}/spoof/frame", json={"image_base64": b64, "model": model}
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        "spoof_score": float(data["spoof_score"]),
        "face_detected": bool(data.get("face_detected", True)),
    }


async def get_spoof_score(image: np.ndarray, model: str = "prod") -> float:
    return (await get_spoof_detail(image, model=model))["spoof_score"]


async def registry_call(method: str, path: str, payload: dict | None = None) -> dict:
    """Admin-keyed GPU registry endpoints: candidates / candidate/load / promote / rollback."""
    client = await _get_client()
    resp = await client.request(
        method,
        f"{GPU_SERVER_URL}/spoof/{path.lstrip('/')}",
        json=payload,
        headers=_admin_headers(),
        timeout=600.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"GPU {path} -> {resp.status_code}: {resp.text[:500]}")
    return resp.json()


async def get_temporal_liveness(frames: list[np.ndarray]) -> dict:
    """Call GPU /spoof/temporal endpoint with frame batch."""
    frames_b64 = [_encode_jpeg_b64(frame) for frame in frames]

    client = await _get_client()
    resp = await client.post(
        f"{GPU_SERVER_URL}/spoof/temporal",
        json={"frames_base64": frames_b64},
        timeout=TEMPORAL_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


async def process_full_stream(video_bytes: bytes) -> dict:
    """Upload full video to GPU /process-stream endpoint."""
    client = await _get_client()
    resp = await client.post(
        f"{GPU_SERVER_URL}/process-stream",
        files={"video": ("stream.mp4", video_bytes, "video/mp4")},
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()


async def finetune_uad(
    samples: list[tuple[np.ndarray, int]],
    epochs: int = 2,
    lr: float = 1e-4,
    promote: bool = False,
    train_stage3: bool = False,
    spoof_weight: float | None = None,
) -> dict:
    """POST labeled frames to GPU /spoof/finetune (0=real, 1=spoof)."""
    payload = []
    for image, label in samples:
        _, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        payload.append(
            {
                "image_base64": base64.b64encode(buf).decode(),
                "label": int(label),
            }
        )
    client = await _get_client()
    resp = await client.post(
        f"{GPU_SERVER_URL}/spoof/finetune",
        json={
            "samples": payload,
            "epochs": epochs,
            "lr": lr,
            "promote": bool(promote),
            "train_stage3": bool(train_stage3),
            "spoof_weight": spoof_weight,
        },
        headers=_admin_headers(),
        timeout=1800.0 if train_stage3 else 600.0,
    )
    resp.raise_for_status()
    return resp.json()
