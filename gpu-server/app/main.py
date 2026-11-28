import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers import detect, spoof, embedding, stream, faces

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the production spoof model at startup so a broken / mismatched
    # checkpoint fails the deploy (STRICT_WEIGHTS) instead of the first user.
    from app.models.swin_backbone import get_swin_model

    get_swin_model()
    yield


app = FastAPI(
    title="Liveness Verification - GPU Inference Server",
    version="1.1.0",
    lifespan=lifespan,
)

app.include_router(detect.router, prefix="/detect", tags=["detection"])
app.include_router(spoof.router, prefix="/spoof", tags=["spoof"])
app.include_router(embedding.router, prefix="/embedding", tags=["embedding"])
app.include_router(faces.router, prefix="/faces", tags=["faces"])
app.include_router(stream.router, prefix="/process-stream", tags=["stream"])


@app.get("/health")
async def health():
    from app.models import registry
    from app.models.swin_backbone import LOAD_REPORTS, candidate_path

    prod = LOAD_REPORTS.get("prod") or {}
    return {
        "status": "ok" if prod.get("ok") else "degraded",
        "gpu": True,
        "spatial_model": {
            "path": registry.PROD_PATH,
            "sha256": registry.sha256(registry.PROD_PATH),
            "load_ok": prod.get("ok"),
            "missing_uad": prod.get("missing_uad"),
        },
        "candidate_loaded": candidate_path() is not None,
    }
