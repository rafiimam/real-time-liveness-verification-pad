"""Unit tests for the production-hardening changes (no GPU / DB needed).

Run from local-api/:  .\\.venv\\Scripts\\python.exe -m pytest -q
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "local-api"))


@pytest.fixture
def decision(monkeypatch):
    for k in ("REQUIRE_TEMPORAL", "LIVENESS_WEIGHT_TEMPORAL", "REQUIRE_SPATIAL", "REQUIRE_SCREEN",
              "SPATIAL_LIVENESS_THRESHOLD", "COMPOSITE_LIVENESS_THRESHOLD", "STEP_UP_ENABLED"):
        monkeypatch.delenv(k, raising=False)
    import app.services.decision as d

    return importlib.reload(d)


LIVE_SPATIAL = {"is_live": True, "mean_spoof_score": 0.02, "pass_fraction": 1.0}
SPOOF_SPATIAL = {"is_live": False, "mean_spoof_score": 0.95, "pass_fraction": 0.0}
CLEAN_SCREEN = {"screen_spoof_score": 0.20, "is_screen_replay": False}
REPLAY_SCREEN = {"screen_spoof_score": 0.70, "is_screen_replay": True}


# ------------------------------------------------------------------ decision

def test_temporal_off_by_default_and_has_no_weight(decision):
    assert decision.REQUIRE_TEMPORAL is False
    assert decision.LIVENESS_WEIGHT_TEMPORAL == 0.0
    # A terrible temporal score must not block a clean live session.
    d = decision.liveness_decision(LIVE_SPATIAL, {"liveness_score": 0.0}, CLEAN_SCREEN)
    assert d["live_ok"] and d["reasons"] == []


def test_temporal_weight_env_ignored_when_not_required(monkeypatch):
    monkeypatch.setenv("REQUIRE_TEMPORAL", "false")
    monkeypatch.setenv("LIVENESS_WEIGHT_TEMPORAL", "0.35")
    import app.services.decision as d

    d = importlib.reload(d)
    assert d.LIVENESS_WEIGHT_TEMPORAL == 0.0


def test_screen_replay_rejects(decision):
    d = decision.liveness_decision(LIVE_SPATIAL, {"liveness_score": 1.0}, REPLAY_SCREEN)
    assert not d["live_ok"] and d["reasons"] == ["SCREEN_REPLAY"]


def test_spatial_spoof_rejects(decision):
    d = decision.liveness_decision(SPOOF_SPATIAL, {"liveness_score": 1.0}, CLEAN_SCREEN)
    assert not d["live_ok"] and "SPATIAL_NOT_LIVE" in d["reasons"]


def test_borderline_spatial_steps_up_not_soft_pass(decision):
    border = {"is_live": False, "mean_spoof_score": 0.55, "pass_fraction": 0.4}
    d = decision.liveness_decision(border, {"liveness_score": 1.0}, CLEAN_SCREEN)
    assert d["step_up"] and not d["live_ok"] and d["challenge"]["code"]


def test_soft_blur_never_overrides_pad_fail(decision):
    d = decision.liveness_decision(LIVE_SPATIAL, {"liveness_score": 1.0}, REPLAY_SCREEN, soft_blur=True)
    assert not d["live_ok"] and "QUALITY_BLUR_SOFT_HELD" in d["reasons"]


def test_spatial_from_scores_median_and_vote(decision):
    r = decision.spatial_from_scores([0.1, 0.2, 0.9, 0.05, 0.3, 0.95])
    assert r["median_spoof_score"] == pytest.approx(0.25)
    assert r["pass_fraction"] == pytest.approx(4 / 6)
    assert r["is_live"]
    assert decision.spatial_from_scores([])["is_live"] is False


def test_quality_gate_bands(decision):
    assert decision.quality_gate({"adequate": True})["hard_fail"] is False
    soft = decision.quality_gate({"adequate": False, "reasons": ["BLUR_TOO_LOW"], "blur_band": "soft"})
    assert soft == {"hard_fail": False, "soft_blur": True, "reason_codes": []}
    hard = decision.quality_gate({"adequate": False, "reasons": ["BLUR_TOO_LOW"], "blur_band": "fail"})
    assert hard["hard_fail"] and hard["reason_codes"] == ["CAPTURE_QUALITY", "QUALITY_BLUR_TOO_LOW"]
    # Blur + backlight is never soft, even inside the soft blur band.
    mixed = decision.quality_gate({"adequate": False, "reasons": ["BLUR_TOO_LOW", "BACKLIGHT"], "blur_band": "soft"})
    assert mixed["hard_fail"]


# ------------------------------------------------------------------- quality

def _textured(h=640, w=480, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 200, size=(h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_face_blur_drops_with_blur():
    from app.services import quality

    sharp = _textured()
    soft = cv2.GaussianBlur(sharp, (21, 21), 0)
    s = quality.face_metrics(sharp)["face_blur"]
    b = quality.face_metrics(soft)["face_blur"]
    assert s > 5 * b


def test_face_quality_soft_band_and_fail():
    from app.services import quality

    frames_sharp = [_textured(seed=i) for i in range(8)]
    assert quality.assess_face_quality(frames_sharp)["blur_band"] == "ok"
    frames_mush = [cv2.GaussianBlur(f, (41, 41), 0) for f in frames_sharp]
    q = quality.assess_face_quality(frames_mush)
    assert q["blur_band"] == "fail" and "BLUR_TOO_LOW" in q["reasons"]


def test_face_quality_dark():
    from app.services import quality

    dark = [(_textured(seed=i) * 0.15).astype(np.uint8) for i in range(6)]
    assert "TOO_DARK" in quality.assess_face_quality(dark)["reasons"]


def test_legacy_dispatch_uses_env_threshold(monkeypatch):
    monkeypatch.setenv("QUALITY_METRIC", "legacy")
    monkeypatch.setenv("QUALITY_MIN_BLUR", "100000")
    import app.services.quality as q

    q = importlib.reload(q)
    try:
        info = q.assess_capture_quality([_textured(seed=i) for i in range(6)])
        assert info["metric"] == "legacy" and "BLUR_TOO_LOW" in info["reasons"]
    finally:
        monkeypatch.setenv("QUALITY_METRIC", "face")
        importlib.reload(q)


# ------------------------------------------------------------- holdout eval

def test_wilson_interval():
    sys.path.insert(0, str(ROOT / "scripts"))
    he = importlib.import_module("holdout_eval")
    lo, hi = he.wilson(0, 15)
    assert lo == 0.0 and 0.18 < hi < 0.23  # 0/15 is NOT proof of 0% FAR
    lo, hi = he.wilson(13, 59)
    assert lo < 13 / 59 < hi


def test_ship_verdict_blocks_small_or_contaminated_sets():
    sys.path.insert(0, str(ROOT / "scripts"))
    he = importlib.import_module("holdout_eval")
    rows = [{"id": i, "label": "real", "source": "sdk_android", "account": f"p{i % 6}", "live_ok": True, "reasons": []} for i in range(30)]
    rows += [{"id": 100 + i, "label": "spoof", "source": "sdk_android", "account": "atk", "live_ok": False, "reasons": ["SCREEN_REPLAY"]} for i in range(40)]
    ok, why = he.ship_verdict(he.summarize(rows), holdout=True)
    assert ok, why
    ok, why = he.ship_verdict(he.summarize(rows), holdout=False)
    assert not ok and any("holdout" in w for w in why)
    rows[30]["live_ok"] = True  # first attack accepted -> APCER 1/40 > 1%
    ok, why = he.ship_verdict(he.summarize(rows), holdout=True)
    assert not ok and any("APCER" in w for w in why)


# --------------------------------------------------------- GPU-side helpers

def _load_gpu_module(name: str, rel: str, stub_config: dict | None = None):
    if stub_config is not None:
        cfg = types.ModuleType("app.config")
        cfg.__dict__.update(stub_config)
        sys.modules["app.config"] = cfg
    spec = importlib.util.spec_from_file_location(name, ROOT / "gpu-server" / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_temporal_chunks_never_pad_with_black():
    ch = _load_gpu_module("gpu_chunking", "app/models/chunking.py")
    one = ch.chunk_indices(24, 30)
    assert len(one) == 1 and len(one[0]) == 30 and one[0].min() == 0 and one[0].max() == 23
    many = ch.chunk_indices(70, 30)
    assert [list(c[[0, -1]]) for c in many] == [[0, 29], [30, 59], [40, 69]]
    assert ch.chunk_indices(0, 30) == []


def test_registry_promote_requires_matching_passing_report(tmp_path, monkeypatch):
    prod = tmp_path / "swin_uad_finetuned.pth"
    prod.write_bytes(b"old-prod")
    saved = sys.modules.get("app.config")
    try:
        reg = _load_gpu_module("gpu_registry", "app/models/registry.py",
                               {"SWIN_UAD_WEIGHTS": str(prod), "WEIGHTS_DIR": str(tmp_path)})
    finally:
        if saved is not None:
            sys.modules["app.config"] = saved
        else:
            sys.modules.pop("app.config", None)
    cand = Path(reg.new_candidate_path("t"))
    cand.write_bytes(b"new-model")
    name = cand.name

    sha = reg.sha256(str(cand))
    good = {"ship": True, "holdout": True, "candidate_sha256": sha,
            "apcer": {"rate": 0.0, "k": 0, "n": 300}, "bpcer": {"rate": 0.05, "k": 5, "n": 100},
            "per_source": {"sdk_android": {}}}
    with pytest.raises(PermissionError):
        reg.promote(name, {**good, "ship": False})
    with pytest.raises(PermissionError):
        reg.promote(name, {**good, "candidate_sha256": "deadbeef"})
    # The 2026-11-25 hand-built report: ship=true but not holdout, BPCER 0.28.
    forged = {"ship": True, "holdout": False, "candidate_sha256": sha, "per_source": None,
              "apcer": {"rate": 0.0, "k": 0, "n": 35}, "bpcer": {"rate": 0.28, "k": 7, "n": 25}}
    with pytest.raises(PermissionError, match="holdout"):
        reg.promote(name, forged)
    with pytest.raises(PermissionError):
        reg.promote(name, forged, break_glass_reason="too short")
    with pytest.raises(ValueError):
        reg.resolve_candidate("../swin_uad_finetuned.pth")

    entry = reg.promote(name, good)
    assert entry["check_failures"] == [] and entry["break_glass_reason"] is None
    assert prod.read_bytes() == b"new-model" and Path(entry["backup"]).read_bytes() == b"old-prod"
    reg.rollback()
    assert prod.read_bytes() == b"old-prod"
    hist = [json.loads(x) for x in (tmp_path / "promotions.jsonl").read_text().splitlines()]
    assert [h["action"] for h in hist] == ["promote", "rollback"]

    bg = reg.promote(name, forged, break_glass_reason="hotfix: prod checkpoint corrupt, restoring")
    assert bg["check_failures"] and bg["break_glass_reason"].startswith("hotfix")


def test_person_with_high_bpcer_blocks_ship():
    sys.path.insert(0, str(ROOT / "scripts"))
    he = importlib.import_module("holdout_eval")
    rows = [{"id": i, "label": "real", "source": "sdk_android", "account": f"p{i % 6}",
             "live_ok": True, "reasons": []} for i in range(60)]
    rows += [{"id": 200 + i, "label": "spoof", "source": "sdk_android", "account": "atk",
              "live_ok": False, "reasons": []} for i in range(40)]
    # One person rejected 4 of their 10 sessions: overall BPCER 6.7% passes,
    # but that person must still block the ship.
    for r in [r for r in rows if r["account"] == "p3"][:4]:
        r["live_ok"] = False
    summary = he.summarize(rows)
    assert summary["bpcer"]["rate"] < he.BPCER_MAX
    ok, why = he.ship_verdict(summary, holdout=True)
    assert not ok and any("person p3" in w for w in why)


def test_no_face_frames_are_not_scored_live(decision):
    # GPU fell back to full-frame scoring on every frame (no face in view).
    r = decision.spatial_from_scores([0.003] * 6, [False] * 6)
    assert r["face_missing"] and not r["is_live"]
    # Same keys as the normal path (orchestrator logs these).
    assert set(decision.spatial_from_scores([0.1] * 6)) <= set(r)
    assert set(decision.spatial_from_scores([])) >= {"median_spoof_score", "mean_spoof_raw"}
    d = decision.liveness_decision(r, {"liveness_score": 1.0}, CLEAN_SCREEN)
    assert not d["live_ok"] and d["reasons"] == ["FACE_NOT_DETECTED"] and not d["step_up"]
    # Faceless frames are excluded from the vote when most frames have a face.
    r = decision.spatial_from_scores([0.01, 0.02, 0.03, 0.04, 0.99], [True, True, True, True, False])
    assert r["is_live"] and r["pass_fraction"] == 1.0
