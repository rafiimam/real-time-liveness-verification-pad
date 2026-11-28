"""Evaluate a GPU candidate checkpoint on the holdout and promote it if it ships.

Steps
  1. load the candidate on the GPU next to prod (shadow slot)
  2. score the person-disjoint holdout with prod AND candidate
  3. require: candidate ship=True and candidate APCER <= prod APCER
  4. ask for confirmation, then POST /spoof/promote (GPU backs up prod first)

Rollback at any time:  promote_checkpoint.py --rollback

Usage (from local-api/):
  .\\.venv\\Scripts\\python.exe ..\\scripts\\promote_checkpoint.py --list
  .\\.venv\\Scripts\\python.exe ..\\scripts\\promote_checkpoint.py --candidate swin_stage3_20261126T101500Z.pth
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import holdout_eval  # noqa: E402  (also sets up sys.path / .env)
from app.services import gpu_client  # noqa: E402

OUT_DIR = ROOT / "docs" / "eval"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()

    if args.list:
        info = await gpu_client.registry_call("GET", "candidates")
        print(json.dumps(info, indent=2))
        return
    if args.rollback:
        if not args.yes and input("Restore the previous production checkpoint? [y/N] ").strip().lower() != "y":
            print("aborted")
            return
        print(json.dumps(await gpu_client.registry_call("POST", "rollback"), indent=2))
        return
    if not args.candidate:
        ap.error("--candidate is required (see --list)")

    listing = await gpu_client.registry_call("GET", "candidates")
    match = [c for c in listing["candidates"] if c["name"] == args.candidate]
    if not match:
        sys.exit(f"candidate {args.candidate!r} not found on GPU; see --list")
    cand_sha = match[0]["sha256"]

    print(f"loading candidate {args.candidate} ({cand_sha[:12]})", flush=True)
    await gpu_client.registry_call("POST", "candidate/load", {"candidate": args.candidate})
    try:
        eval_args = holdout_eval.build_parser().parse_args(["--set", "holdout"])
        eval_args.model = "prod"
        prod_rep = await holdout_eval.run_eval(eval_args)
        eval_args.model = "candidate"
        cand_rep = await holdout_eval.run_eval(eval_args)
    finally:
        await gpu_client.registry_call("POST", "candidate/unload")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(args.candidate).stem
    for name, rep in (("prod", prod_rep), ("candidate", cand_rep)):
        (OUT_DIR / f"{stem}.{name}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")

    print("\n--- PROD ---")
    holdout_eval.print_report(prod_rep)
    print("\n--- CANDIDATE ---")
    holdout_eval.print_report(cand_rep)

    blockers = list(cand_rep["ship_blockers"])
    p_ap, c_ap = prod_rep["apcer"]["rate"], cand_rep["apcer"]["rate"]
    if p_ap is not None and c_ap is not None and c_ap > p_ap:
        blockers.append(f"candidate APCER {c_ap:.3f} worse than prod {p_ap:.3f}")
    if blockers:
        print(f"\nNOT PROMOTING: {blockers}")
        sys.exit(1)

    if not args.yes and input(f"\nPromote {args.candidate} to production? [y/N] ").strip().lower() != "y":
        print("aborted")
        return
    report = {
        "ship": True,
        "candidate_sha256": cand_sha,
        "holdout": cand_rep["holdout"],
        "apcer": cand_rep["apcer"],
        "bpcer": cand_rep["bpcer"],
        "per_source": cand_rep["per_source"],
        "n_live": cand_rep["n_live"],
        "n_attack": cand_rep["n_attack"],
    }
    entry = await gpu_client.registry_call("POST", "promote", {"candidate": args.candidate, "eval_report": report})
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
