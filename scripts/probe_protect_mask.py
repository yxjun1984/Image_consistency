"""Milestone 0 — protect-mask fidelity probe (docs/adr/0003).

The remote best-effort pipeline stakes product consistency entirely on
gpt-image-2 respecting the protect mask. This probe measures, per product kind,
how much the RAW model output drifts from the reference product — the go/no-go
signal for whether pure-remote is enough or whether `hard_kind_paste_fallback`
is needed for the hard kinds (text_logo / transparent / set / layered).

Usage:
    .venv/Scripts/python.exe scripts/probe_protect_mask.py \
        --images path/to/dir_or_image [more ...] \
        --prompt "on a rustic wooden table in warm light" \
        [--kind text_logo] [--scene-gate]

For each image it runs analysis + generation with remote_edit_mode="protect",
then reads the identity metrics from verification (which now reflect real drift,
since there is no paste-back), and prints a per-metric distribution plus a
recommendation.

Requires DASHSCOPE_API_KEY (analysis) and MOUXIHUB_API_KEY (generation).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import settings
from backend.services.orchestrator import JobOrchestrator

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# Identity metrics whose drift matters (higher dino/ocr = better; lower delta_e = better).
_METRICS = ("dino_similarity", "delta_e", "ssim", "ocr_preservation")


def _collect_images(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            out.extend(
                str(f) for f in sorted(path.iterdir())
                if f.suffix.lower() in _IMAGE_EXTS
            )
        elif path.suffix.lower() in _IMAGE_EXTS:
            out.append(str(path))
    return out


def _metric_value(report, name: str) -> float | None:
    if report is None:
        return None
    for m in getattr(report, "metrics", []) or []:
        if getattr(m, "name", None) == name and getattr(m, "available", True):
            return float(getattr(m, "value", 0.0))
    return None


async def _probe_one(orch: JobOrchestrator, image_path: str, prompt: str) -> dict:
    job_id = orch.create_job([image_path])
    await orch.run_analysis(job_id)
    job = orch.get_job(job_id)
    if job is None or not job.product_profile:
        return {"image": image_path, "error": "analysis_failed"}
    kinds = []
    contract = job.product_identity_contract
    if isinstance(contract, dict):
        kinds = [str(k) for k in (contract.get("product_kinds") or [])]
    await orch.run_generation(
        job_id,
        template_type="scene",
        scene_id="studio",
        platform_id="taobao_800",
        style_prompt=prompt,
        mode="composite",
    )
    job = orch.get_job(job_id)
    report = getattr(job, "verification_report", None)
    row = {
        "image": Path(image_path).name,
        "job_id": job_id,
        "status": str(getattr(job, "status", "")),
        "kinds": ",".join(kinds) or "generic",
        "low_confidence": bool(getattr(job, "low_confidence", False)),
        "confidence": getattr(report, "confidence_score", None),
    }
    for name in _METRICS:
        row[name] = _metric_value(report, name)
    return row


def _summarize(rows: list[dict]) -> None:
    ok = [r for r in rows if "error" not in r]
    print(f"\n=== Probe summary: {len(ok)}/{len(rows)} generated ===")
    for name in ("confidence", *_METRICS):
        vals = [r[name] for r in ok if isinstance(r.get(name), (int, float))]
        if not vals:
            continue
        vals.sort()
        p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
        print(
            f"{name:>18}: n={len(vals):>3} "
            f"mean={statistics.mean(vals):.3f} median={statistics.median(vals):.3f} "
            f"min={vals[0]:.3f} p95={p95:.3f}"
        )
    low = sum(1 for r in ok if r.get("low_confidence"))
    print(f"{'low_confidence':>18}: {low}/{len(ok)} flagged")

    # Rough go/no-go on the identity signal (tune thresholds to taste).
    dino = [r["dino_similarity"] for r in ok if isinstance(r.get("dino_similarity"), (int, float))]
    de = [r["delta_e"] for r in ok if isinstance(r.get("delta_e"), (int, float))]
    print("\n--- read ---")
    if dino and statistics.median(dino) < 0.85:
        print("Identity drift is HIGH (median dino < 0.85): the protect mask is not")
        print("holding this kind well — consider enabling hard_kind_paste_fallback.")
    elif de and statistics.median(de) > 8.0:
        print("Colour drift is HIGH (median ΔE > 8): consider hard_kind_paste_fallback.")
    else:
        print("Drift looks acceptable — pure-remote may be sufficient for this set.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Protect-mask fidelity probe (milestone 0)")
    ap.add_argument("--images", nargs="+", required=True, help="Image files or directories")
    ap.add_argument("--prompt", default="a clean commercial product scene with soft natural light")
    ap.add_argument("--kind", default="", help="Label for the report (informational)")
    ap.add_argument("--scene-gate", action="store_true", help="Enable the scene VLM soft gate")
    args = ap.parse_args()

    settings.remote_edit_mode = "protect"
    settings.scene_gate_enabled = bool(args.scene_gate)

    images = _collect_images(args.images)
    if not images:
        raise SystemExit("No images found under --images")
    print(f"Probing {len(images)} image(s) in protect mode"
          + (f" [{args.kind}]" if args.kind else "") + " ...")

    orch = JobOrchestrator()
    rows: list[dict] = []
    for img in images:
        try:
            row = asyncio.run(_probe_one(orch, img, args.prompt))
        except Exception as exc:  # noqa: BLE001 — probe is best-effort per image
            row = {"image": Path(img).name, "error": repr(exc)}
        rows.append(row)
        print(f"  {row.get('image')}: "
              + (row["error"] if "error" in row
                 else f"dino={row.get('dino_similarity')} de={row.get('delta_e')} "
                      f"low_conf={row.get('low_confidence')}"))

    _summarize(rows)


if __name__ == "__main__":
    main()
