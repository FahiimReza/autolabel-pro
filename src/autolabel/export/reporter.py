from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from autolabel.fusion.tiering import TieringSummary


def generate_run_report(
    project_name: str,
    tiering_summary: TieringSummary,
    output_dir: Path,
    eval_metrics: Optional[Dict[str, Any]] = None,
    voter_correlations: Optional[Dict[str, float]] = None,
    peak_vram_by_stage: Optional[Dict[str, float]] = None,
) -> Tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown run reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()

    exportable_images = tiering_summary.total_images - tiering_summary.export_hold_images
    exportable_pct = (
        (exportable_images / tiering_summary.total_images * 100.0)
        if tiering_summary.total_images > 0
        else 0.0
    )

    payload = {
        "project_name": project_name,
        "generated_at": timestamp,
        "exportable_images": exportable_images,
        "exportable_pct": round(exportable_pct, 2),
        "tiering": asdict(tiering_summary),
        "eval_metrics": eval_metrics or {},
        "voter_correlations": voter_correlations or {},
        "peak_vram_by_stage_gb": peak_vram_by_stage or {},
    }

    json_path = output_dir / "run_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        f"# AutoLabel-Pro Run Report: `{project_name}`",
        f"- **Generated:** {timestamp}",
        f"- **Exportable Images:** {exportable_images}/{tiering_summary.total_images} ({exportable_pct:.1f}%)",
        f"- **Held (`EXPORT_HOLD`):** {tiering_summary.export_hold_images}",
        "",
        "## Tiering Breakdown",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Total Boxes | {tiering_summary.total_boxes} |",
        f"| Auto-Accepted | {tiering_summary.accepted_boxes} |",
        f"| Selected for Review | {tiering_summary.review_boxes_selected} |",
        f"| Overflow | {tiering_summary.overflow_boxes} |",
        f"| Auto-Rejected | {tiering_summary.rejected_boxes} |",
        f"| Zero-Det Audit Images | {tiering_summary.zero_det_audit_images} |",
        f"| Auto-Accept Audit Images | {tiering_summary.accept_audit_images} |",
    ]

    if peak_vram_by_stage:
        lines.extend(["", "## Peak VRAM by Stage (GB)", "| Stage | Peak VRAM (GB) |", "| :--- | ---: |"])
        for stage, gb in peak_vram_by_stage.items():
            lines.append(f"| {stage} | {gb:.2f} |")

    if voter_correlations:
        lines.extend(["", "## Voter Error Correlation", "| Pair | Correlation |", "| :--- | ---: |"])
        for pair, corr in voter_correlations.items():
            lines.append(f"| {pair} | {corr:.4f} |")

    md_path = output_dir / "run_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
