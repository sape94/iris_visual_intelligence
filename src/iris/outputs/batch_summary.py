"""Batch summary renderer — Markdown table across all reports in a batch run."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from iris.models import IrisReport


def write_batch_summary(reports: list[IrisReport], output_dir: Path) -> Path:
    """Render a summary Markdown table for all *reports* and return the file path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"batch_summary_{timestamp}.md"
    out_path = output_dir / filename

    lines: list[str] = []
    lines.append("# Iris Batch Summary\n")
    lines.append(f"**Total images:** {len(reports)}  ")

    ok_count = sum(1 for r in reports if r.reasoning.status == "ok")
    failed_count = len(reports) - ok_count
    lines.append(f"**Successful:** {ok_count}  ")
    lines.append(f"**Failed:** {failed_count}  ")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).isoformat()}  \n")

    lines.append("## Results\n")
    lines.append("| Image | Mode | Status | Confidence | Vision (ms) | Claude (ms) | Key Finding |")
    lines.append("|-------|------|--------|------------|-------------|-------------|-------------|")

    for report in reports:
        source_name = Path(report.image_source).name
        status_icon = "ok" if report.reasoning.status == "ok" else "FAILED"
        key_finding = report.output[:80].replace("\n", " ") if report.output else "—"
        if len(report.output) > 80:
            key_finding += "..."

        lines.append(
            f"| {source_name} "
            f"| {report.mode.value} "
            f"| {status_icon} "
            f"| {report.confidence:.0%} "
            f"| {report.vision_latency_ms:.0f} "
            f"| {report.claude_latency_ms:.0f} "
            f"| {key_finding} |",
        )

    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
