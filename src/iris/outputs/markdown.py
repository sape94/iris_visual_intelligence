"""Markdown output renderer — renders IrisReport to a .md file."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from iris.models import IrisReport


def write_markdown(report: IrisReport, output_dir: Path) -> Path:
    """Render *report* as a Markdown file and return the file path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = _extract_stem(report.image_source)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{stem}_{timestamp}.md"
    out_path = output_dir / filename

    lines: list[str] = []
    lines.append(f"# Iris Report: {report.image_source}\n")
    lines.append(f"**Mode:** {report.mode.value}  ")
    lines.append(f"**Confidence:** {report.confidence:.2%}  ")
    lines.append(f"**Generated:** {report.generated_at.isoformat()}  \n")

    # Perception summary
    lines.append("## Perception Summary\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Image Hash | `{report.perception.image_hash[:16]}...` |")
    if report.perception.width_px and report.perception.height_px:
        lines.append(
            f"| Dimensions | {report.perception.width_px}×{report.perception.height_px} |",
        )
    lines.append(f"| Vision Latency | {report.vision_latency_ms:.0f} ms |")
    lines.append(f"| Claude Latency | {report.claude_latency_ms:.0f} ms |")
    lines.append(f"| Tokens Used | {report.reasoning.tokens_used} |")
    lines.append("")

    # OCR text
    if report.perception.ocr:
        lines.append("### OCR Text\n")
        lines.append("```")
        lines.append(report.perception.ocr.full_text)
        lines.append("```\n")

    # Labels
    if report.perception.labels:
        lines.append("### Labels\n")
        lines.append("| Label | Score |")
        lines.append("|-------|-------|")
        for label in report.perception.labels:
            lines.append(f"| {label.description} | {label.score:.2%} |")
        lines.append("")

    # Objects
    if report.perception.objects:
        lines.append("### Detected Objects\n")
        lines.append("| Object | Confidence |")
        lines.append("|--------|------------|")
        for obj in report.perception.objects:
            lines.append(f"| {obj.name} | {obj.confidence:.2%} |")
        lines.append("")

    # Dominant colors
    if report.perception.dominant_colors:
        lines.append("### Dominant Colors\n")
        lines.append("| Color (RGB) | Score | Coverage |")
        lines.append("|-------------|-------|----------|")
        for color in report.perception.dominant_colors:
            lines.append(
                f"| ({color.red}, {color.green}, {color.blue}) "
                f"| {color.score:.2%} | {color.pixel_fraction:.2%} |",
            )
        lines.append("")

    # Safe search
    if report.perception.safe_search:
        ss = report.perception.safe_search
        lines.append("### Safe Search\n")
        lines.append(f"- Adult: {ss.adult}")
        lines.append(f"- Violence: {ss.violence}")
        lines.append(f"- Racy: {ss.racy}")
        lines.append("")

    # Landmark
    if report.perception.landmark:
        lines.append(f"### Landmark: {report.perception.landmark}\n")

    # Reasoning output
    lines.append("## Reasoning Output\n")
    lines.append(report.output)
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _extract_stem(image_source: str) -> str:
    """Extract a safe filename stem from the image source string."""
    path = Path(image_source)
    stem = path.stem if path.stem else "image"
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
