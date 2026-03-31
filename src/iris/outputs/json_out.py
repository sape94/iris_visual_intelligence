"""JSON output renderer — serializes IrisReport to a .json file."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from iris.models import IrisReport


def write_json(report: IrisReport, output_dir: Path) -> Path:
    """Write *report* as a JSON file to *output_dir* and return the file path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = _extract_stem(report.image_source)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{stem}_{timestamp}.json"
    out_path = output_dir / filename

    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _extract_stem(image_source: str) -> str:
    """Extract a safe filename stem from the image source string."""
    path = Path(image_source)
    stem = path.stem if path.stem else "image"
    # Sanitize: keep only alphanumeric, hyphens, underscores
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
