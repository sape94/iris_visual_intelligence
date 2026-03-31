"""Rich terminal renderer — displays IrisReport with colored panels."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from iris.models import IrisReport


def render_terminal(report: IrisReport) -> None:
    """Render *report* to the terminal using Rich panels and tables."""
    console = Console()

    # --- Header ---
    console.print()
    console.rule(f"[bold blue]Iris Report — {report.mode.value.upper()}[/]")
    console.print(f"  Source: {report.image_source}")
    console.print(f"  Confidence: {_colored_score(report.confidence)}")
    console.print(
        f"  Latency: Vision {report.vision_latency_ms:.0f}ms "
        f"| Claude {report.claude_latency_ms:.0f}ms",
    )
    console.print()

    # --- Perception Panel ---
    perception_table = Table(show_header=True, header_style="bold cyan", expand=True)
    perception_table.add_column("Field", style="dim")
    perception_table.add_column("Value")

    perception_table.add_row("Image Hash", report.perception.image_hash[:16] + "...")
    if report.perception.width_px and report.perception.height_px:
        perception_table.add_row(
            "Dimensions",
            f"{report.perception.width_px}×{report.perception.height_px}",
        )

    if report.perception.ocr:
        text_preview = report.perception.ocr.full_text[:200]
        if len(report.perception.ocr.full_text) > 200:
            text_preview += "..."
        perception_table.add_row("OCR Text", text_preview)

    if report.perception.labels:
        label_lines: list[str] = []
        for label in report.perception.labels[:10]:
            label_lines.append(f"{label.description} ({label.score:.0%})")
        perception_table.add_row("Labels", ", ".join(label_lines))

    if report.perception.objects:
        obj_lines: list[str] = []
        for obj in report.perception.objects[:10]:
            obj_lines.append(f"{obj.name} ({obj.confidence:.0%})")
        perception_table.add_row("Objects", ", ".join(obj_lines))

    if report.perception.dominant_colors:
        color_parts: list[str] = []
        for c in report.perception.dominant_colors[:5]:
            color_parts.append(f"({c.red},{c.green},{c.blue})")
        perception_table.add_row("Colors", " ".join(color_parts))

    if report.perception.safe_search:
        ss = report.perception.safe_search
        perception_table.add_row(
            "Safe Search",
            f"Adult: {ss.adult} | Violence: {ss.violence} | Racy: {ss.racy}",
        )

    if report.perception.landmark:
        perception_table.add_row("Landmark", report.perception.landmark)

    console.print(Panel(perception_table, title="[bold cyan]Perception[/]", border_style="cyan"))

    # --- Reasoning Panel ---
    reasoning_content = report.output if report.output else "[dim]No output[/]"
    status_color = "green" if report.reasoning.status == "ok" else "red"
    title = f"[bold {status_color}]Reasoning ({report.reasoning.status})[/]"

    console.print(
        Panel(
            reasoning_content,
            title=title,
            border_style=status_color,
        ),
    )

    if report.reasoning.error:
        console.print(f"  [red]Error:[/] {report.reasoning.error}")

    console.print(f"  Tokens used: {report.reasoning.tokens_used}")
    console.print()


def _colored_score(score: float) -> Text:
    """Return a Rich Text with the score colored by severity."""
    text = f"{score:.2%}"
    if score >= 0.7:
        return Text(text, style="bold green")
    if score >= 0.4:
        return Text(text, style="bold yellow")
    return Text(text, style="bold red")
