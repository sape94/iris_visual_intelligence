"""Iris CLI — command-line interface for the visual intelligence pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal, cast

import typer

from iris.models import ImageSource, OperationMode, PipelineConfig

app = typer.Typer(
    name="iris",
    help="Iris — Visual Intelligence Pipeline. Two-stage image analysis "
    "using Google Cloud Vision and Anthropic Claude.",
    no_args_is_help=True,
)


def _parse_output_formats(out: str) -> list[Literal["json", "md", "terminal"]]:
    """Parse the --out flag into a list of output format strings."""
    valid: set[str] = {"json", "md", "terminal"}
    if out == "all":
        return ["json", "md", "terminal"]
    formats = [f.strip() for f in out.split(",") if f.strip() in valid]
    return cast(list[Literal["json", "md", "terminal"]], formats)


@app.command()
def analyze(
    image: Annotated[str, typer.Argument(help="Local file path or URL to an image")],
    mode: Annotated[OperationMode, typer.Option("--mode", "-m", help="Operation mode")] = OperationMode.SCENE,
    out: Annotated[str, typer.Option("--out", "-o", help="Output format: json, md, terminal, all")] = "terminal",
    stream: Annotated[bool, typer.Option("--stream/--no-stream", help="Stream Claude output to terminal")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Skip perception cache")] = False,
) -> None:
    """Analyze a single image through the Iris pipeline."""
    asyncio.run(_run_analyze(image, mode, out, stream, no_cache))


async def _run_analyze(
    image: str,
    mode: OperationMode,
    out: str,
    stream: bool,
    no_cache: bool,
) -> None:
    from iris.cache import PerceptionCache
    from iris.config import Settings
    from iris.outputs.json_out import write_json
    from iris.outputs.markdown import write_markdown
    from iris.outputs.terminal import render_terminal
    from iris.pipeline import run

    settings = Settings()  # type: ignore[call-arg]
    cache = PerceptionCache(backend=settings.cache_backend, cache_dir=settings.cache_dir)

    # Determine image source
    if image.startswith(("http://", "https://")):
        source = ImageSource(url=image)
    else:
        source = ImageSource(path=Path(image))

    output_formats = _parse_output_formats(out)
    config = PipelineConfig(
        mode=mode,
        stream=stream,
        output_formats=output_formats,
        no_cache=no_cache,
    )

    report = await run(source, config, settings, cache=cache)

    # Render outputs
    output_dir = Path(settings.report_output_dir)
    if "terminal" in output_formats:
        render_terminal(report)
    if "json" in output_formats:
        json_path = write_json(report, output_dir)
        typer.echo(f"JSON report: {json_path}")
    if "md" in output_formats:
        md_path = write_markdown(report, output_dir)
        typer.echo(f"Markdown report: {md_path}")


@app.command()
def batch(
    directory: Annotated[Path, typer.Argument(help="Directory containing images to process")],
    mode: Annotated[OperationMode, typer.Option("--mode", "-m", help="Operation mode")] = OperationMode.SCENE,
    out: Annotated[str, typer.Option("--out", "-o", help="Output format: json, md, all")] = "json",
    workers: Annotated[int, typer.Option("--workers", "-w", help="Max concurrent images")] = 0,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Skip perception cache")] = False,
) -> None:
    """Process all images in a directory through the Iris pipeline."""
    asyncio.run(_run_batch(directory, mode, out, workers, no_cache))


async def _run_batch(
    directory: Path,
    mode: OperationMode,
    out: str,
    workers: int,
    no_cache: bool,
) -> None:
    from iris.cache import PerceptionCache
    from iris.config import Settings
    from iris.outputs.batch_summary import write_batch_summary
    from iris.outputs.json_out import write_json
    from iris.outputs.markdown import write_markdown
    from iris.pipeline import run_batch

    settings = Settings()  # type: ignore[call-arg]

    if workers > 0:
        settings.max_concurrent_images = workers

    cache = PerceptionCache(backend=settings.cache_backend, cache_dir=settings.cache_dir)

    output_formats = _parse_output_formats(out)
    config = PipelineConfig(
        mode=mode,
        stream=False,
        output_formats=output_formats,
        no_cache=no_cache,
    )

    reports = await run_batch(directory, config, settings, cache=cache)

    output_dir = Path(settings.report_output_dir)
    for report in reports:
        if "json" in output_formats:
            write_json(report, output_dir)
        if "md" in output_formats:
            write_markdown(report, output_dir)

    summary_path = write_batch_summary(reports, output_dir)
    typer.echo(f"Processed {len(reports)} images")
    typer.echo(f"Batch summary: {summary_path}")


if __name__ == "__main__":
    app()
