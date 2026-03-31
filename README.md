# Iris — Visual Intelligence Pipeline

A production-ready two-stage visual intelligence pipeline that combines
**Google Cloud Vision API** (perception) with **Anthropic Claude** (reasoning)
to analyze images and produce domain-specific outputs.

## Architecture

```
                         Iris Pipeline
  ┌──────────┐      ┌─────────────────┐      ┌──────────────┐
  │          │      │   Stage 1:      │      │  Stage 2:    │
  │  Image   │─────▶│   Perception    │─────▶│  Reasoning   │──────▶ Report
  │  Source   │      │  (Vision API)   │      │  (Claude)    │
  └──────────┘      └─────────────────┘      └──────────────┘
   path / URL        OCR, objects,            Typed payload    JSON, Markdown,
                     labels, colors,          only — never     Rich terminal
                     safe search,             raw image bytes
                     landmarks
```

### The Architectural Principle

- **Google Vision** does what Claude cannot: converts pixels into structured
  facts with confidence scores and spatial coordinates.
- **Claude** does what Vision cannot: understands context, infers intent,
  handles ambiguity, and produces human-quality language.
- **No raw image** ever crosses into Claude's context — only the typed
  `PerceptionPayload` JSON. This keeps prompts small, reproducible, and
  unit-testable without images.

## Operation Modes

| Mode | Vision Features Used | Claude Output |
|------|---------------------|---------------|
| `document` | OCR (full text + blocks) | Field extraction — dates, totals, line items |
| `scene` | Objects + labels + landmarks | Narrative description, activity inference |
| `accessibility` | Full payload (all features) | WCAG-compliant alt text + long description |
| `product` | Labels + colors + objects | SEO product description + attributes |
| `inspection` | Objects + labels + safe search | Risk assessment + severity + recommendations |

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Google Cloud Vision API credentials
- Anthropic API key

### Installation

```bash
git clone <repo-url> && cd iris
uv sync
```

### Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | Yes | — | Anthropic API key |
| `CLAUDE_MODEL` | No | `claude-sonnet-4-5` | Claude model to use |
| `CLAUDE_MAX_TOKENS` | No | `2048` | Max tokens for Claude response |
| `CLAUDE_TIMEOUT_SECONDS` | No | `30` | Claude request timeout |
| `GOOGLE_APPLICATION_CREDENTIALS` | No | — | Path to service account JSON (uses ADC if empty) |
| `VISION_FEATURES` | No | All 6 | Comma-separated Vision API features |
| `VISION_MAX_RESULTS` | No | `20` | Max results per Vision feature |
| `VISION_LANGUAGE_HINTS` | No | — | BCP-47 language hint for OCR |
| `MAX_CONCURRENT_IMAGES` | No | `4` | Max concurrent images in batch mode |
| `CACHE_BACKEND` | No | `disk` | Cache backend: `disk` or `none` |
| `CACHE_DIR` | No | `.iris_cache` | Directory for disk cache |
| `REPORT_OUTPUT_DIR` | No | `./reports` | Output directory for reports |

## CLI Usage

### Analyze a Single Image

```bash
# Scene analysis with terminal output
iris analyze photo.jpg --mode scene

# Document extraction with all output formats
iris analyze invoice.pdf --mode document --out all

# Product analysis from URL, skipping cache
iris analyze https://example.com/product.jpg --mode product --out json --no-cache

# Accessibility with streaming
iris analyze image.png --mode accessibility --stream
```

### Batch Processing

```bash
# Process all images in a directory
iris batch ./images/ --mode scene --out json

# With concurrency control
iris batch ./photos/ --mode document --workers 8 --out all

# Skip cache for fresh results
iris batch ./uploads/ --mode inspection --no-cache
```

### CLI Flags

**`iris analyze`**

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--mode` | `-m` | `scene` | Operation mode (required) |
| `--out` | `-o` | `terminal` | Output: `json`, `md`, `terminal`, `all` |
| `--stream/--no-stream` | | `--no-stream` | Stream Claude output to terminal |
| `--no-cache` | | `False` | Skip perception cache |

**`iris batch`**

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--mode` | `-m` | `scene` | Operation mode (required) |
| `--out` | `-o` | `json` | Output: `json`, `md`, `all` |
| `--workers` | `-w` | `4` | Max concurrent images |
| `--no-cache` | | `False` | Skip perception cache |

## Project Structure

```
iris/
├── .env.example              # Environment variable template
├── .gitignore
├── pyproject.toml             # Dependencies and project config
├── uv.lock                   # Locked dependencies
├── README.md
├── src/iris/
│   ├── __init__.py            # Package init, __version__
│   ├── py.typed               # PEP 561 type marker
│   ├── config.py              # Settings (Pydantic BaseSettings)
│   ├── models.py              # All typed models and enums
│   ├── vision.py              # VisionClient + build_perception_payload()
│   ├── prompts.py             # Prompt builders per OperationMode
│   ├── claude.py              # ClaudeClient (async, with streaming)
│   ├── pipeline.py            # run() + run_batch() orchestrator
│   ├── cache.py               # Disk-based perception cache
│   ├── cli.py                 # Typer CLI
│   └── outputs/
│       ├── json_out.py        # JSON report renderer
│       ├── markdown.py        # Markdown report renderer
│       ├── terminal.py        # Rich terminal renderer
│       └── batch_summary.py   # Batch summary table
└── tests/
    ├── conftest.py            # Shared fixtures
    ├── test_models.py         # Model validation tests
    ├── test_vision.py         # Vision client tests (mocked)
    ├── test_prompts.py        # Prompt builder tests
    ├── test_claude.py         # Claude client tests (mocked)
    ├── test_pipeline.py       # Pipeline orchestrator tests
    └── test_cache.py          # Cache read/write tests
```

## Development

```bash
# Run tests
uv run pytest

# Run tests with verbose output
uv run pytest -v

# Lint
uv run ruff check .

# Type check
uv run mypy src/

# Add a dependency
uv add <package>
uv add --dev <package>
```

## License

MIT
