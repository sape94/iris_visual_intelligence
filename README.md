# Iris — Visual Intelligence Pipeline

A production-ready two-stage visual intelligence pipeline that combines
**Google Cloud Vision API** (perception) with **Anthropic Claude** (reasoning)
to analyze images and produce domain-specific outputs.

> **Why two stages?** Large language models are powerful reasoners but mediocre
> perceivers — they hallucinate OCR text, miss bounding boxes, and can't
> return calibrated confidence scores. Computer-vision APIs are the opposite:
> they extract precise, structured facts from pixels but cannot interpret context.
> Iris fuses both stages through a **typed data boundary**, getting the best of
> each without sending raw images to the LLM.

---

## Table of Contents

- [Architecture](#architecture)
- [Core Concepts](#core-concepts)
- [Component Deep Dive](#component-deep-dive)
  - [Configuration — `config.py`](#1-configuration--configpy)
  - [Typed Models — `models.py`](#2-typed-models--modelspy)
  - [Vision Client — `vision.py`](#3-vision-client--visionpy)
  - [Prompt Engineering — `prompts.py`](#4-prompt-engineering--promptspy)
  - [Claude Client — `claude.py`](#5-claude-client--claudepy)
  - [Pipeline Orchestrator — `pipeline.py`](#6-pipeline-orchestrator--pipelinepy)
  - [Perception Cache — `cache.py`](#7-perception-cache--cachepy)
  - [Output Renderers — `outputs/`](#8-output-renderers--outputs)
  - [CLI — `cli.py`](#9-cli--clipy)
- [Operation Modes](#operation-modes)
- [Data Flow Walkthrough](#data-flow-walkthrough)
- [Setup](#setup)
- [CLI Usage](#cli-usage)
- [Environment Variables](#environment-variables)
- [Project Structure](#project-structure)
- [Design Decisions & Trade-offs](#design-decisions--trade-offs)
- [Key Patterns & Techniques](#key-patterns--techniques)
- [Testing](#testing)
- [Development](#development)

---

## Architecture

```mermaid
flowchart LR
    A["🖼️ Image Source\n(path / URL)"] -->|raw bytes| B["Stage 1: Perception\n(Google Cloud Vision API)"]
    B -->|"PerceptionPayload JSON\n(typed, no raw image)"| C["Stage 2: Reasoning\n(Anthropic Claude)"]
    C -->|IrisReport| D["📄 Report Output"]

    B -.- B1["OCR text & blocks\nObject detection\nLabel taxonomy\nDominant colors\nSafe search\nLandmarks"]
    D -.- D1["JSON file\nMarkdown file\nRich terminal"]
```

### The Architectural Principle

| Layer | Handled by | Strength |
|-------|-----------|----------|
| **Pixel → Facts** | Google Cloud Vision API | Deterministic extraction: OCR text, objects with bounding boxes, label taxonomy, dominant colors, safe-search flags, landmarks — all with calibrated confidence scores. |
| **Facts → Meaning** | Anthropic Claude | Contextual reasoning: understands intent, infers activity, handles ambiguity, and produces human-quality language from structured facts. |

The critical design rule: **no raw image bytes ever cross into Claude's context**.
Only the typed `PerceptionPayload` JSON travels between stages. This yields
three powerful benefits:

1. **Small prompts** — JSON is orders of magnitude smaller than base64 images.
2. **Reproducible** — the same payload always produces the same prompt.
3. **Testable** — unit tests run without real images by constructing payloads directly.

---

## Core Concepts

Before diving into code, here are the mental models that drive every design choice.

### Two-Stage Pipeline

```
Image → [Perception] → PerceptionPayload → [Reasoning] → IrisReport
```

The pipeline is intentionally **linear** and **stateless** — each run is
independent. There is no agent loop, no tool-calling, and no recursive
self-correction. This makes the system predictable, debuggable, and
straightforward to test.

### Typed Data Boundary

The `PerceptionPayload` Pydantic model is the **contract** between stages.
Vision's raw protobuf response is transformed into clean, validated Python
objects before anything else touches it. This means:

- Claude never sees protobuf artifacts or Vision-specific enums.
- Every field has a known type, range, and default.
- Serialization to JSON (for caching) and back is lossless.

### Mode-Driven Prompts

Rather than one generic prompt, Iris ships five **operation modes** — each
with a tailored system prompt and a subset of the perception payload. The
caller always specifies the mode; there is no auto-detection router.

---

## Component Deep Dive

Each section below explains **what** the component does, **why** it exists,
and **how** the key techniques work.

### 1. Configuration — `config.py`

**Purpose:** Load, validate, and expose all runtime settings from environment
variables and `.env` files.

**How it works:**

```python
class Settings(BaseSettings):
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-5"
    vision_features: str = "TEXT_DETECTION,OBJECT_LOCALIZATION,..."
    cache_backend: str = "disk"
    # ... more fields
```

Iris uses **Pydantic v2 `BaseSettings`**, which automatically reads
environment variables matching each field name (case-insensitive). It also
loads a `.env` file on startup via `python-dotenv`.

**Key technique — field validators:**

```python
@field_validator("anthropic_api_key")
@classmethod
def _anthropic_key_not_empty(cls, v: str) -> str:
    if not v:
        raise ValueError("ANTHROPIC_API_KEY must be set")
    return v
```

The validator fires at construction time, so a missing API key is caught
immediately rather than deep inside a pipeline run.

**Learning point:** Centralizing configuration in a validated settings object
eliminates scattered `os.getenv()` calls and type-unsafe string parsing
throughout the codebase.

---

### 2. Typed Models — `models.py`

**Purpose:** Define every data structure that flows through the pipeline as a
Pydantic `BaseModel` with built-in validation.

**Model hierarchy:**

```mermaid
classDiagram
    class OperationMode {
        <<enum>>
        DOCUMENT
        SCENE
        ACCESSIBILITY
        PRODUCT
        INSPECTION
    }

    class ImageSource {
        path: Path | None
        url: str | None
        +model_validator: exactly one set
    }

    class PerceptionPayload {
        image_hash: str
        annotated_at: datetime
        width: int | None
        height: int | None
        text: DetectedText | None
        objects: list~DetectedObject~
        labels: list~DetectedLabel~
        colors: list~ColorProperty~
        safe_search: SafeSearchResult | None
        landmark: str | None
    }

    class ReasoningResult {
        status: str
        content: str
        tokens_used: int
        latency_ms: float
        error: str | None
    }

    class IrisReport {
        image_source: str
        mode: OperationMode
        perception: PerceptionPayload
        reasoning: ReasoningResult
        confidence: float
        vision_latency_ms: float
        claude_latency_ms: float
    }

    PerceptionPayload --> DetectedText
    PerceptionPayload --> DetectedObject
    PerceptionPayload --> DetectedLabel
    PerceptionPayload --> ColorProperty
    PerceptionPayload --> SafeSearchResult
    IrisReport --> PerceptionPayload
    IrisReport --> ReasoningResult
    IrisReport --> OperationMode
```

**Key models explained:**

| Model | Role | Notable Validation |
|-------|------|--------------------|
| `ImageSource` | Accepts a local path **or** a URL (never both) | `model_validator` ensures exactly one is set |
| `DetectedObject` | Object name + confidence + bounding box | `confidence` constrained to `[0.0, 1.0]` |
| `ColorProperty` | RGB color + score + pixel fraction | R/G/B constrained to `[0, 255]` |
| `SafeSearchResult` | Adult, violence, racy likelihood levels | Values must be one of the 5 standard levels |
| `PerceptionPayload` | **The data boundary** — all perception packed into one model | All fields optional except `image_hash` and `annotated_at` |
| `ReasoningResult` | Claude's output + metadata | `status` is `"ok"` or `"failed"` |
| `IrisReport` | Final combined output | Includes latencies for both stages |

**Learning point — cross-field validation:**

```python
class ImageSource(BaseModel):
    path: Path | None = None
    url: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "ImageSource":
        if bool(self.path) == bool(self.url):
            raise ValueError("Provide exactly one of 'path' or 'url'")
        return self
```

Pydantic's `model_validator(mode="after")` runs after all field validators,
giving you access to the fully-constructed instance for cross-field checks.

---

### 3. Vision Client — `vision.py`

**Purpose:** Wrap the synchronous Google Cloud Vision client in an async
interface, handle retries, and transform raw protobuf responses into typed
`PerceptionPayload` objects.

**Two main pieces:**

#### `VisionClient` — async wrapper

```python
class VisionClient:
    async def annotate(self, source: ImageSource, features: list[str])
        -> tuple[AnnotateImageResponse, str, bytes]:
```

Since Google's `ImageAnnotatorClient` is synchronous, Iris wraps it with
`asyncio.to_thread()` so it doesn't block the event loop:

```python
response = await asyncio.to_thread(self._client.annotate_image, request)
```

**Retry with exponential backoff:**

```python
async def _annotate_with_retry(self, request) -> AnnotateImageResponse:
    delays = [1, 2, 4]  # seconds
    for attempt, delay in enumerate(delays):
        try:
            return await asyncio.to_thread(self._client.annotate_image, request)
        except ResourceExhausted:
            if attempt == len(delays) - 1:
                raise
            await asyncio.sleep(delay)
```

This protects against transient quota exhaustion from the Vision API. The
delays double each time (1 s → 2 s → 4 s), and the final attempt raises
the exception to the caller.

**Learning point:** `asyncio.to_thread()` is the simplest way to integrate
blocking I/O libraries into an async codebase. It runs the function in a
thread-pool executor while yielding the event loop.

#### `build_perception_payload()` — response transformer

This pure function maps the raw Vision API protobuf into a clean
`PerceptionPayload`:

- **OCR:** Prefers `full_text_annotation` (structured pages → blocks →
  paragraphs → words), falls back to `text_annotations[0].description`.
- **Objects:** Extracts names, confidence scores, and normalized bounding boxes.
- **Labels:** Extracts descriptions with score and topicality.
- **Colors:** Pulls RGB values from `image_properties_annotation.dominant_colors`.
- **Safe search:** Maps the numeric likelihood enum (0–5) to human-readable
  strings (`VERY_UNLIKELY` through `VERY_LIKELY`).
- **Dimensions:** Uses Pillow to extract width/height from the raw image bytes.

**Learning point:** Keeping the transformer as a standalone pure function
(separate from the client class) makes it trivial to unit test with
hand-crafted response objects — no mocking of network calls needed.

---

### 4. Prompt Engineering — `prompts.py`

**Purpose:** Build mode-specific `(system_prompt, user_message)` tuples that
instruct Claude how to reason about the perception data.

**Architecture — strategy dispatch:**

```python
def build_prompt(mode: OperationMode, payload: PerceptionPayload) -> tuple[str, str]:
    builders = {
        OperationMode.DOCUMENT:      _build_document_prompt,
        OperationMode.SCENE:         _build_scene_prompt,
        OperationMode.ACCESSIBILITY: _build_accessibility_prompt,
        OperationMode.PRODUCT:       _build_product_prompt,
        OperationMode.INSPECTION:    _build_inspection_prompt,
    }
    return builders[mode](payload)
```

Each builder selects **only the payload fields relevant to its mode** and
serializes them into the user message as JSON. This keeps prompts focused
and token-efficient.

**Mode-by-mode prompt design:**

| Mode | System Persona | Payload Fields Used | Expected Output |
|------|---------------|---------------------|-----------------|
| `document` | Document analysis expert | OCR text, text blocks, languages, objects | Structured fields: dates, totals, line items, parties |
| `scene` | Visual scene analyst | Objects, labels, landmarks, text snippet | Narrative description, activity inference |
| `accessibility` | WCAG accessibility expert | Full payload (all features) | Alt text (≤125 chars) + long description |
| `product` | E-commerce copywriter | Labels, colors, objects, text | SEO product description + attributes |
| `inspection` | Risk assessment specialist | Objects, labels, safe search, text | JSON: risk_level, severity_score, findings, recommendations |

**Learning point — prompt isolation:** By building prompts from serialized
payload data (not raw API responses), every prompt is reproducible. You can
save a `PerceptionPayload` JSON, feed it into `build_prompt()`, and get
the exact same prompt every time — invaluable for debugging and regression
testing.

---

### 5. Claude Client — `claude.py`

**Purpose:** Communicate with Anthropic's Claude API, supporting both standard
request/response and streaming modes.

**Two calling modes:**

#### `reason()` — standard (non-streaming)

```python
async def reason(self, system: str, user: str, ...) -> ReasoningResult:
    response = await self._client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    # Extract text, count tokens, measure latency
    return ReasoningResult(status="ok", content=text, ...)
```

Returns a complete `ReasoningResult` with token counts and latency.

#### `reason_stream()` — streaming

```python
async def reason_stream(self, system: str, user: str, ...) -> AsyncGenerator[str, None]:
    async with self._client.messages.stream(...) as stream:
        async for text in stream.text_stream:
            yield text
    # Store final result in self.last_result
```

Yields text chunks as they arrive from Claude's API. This is used for
interactive terminal output where users want to see results appear in
real time. The final assembled result is stored in `self.last_result`
for the pipeline to pick up.

**Error handling:**

```python
except anthropic.APIError as exc:
    return ReasoningResult(status="failed", content="", error=str(exc), ...)
```

API errors are caught and wrapped in a `ReasoningResult` with `status="failed"`
rather than crashing the pipeline. This enables graceful degradation — the
pipeline can still return a partial report.

**Learning point — streaming generators:** Python's `async for ... yield`
pattern lets consumers process data incrementally. The caller decides whether
to print chunks live (terminal) or accumulate them (batch/file output).

---

### 6. Pipeline Orchestrator — `pipeline.py`

**Purpose:** Wire all components together in the correct order, handle errors
at each stage, and assemble the final `IrisReport`.

#### `run()` — single image

```mermaid
flowchart TD
    A[Load image bytes + SHA-256 hash] --> B{Cache enabled?}
    B -->|Yes| C{Cache hit?}
    B -->|No| D[Call Vision API]
    C -->|Hit| E[Use cached PerceptionPayload]
    C -->|Miss| D
    D --> F[build_perception_payload]
    F --> G[Store in cache]
    G --> H[build_prompt for mode]
    E --> H
    H --> I[ClaudeClient.reason]
    I --> J[Compute confidence score]
    J --> K[Assemble IrisReport]

    D -.->|failure| L[Return partial report]
    I -.->|failure| K
```

The orchestrator follows a strict sequence:

1. **Load bytes** from file or URL, compute SHA-256 hash.
2. **Cache check** — if the hash matches a cached payload, skip Vision entirely.
3. **Perception** — call Vision API, transform response, store in cache.
4. **Prompt building** — dispatch to the mode-specific builder.
5. **Reasoning** — send prompts to Claude, get `ReasoningResult`.
6. **Confidence** — average all label scores and object confidences.
7. **Assembly** — combine everything into an `IrisReport`.

If Vision fails, the pipeline returns immediately with a failed report.
If Claude fails, the report still contains the perception data with a
zero-confidence reasoning result.

#### `run_batch()` — directory of images

```python
async def run_batch(directory, config, settings, cache=None) -> list[IrisReport]:
    semaphore = asyncio.Semaphore(settings.max_concurrent_images)
    async def _process(path):
        async with semaphore:
            return await run(ImageSource(path=path), config, settings, cache)
    tasks = [_process(p) for p in image_paths]
    return await asyncio.gather(*tasks)
```

Discovers images by file extension (`.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`,
`.bmp`, `.tiff`), then processes them concurrently with an `asyncio.Semaphore`
limiting parallelism to `max_concurrent_images` (default: 4).

**Learning point — semaphore-based concurrency:** Unlike a thread pool, an
asyncio Semaphore doesn't create threads. It simply gates how many coroutines
can enter a critical section at once — perfect for rate-limiting API calls
without the overhead of thread management.

---

### 7. Perception Cache — `cache.py`

**Purpose:** Avoid re-calling the expensive Vision API for images already
processed.

**Strategy:**

```
SHA-256(image_bytes)  →  .iris_cache/<hash>.json
```

Each image's perception payload is stored as a JSON file keyed by its content
hash. This means:

- **Same image = same hash**, regardless of filename or path.
- **Modified image = different hash**, so stale results are never served.
- **No TTL needed** — Vision API results don't change for the same pixels.

**Backend pattern:**

```python
class PerceptionCache:
    def __init__(self, backend: str = "disk", cache_dir: str = ".iris_cache"):
        ...

    def get(self, key: str) -> PerceptionPayload | None:
        if self._backend == "none":
            return None
        # Read and deserialize JSON file

    def set(self, key: str, payload: PerceptionPayload) -> None:
        if self._backend == "none":
            return
        # Serialize and write JSON file
```

The `"none"` backend is a no-op, useful when `--no-cache` is passed or
during testing.

**Graceful degradation:** If a cache file contains corrupt JSON, `get()`
logs a warning and returns `None` (treating it as a cache miss) instead of
crashing.

**Learning point — content-addressable storage:** Using a hash of the content
(not the filename) as the cache key is the same principle behind Git's object
storage and Docker layer caching. It gives you automatic deduplication and
integrity checking for free.

---

### 8. Output Renderers — `outputs/`

**Purpose:** Present `IrisReport` data in multiple formats for different
consumers.

#### `json_out.py` — Machine-readable output

Serializes the full report to a timestamped JSON file:

```
reports/photo_20260331_143022.json
```

Uses Pydantic's `model_dump(mode="json")` for lossless serialization including
datetimes, enums, and nested models.

#### `markdown.py` — Human-readable document

Renders a structured Markdown report with sections for:

- **Perception summary** — table with hash, dimensions, counts.
- **OCR text** — extracted text content.
- **Labels** — description and score in a table.
- **Objects** — name, confidence, bounding box coordinates.
- **Colors** — RGB values, score, pixel fraction.
- **Safe search** — adult, violence, racy levels.
- **Reasoning output** — Claude's full analysis.

#### `terminal.py` — Interactive Rich output

Uses the [Rich](https://github.com/Textualize/rich) library to render
color-coded panels in the terminal:

- **Perception panel** — table of detected features.
- **Reasoning panel** — green border for success, red for failure.
- **Confidence scores** — color-coded severity:
  - 🟢 Green: ≥ 70% confidence
  - 🟡 Yellow: 40–70% confidence
  - 🔴 Red: < 40% confidence

#### `batch_summary.py` — Aggregate batch results

Produces a Markdown table summarizing all images in a batch run:

| Column | Content |
|--------|---------|
| Image | Source filename |
| Mode | Operation mode used |
| Status | `ok` or `failed` |
| Confidence | Rounded score |
| Vision (ms) | Perception latency |
| Claude (ms) | Reasoning latency |
| Key Finding | First 80 characters of Claude's output |

Plus a header with total / successful / failed counts.

---

### 9. CLI — `cli.py`

**Purpose:** Expose the pipeline as a command-line tool using
[Typer](https://typer.tiangolo.com/).

**Commands:**

```
iris analyze IMAGE [OPTIONS]   # Process a single image
iris batch   DIRECTORY [OPTIONS]  # Process all images in a directory
```

The CLI is a thin layer that:

1. **Parses arguments** into typed models (`ImageSource`, `PipelineConfig`).
2. **Loads settings** from environment / `.env`.
3. **Initializes the cache** (disk or none).
4. **Calls the async pipeline** via `asyncio.run()`.
5. **Dispatches to output renderers** based on `--out` flag.

**Learning point — thin CLI principle:** The CLI contains no business logic.
It translates user inputs into domain objects and delegates everything to the
pipeline. This means the entire system can be used programmatically by
importing `pipeline.run()` directly — the CLI is just one frontend.

---

## Operation Modes

Iris ships with five operation modes, each tailored for a specific analytical
domain. The caller always specifies the mode — there is no auto-detection.

### `document` — Document Extraction

**Use case:** Invoices, receipts, forms, contracts, medical records.

**How it works:** Sends the full OCR text, text blocks, and detected languages
to Claude with a system prompt instructing it to act as a document analysis
expert. Claude extracts structured fields like dates, monetary totals, line
items, and party names.

**Vision features emphasized:** `TEXT_DETECTION` (full text + block structure).

### `scene` — Scene Understanding

**Use case:** Photographs, surveillance frames, social media images.

**How it works:** Sends detected objects (with bounding boxes), labels, and
landmarks to Claude. The system prompt instructs it to write a narrative
description, infer activities, and identify the setting or context.

**Vision features emphasized:** `OBJECT_LOCALIZATION`, `LABEL_DETECTION`,
`LANDMARK_DETECTION`.

### `accessibility` — WCAG Alt Text

**Use case:** Web images requiring accessible descriptions.

**How it works:** Sends the **full perception payload** (every feature) to
Claude. The system prompt follows WCAG 2.1 guidelines, requesting:
- A concise alt text (≤125 characters).
- A detailed long description for complex images.

**Vision features emphasized:** All six features — text, objects, labels,
colors, safe search, and landmarks.

### `product` — E-Commerce Product Description

**Use case:** Product photos for online stores.

**How it works:** Sends labels, dominant colors, objects, and any visible text
to Claude. The system prompt instructs it to write an SEO-optimized product
description with structured attributes (material, size, color, category).

**Vision features emphasized:** `LABEL_DETECTION`, `IMAGE_PROPERTIES`
(colors), `OBJECT_LOCALIZATION`.

### `inspection` — Risk & Safety Assessment

**Use case:** Infrastructure inspection photos, safety compliance images.

**How it works:** Sends objects, labels, safe-search results, and text to
Claude. The system prompt asks for a structured JSON response containing:
`risk_level`, `severity_score`, `findings[]`, and `recommendations[]`.

**Vision features emphasized:** `OBJECT_LOCALIZATION`, `LABEL_DETECTION`,
`SAFE_SEARCH_DETECTION`.

---

## Data Flow Walkthrough

Here's exactly what happens when you run `iris analyze photo.jpg --mode scene`:

```mermaid
sequenceDiagram
    participant CLI as CLI (cli.py)
    participant Pipeline as Pipeline (pipeline.py)
    participant Cache as Cache (cache.py)
    participant Vision as VisionClient (vision.py)
    participant GCP as Google Cloud Vision API
    participant Prompts as Prompt Builder (prompts.py)
    participant Claude as ClaudeClient (claude.py)
    participant Anthropic as Anthropic API
    participant Output as Output Renderers

    CLI->>Pipeline: run(ImageSource, PipelineConfig, Settings)
    Pipeline->>Pipeline: Read file bytes, compute SHA-256
    Pipeline->>Cache: get(hash)
    Cache-->>Pipeline: None (cache miss)
    Pipeline->>Vision: annotate(source, features)
    Vision->>Vision: asyncio.to_thread(sync_client)
    Vision->>GCP: AnnotateImage RPC
    GCP-->>Vision: AnnotateImageResponse (protobuf)
    Vision-->>Pipeline: (response, hash, bytes)
    Pipeline->>Pipeline: build_perception_payload(response)
    Pipeline->>Cache: set(hash, payload)
    Pipeline->>Prompts: build_prompt(SCENE, payload)
    Prompts-->>Pipeline: (system_prompt, user_message)
    Pipeline->>Claude: reason(system, user)
    Claude->>Anthropic: messages.create()
    Anthropic-->>Claude: Message (text + token counts)
    Claude-->>Pipeline: ReasoningResult
    Pipeline->>Pipeline: compute_confidence()
    Pipeline-->>CLI: IrisReport
    CLI->>Output: render_terminal(report)
```

**Step-by-step:**

1. **CLI** parses `photo.jpg` into `ImageSource(path="photo.jpg")` and mode
   into `PipelineConfig(mode=SCENE)`.
2. **Pipeline** reads the file bytes and computes `SHA-256("photo.jpg bytes")
   → "a1b2c3..."`.
3. **Cache** looks up `.iris_cache/a1b2c3....json` — file doesn't exist, returns `None`.
4. **VisionClient** sends the image to Google Cloud Vision's `annotate_image`
   RPC, requesting all configured features.
5. **`build_perception_payload()`** transforms the protobuf response into a
   typed `PerceptionPayload` with objects, labels, landmarks, etc.
6. **Cache** writes the payload to `.iris_cache/a1b2c3....json`.
7. **`build_prompt(SCENE, payload)`** constructs a scene-specific system prompt
   and serializes relevant payload fields into the user message.
8. **ClaudeClient** sends the prompts to Claude, receives a text response with
   token counts.
9. **Pipeline** averages label scores and object confidences into a single
   confidence score.
10. **Pipeline** assembles the `IrisReport` with perception + reasoning +
    metadata.
11. **CLI** dispatches to `render_terminal()`, which prints Rich-formatted
    panels.

On the **second run** with the same image, step 3 returns a cache hit and
steps 4–6 are skipped entirely — saving both time and Vision API cost.

---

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

---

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
| `--mode` | `-m` | `scene` | Operation mode |
| `--out` | `-o` | `terminal` | Output: `json`, `md`, `terminal`, `all` |
| `--stream/--no-stream` | | `--no-stream` | Stream Claude output to terminal |
| `--no-cache` | | `False` | Skip perception cache |

**`iris batch`**

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--mode` | `-m` | `scene` | Operation mode |
| `--out` | `-o` | `json` | Output: `json`, `md`, `all` |
| `--workers` | `-w` | `4` | Max concurrent images |
| `--no-cache` | | `False` | Skip perception cache |

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | Yes | — | Anthropic API key |
| `CLAUDE_MODEL` | No | `claude-sonnet-4-5` | Claude model to use |
| `CLAUDE_MAX_TOKENS` | No | `2048` | Max tokens for Claude response |
| `CLAUDE_TIMEOUT_SECONDS` | No | `30` | Claude request timeout |
| `GOOGLE_APPLICATION_CREDENTIALS` | No | — | Path to GCP service account JSON (uses ADC if empty) |
| `VISION_FEATURES` | No | All 6 | Comma-separated list of Vision API feature names |
| `VISION_MAX_RESULTS` | No | `20` | Max results per Vision feature |
| `VISION_LANGUAGE_HINTS` | No | — | BCP-47 language hint for OCR (e.g. `en`, `es`) |
| `MAX_CONCURRENT_IMAGES` | No | `4` | Max concurrent images in batch mode |
| `CACHE_BACKEND` | No | `disk` | Cache backend: `disk` or `none` |
| `CACHE_DIR` | No | `.iris_cache` | Directory for disk cache |
| `REPORT_OUTPUT_DIR` | No | `./reports` | Output directory for reports |

---

## Project Structure

```
iris/
├── .env.example                # Environment variable template
├── .gitignore
├── pyproject.toml               # Dependencies, build system, scripts
├── uv.lock                     # Locked dependencies
├── README.md
├── src/iris/
│   ├── __init__.py              # Package version (__version__)
│   ├── py.typed                 # PEP 561 marker for type checkers
│   ├── config.py                # Settings via Pydantic BaseSettings
│   ├── models.py                # All typed models with validation
│   ├── vision.py                # VisionClient + build_perception_payload()
│   ├── prompts.py               # Mode-specific prompt builders
│   ├── claude.py                # ClaudeClient (async + streaming)
│   ├── pipeline.py              # run() + run_batch() orchestrator
│   ├── cache.py                 # Disk-based perception cache
│   ├── cli.py                   # Typer CLI entry point
│   └── outputs/
│       ├── json_out.py          # JSON report renderer
│       ├── markdown.py          # Markdown report renderer
│       ├── terminal.py          # Rich terminal renderer
│       └── batch_summary.py     # Batch summary table
└── tests/
    ├── conftest.py              # Shared fixtures
    ├── test_models.py           # 32 model validation tests
    ├── test_vision.py           # 13 Vision client tests (mocked)
    ├── test_prompts.py          # 26 prompt builder tests
    ├── test_claude.py           # 5 Claude client tests (mocked)
    ├── test_pipeline.py         # 8 pipeline orchestrator tests
    └── test_cache.py            # 6 cache read/write tests
```

---

## Design Decisions & Trade-offs

| Decision | Rationale | Alternative Considered |
|----------|-----------|----------------------|
| **No auto-detect router** | Callers know their intent; auto-detection would add a fragile classification layer and unpredictable mode switches. | LLM-based mode selector |
| **Caller specifies mode** | Explicit is better than implicit; makes results reproducible. | Confidence-based mode suggestion |
| **Disk-only cache** | Simple, zero-dependency, works offline. SHA-256 keys give content-addressable deduplication. | Redis (adds infra), SQLite (adds complexity) |
| **No raw images to Claude** | Keeps prompts small, reproducible, and testable. Vision API extracts data more reliably than LLM vision. | Multimodal image + text prompt |
| **Streaming for terminal only** | Interactive users benefit from streaming; batch/file outputs need complete text for formatting. | Stream everything, buffer at renderer |
| **`asyncio.to_thread` for Vision** | Google's client is synchronous; wrapping it is simpler than finding/maintaining an async gRPC client. | Async gRPC stub generation |
| **Pydantic v2 everywhere** | Single validation and serialization framework. Models serve as API contracts, cache format, and test fixtures. | dataclasses + manual validation |
| **No agent loop / tool-calling** | Linear pipeline is predictable and debuggable. Two stages are sufficient for the use cases. | ReAct agent with Vision as a tool |
| **Semaphore-based batch concurrency** | Lighter than thread pools; directly controls API call rate. | ThreadPoolExecutor, process pool |

---

## Key Patterns & Techniques

### Async/Await with Synchronous Libraries

When a library doesn't support `async`, wrap it with `asyncio.to_thread()`:

```python
# Instead of blocking the event loop:
response = sync_client.call(request)  # BAD in async code

# Offload to a thread:
response = await asyncio.to_thread(sync_client.call, request)  # GOOD
```

This runs the blocking call in a thread-pool executor while the event loop
continues servicing other coroutines.

### Exponential Backoff

For transient failures (rate limits, temporary outages), retry with increasing
delays:

```python
delays = [1, 2, 4]  # seconds — doubles each time
for attempt, delay in enumerate(delays):
    try:
        return await make_request()
    except RateLimitError:
        if attempt == len(delays) - 1:
            raise  # Final attempt — propagate
        await asyncio.sleep(delay)
```

### Content-Addressable Caching

Hash the content, not the filename:

```python
image_hash = hashlib.sha256(image_bytes).hexdigest()
cache_path = cache_dir / f"{image_hash}.json"
```

Benefits: automatic deduplication (same image with different names hits the
same cache entry) and built-in integrity (corrupted images produce different
hashes).

### Strategy Pattern for Extensibility

Both prompts and cache backends use a strategy dispatch:

```python
# Adding a new mode only requires a new builder function
builders = {
    OperationMode.DOCUMENT: _build_document_prompt,
    OperationMode.SCENE:    _build_scene_prompt,
    # Add new modes here
}
```

No `if/elif` chains, no subclass hierarchies — just a dictionary mapping
enum values to functions.

### Graceful Degradation

Every stage is wrapped so failures don't crash the pipeline:

- **Vision failure →** return partial report with `status="failed"`.
- **Claude failure →** return report with perception data and zero confidence.
- **Cache corruption →** treat as miss, re-fetch from Vision.

This ensures the user always gets *something* back, even when individual
services are down.

---

## Testing

The test suite (90 tests) runs entirely offline — no API keys or network
access required. Every external service is mocked.

### Test Categories

| File | Count | What It Validates |
|------|-------|-------------------|
| `test_models.py` | 32 | Pydantic field validators, cross-field validators, enum values, JSON round-trips |
| `test_vision.py` | 13 | Response transformation, retry logic, URL loading, missing features |
| `test_prompts.py` | 26 | All modes produce valid prompts, no image data leakage, minimal payload handling |
| `test_claude.py` | 5 | Token counting, error handling, no image data in messages, streaming metadata |
| `test_pipeline.py` | 8 | End-to-end flow, cache interaction, Vision/Claude failures, batch processing |
| `test_cache.py` | 6 | Round-trip serialization, cache miss, corrupt JSON recovery, backend switching |

### Running Tests

```bash
# Full suite
uv run pytest

# Verbose with test names
uv run pytest -v

# Single file
uv run pytest tests/test_models.py

# Single test
uv run pytest tests/test_pipeline.py::test_run_happy_path -v

# With coverage (if pytest-cov is installed)
uv run pytest --cov=iris
```

### Key Testing Technique — No Real APIs

All tests use `pytest-mock` to patch external clients:

```python
async def test_run_happy_path(mocker):
    mocker.patch("iris.pipeline.VisionClient")  # Fake Vision
    mocker.patch("iris.pipeline.ClaudeClient")   # Fake Claude
    report = await run(source, config, settings)
    assert report.reasoning.status == "ok"
```

The `conftest.py` provides shared fixtures (`sample_perception_payload`,
`sample_reasoning_result`, `sample_iris_report`) that all test files reuse,
ensuring consistent test data.

---

## Development

```bash
# Install all dependencies (including dev)
uv sync

# Run tests
uv run pytest

# Run tests with verbose output
uv run pytest -v

# Lint
uv run ruff check .

# Auto-fix lint issues
uv run ruff check . --fix

# Type check
uv run mypy src/

# Add a runtime dependency
uv add <package>

# Add a dev dependency
uv add --dev <package>
```

---

## License

MIT
