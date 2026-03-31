"""Prompt builders for each OperationMode.

Each builder receives a PerceptionPayload and returns a (system, user) tuple.
No raw image data ever appears in any prompt — only typed payload fields.
"""

from __future__ import annotations

import json

from iris.models import OperationMode, PerceptionPayload


def build_prompt(mode: OperationMode, payload: PerceptionPayload) -> tuple[str, str]:
    """Dispatch to the correct prompt builder for *mode*."""
    builders = {
        OperationMode.DOCUMENT: _build_document_prompt,
        OperationMode.SCENE: _build_scene_prompt,
        OperationMode.ACCESSIBILITY: _build_accessibility_prompt,
        OperationMode.PRODUCT: _build_product_prompt,
        OperationMode.INSPECTION: _build_inspection_prompt,
    }
    return builders[mode](payload)


# ---------------------------------------------------------------------------
# Per-mode builders
# ---------------------------------------------------------------------------


def _build_document_prompt(payload: PerceptionPayload) -> tuple[str, str]:
    system = (
        "You are a document analysis expert. Extract structured fields from "
        "the OCR text provided. Return a JSON object with keys: dates, totals, "
        "line_items, parties, and any other relevant fields. Be precise and "
        "include confidence notes where the text is ambiguous."
    )

    user_data: dict[str, object] = {}
    if payload.ocr:
        user_data["full_text"] = payload.ocr.full_text
        user_data["text_blocks"] = payload.ocr.blocks
        user_data["languages"] = payload.ocr.language_hints
    if payload.objects:
        user_data["detected_objects"] = [
            {"name": o.name, "confidence": o.confidence} for o in payload.objects
        ]
    user_data["image_hash"] = payload.image_hash

    user = (
        "Analyze the following OCR output from a document image and extract "
        "all structured fields.\n\n"
        f"```json\n{json.dumps(user_data, indent=2)}\n```"
    )
    return system, user


def _build_scene_prompt(payload: PerceptionPayload) -> tuple[str, str]:
    system = (
        "You are a visual scene analyst. Describe the scene captured in this "
        "image based on the structured perception data. Provide a narrative "
        "description, infer activities, and note any landmark or notable elements."
    )

    user_data: dict[str, object] = {}
    if payload.objects:
        user_data["objects"] = [
            {
                "name": o.name,
                "confidence": o.confidence,
                "bbox": {
                    "x_min": o.bounding_box.x_min,
                    "y_min": o.bounding_box.y_min,
                    "x_max": o.bounding_box.x_max,
                    "y_max": o.bounding_box.y_max,
                },
            }
            for o in payload.objects
        ]
    if payload.labels:
        user_data["labels"] = [
            {"description": lbl.description, "score": lbl.score}
            for lbl in payload.labels
        ]
    if payload.landmark:
        user_data["landmark"] = payload.landmark
    if payload.ocr:
        user_data["text_detected"] = payload.ocr.full_text[:500]

    user = (
        "Describe the scene based on the following perception data.\n\n"
        f"```json\n{json.dumps(user_data, indent=2)}\n```"
    )
    return system, user


def _build_accessibility_prompt(payload: PerceptionPayload) -> tuple[str, str]:
    system = (
        "You are an accessibility specialist. Generate WCAG-compliant alt text "
        "and a long description for this image. The alt text should be concise "
        "(under 125 characters). The long description should provide full detail "
        "for screen reader users."
    )

    user_data: dict[str, object] = {
        "image_hash": payload.image_hash,
    }
    if payload.width_px and payload.height_px:
        user_data["dimensions"] = f"{payload.width_px}x{payload.height_px}"
    if payload.ocr:
        user_data["text"] = payload.ocr.full_text
    if payload.objects:
        user_data["objects"] = [
            {"name": o.name, "confidence": o.confidence} for o in payload.objects
        ]
    if payload.labels:
        user_data["labels"] = [
            {"description": lbl.description, "score": lbl.score}
            for lbl in payload.labels
        ]
    if payload.dominant_colors:
        user_data["dominant_colors"] = [
            {"r": c.red, "g": c.green, "b": c.blue, "fraction": c.pixel_fraction}
            for c in payload.dominant_colors[:5]
        ]
    if payload.landmark:
        user_data["landmark"] = payload.landmark
    if payload.safe_search:
        user_data["safe_search"] = {
            "adult": payload.safe_search.adult,
            "violence": payload.safe_search.violence,
            "racy": payload.safe_search.racy,
        }

    user = (
        "Generate WCAG-compliant alt text and a long description for the image "
        "described by this perception data.\n\n"
        f"```json\n{json.dumps(user_data, indent=2)}\n```\n\n"
        "Return a JSON object with keys: alt_text, long_description."
    )
    return system, user


def _build_product_prompt(payload: PerceptionPayload) -> tuple[str, str]:
    system = (
        "You are an e-commerce copywriter. Write an SEO-optimized product "
        "description and extract product attributes from the perception data. "
        "Return a JSON object with keys: title, description, attributes (list), "
        "and suggested_tags."
    )

    user_data: dict[str, object] = {}
    if payload.labels:
        user_data["labels"] = [
            {"description": lbl.description, "score": lbl.score}
            for lbl in payload.labels
        ]
    if payload.dominant_colors:
        user_data["colors"] = [
            {"r": c.red, "g": c.green, "b": c.blue, "fraction": c.pixel_fraction}
            for c in payload.dominant_colors[:5]
        ]
    if payload.objects:
        user_data["objects"] = [
            {"name": o.name, "confidence": o.confidence} for o in payload.objects
        ]
    if payload.ocr:
        user_data["text_on_product"] = payload.ocr.full_text[:300]

    user = (
        "Write an SEO product description and extract attributes from this "
        "perception data.\n\n"
        f"```json\n{json.dumps(user_data, indent=2)}\n```"
    )
    return system, user


def _build_inspection_prompt(payload: PerceptionPayload) -> tuple[str, str]:
    system = (
        "You are a visual inspection and risk assessment specialist. Analyze "
        "the perception data and provide: a risk assessment, severity score "
        "(1–10), and action recommendations. Return a JSON object with keys: "
        "risk_level (low/medium/high/critical), severity_score, findings (list), "
        "and recommendations (list)."
    )

    user_data: dict[str, object] = {}
    if payload.objects:
        user_data["objects"] = [
            {"name": o.name, "confidence": o.confidence} for o in payload.objects
        ]
    if payload.labels:
        user_data["labels"] = [
            {"description": lbl.description, "score": lbl.score}
            for lbl in payload.labels
        ]
    if payload.safe_search:
        user_data["safe_search"] = {
            "adult": payload.safe_search.adult,
            "violence": payload.safe_search.violence,
            "racy": payload.safe_search.racy,
        }
    if payload.ocr:
        user_data["text_detected"] = payload.ocr.full_text[:300]

    user = (
        "Assess the risk and provide inspection findings for the image "
        "described by this perception data.\n\n"
        f"```json\n{json.dumps(user_data, indent=2)}\n```"
    )
    return system, user
