"""OpenAI Vision helper for semantic floorplan recognition.

The OpenAI API key is read from the OPENAI_API_KEY environment variable.
Do not hard-code API keys in this file.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
from dotenv import load_dotenv
from openai import OpenAI

from image_io import read_image


SEMANTIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image_width": {"type": "integer"},
        "image_height": {"type": "integer"},
        "wall_segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x1": {"type": "integer"},
                    "y1": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                    "thickness": {"type": "integer"},
                    "confidence": {"type": "number"},
                },
                "required": ["x1", "y1", "x2", "y2", "thickness", "confidence"],
                "additionalProperties": False,
            },
        },
        "door_openings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["bbox", "confidence"],
                "additionalProperties": False,
            },
        },
        "exits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "label": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["bbox", "label", "confidence"],
                "additionalProperties": False,
            },
        },
        "stairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["bbox", "confidence"],
                "additionalProperties": False,
            },
        },
        "ignored_regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["dimension_line", "text_label", "furniture", "legend", "other"],
                    },
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["type", "bbox", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "image_width",
        "image_height",
        "wall_segments",
        "door_openings",
        "exits",
        "stairs",
        "ignored_regions",
    ],
    "additionalProperties": False,
}


def _resize_keep_aspect(image: Any, max_size: int) -> Any:
    """Resize an OpenCV image while keeping aspect ratio."""
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_size:
        return image

    scale = max_size / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _encode_image_as_data_url(image_path: Path, max_size: int) -> tuple[str, int, int]:
    """Read an image, resize it for API input, and return a base64 data URL."""
    image = read_image(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image for AI analysis: {image_path}")

    image = _resize_keep_aspect(image, max_size=max_size)
    height, width = image.shape[:2]
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Failed to encode resized image for AI analysis.")

    image_base64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{image_base64}", width, height


def analyze_floorplan_semantics(
    image_path: str | Path,
    model: str = "gpt-5.5",
    max_size: int = 1200,
) -> dict[str, Any]:
    """Ask OpenAI Vision to recognize floorplan semantics as structured JSON."""
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY가 설정되어 있지 않습니다. 환경변수나 .env 파일에 API 키를 넣어주세요."
        )

    path = Path(image_path)
    image_url, width, height = _encode_image_as_data_url(path, max_size=max_size)
    client = OpenAI()

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are a building floorplan semantic parser for an "
                            "evacuation guidance system. Analyze the image directly. "
                            "Return wall centerline segments, door opening regions, "
                            "exit regions, stair regions, and regions to ignore such as "
                            "dimension lines, text labels, furniture, or legends. "
                            "Use OpenCV coordinates: x is horizontal, y is vertical. "
                            f"The image size is width={width}, height={height}. "
                            "Do not classify dimension lines or text as walls. "
                            "If uncertain, lower confidence instead of inventing objects."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": image_url,
                        "detail": "high",
                    },
                ],
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "grida_floorplan_semantics",
                "strict": True,
                "schema": SEMANTIC_SCHEMA,
            }
        },
    )

    semantic_result = json.loads(response.output_text)
    semantic_result["image_width"] = width
    semantic_result["image_height"] = height
    semantic_result["model"] = model
    return semantic_result
