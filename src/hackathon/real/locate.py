"""Pluggable object localisation in overview-camera pixels.

A Locator turns a few overview frames into one pixel detection. Pixel -> tool XY (with parallax) is done by
OverviewGeometry in the grasp pipeline, so locators stay purely 2-D.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from hackathon.real.overview import Blob, hsv_blob, median_blob


@dataclass
class Detection:
    uv: list[float]
    source: str
    area: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Locator(Protocol):
    def locate(self, images: Sequence[np.ndarray], near: Sequence[float] | None = None) -> Detection | None: ...


@dataclass
class HsvLocator:
    lo: Sequence[int]
    hi: Sequence[int]
    min_area: int = 150
    roi: Sequence[int] | None = None

    def locate(self, images, near=None):
        b: Blob | None = median_blob([hsv_blob(im, self.lo, self.hi, self.min_area, self.roi, near) for im in images])
        if b is None:
            return None
        return Detection(b.uv, "hsv", b.area, b.bbox)


def gemini_point_to_px(point_yx: Sequence[float], width: int, height: int) -> list[float]:
    """Gemini pointing returns [y, x] normalised to 0..1000. Convert to pixel [u, v]."""
    y, x = float(point_yx[0]), float(point_yx[1])
    return [x / 1000.0 * width, y / 1000.0 * height]


def parse_gemini_points(text: str) -> list[dict]:
    """Extract the JSON list [{"point": [y, x], "label": ...}, ...] from a model reply (tolerates ```json fences)."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        pts = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [p for p in pts if isinstance(p, dict) and isinstance(p.get("point"), list) and len(p["point"]) == 2]


@dataclass
class GeminiLocator:
    """Gemini pointing on the last frame. Needs GEMINI_API_KEY / GOOGLE_API_KEY and google-genai.

    Not on the default path; matched the HSV result within 1-2 px on the cup handle.
    """

    query: str                                  # e.g. "the green sticker on the cup handle"
    model: str = "gemini-4-neon"
    client: Any = None
    roi: Sequence[int] | None = None            # reject points outside (u0,u1,v0,v1)

    def prompt(self) -> str:
        return (f"Point to {self.query}. Answer ONLY with JSON: "
                '[{"point": [y, x], "label": "<name>"}] with y, x normalised to 0-1000.')

    def locate(self, images, near=None):
        import cv2
        from google import genai
        from google.genai import types

        im = images[-1]
        h, w = im.shape[:2]
        ok, jpg = cv2.imencode(".jpg", im)
        if not ok:
            return None
        client = self.client or genai.Client()
        r = client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg"), self.prompt()])
        pts = parse_gemini_points(r.text or "")
        cands = [gemini_point_to_px(p["point"], w, h) for p in pts]
        if self.roi is not None:
            u0, u1, v0, v1 = self.roi
            cands = [c for c in cands if u0 < c[0] < u1 and v0 < c[1] < v1]
        if not cands:
            return None
        if near is not None:
            cands.sort(key=lambda c: (c[0] - near[0]) ** 2 + (c[1] - near[1]) ** 2)
        return Detection(cands[0], "gemini", extra={"raw": pts, "model": self.model})
