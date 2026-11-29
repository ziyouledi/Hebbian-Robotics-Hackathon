"""Fast one-shot Gemini scene localisation on the overview camera.

One call returns pixel points for ALL requested objects. The frame is optionally cropped to a workspace ROI and
downscaled before upload; returned points (Gemini [y, x] normalised 0..1000 of the *sent* image) are mapped
back to full-frame pixels. Thinking is off (budget 0). Model default is gemini-3.8-flash (live ~3-5 s, green strip 1-6 px vs HSV); gemini-4-neon ~5-8 s with
thinking off. Uses $GEMINI_LOCATE_MODEL, NOT $GEMINI_MODEL, so the planner model is unaffected.

    from hackathon.real.gemini_scene import locate_scene
    pts = locate_scene(frame_bgr, objects=["cup_opening", "pink_plate"])   # {label: (u, v, conf)}
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

# label -> description given to the model. Pass any subset (by label) or your own {label: description}.
DEFAULT_OBJECTS: dict[str, str] = {
    "black_cup": "centre of the opening of the black cup",
    "green_strip": "centre of the green strip / sticker on the black cup's handle",
    "cup_opening": "centre of the opening of the clear transparent plastic cup",
    "pink_plate": "centre of the pink plate the clear plastic cup stands on (the plate nearest the robot)",
    "coffee_bag": "centre of the coffee drip bag",
    "white_rack": "centre of the white rack",
    "macbook_box": "centre of the top face of the white MacBook box",
}

DEFAULT_MODEL = "gemini-3.8-flash"   # fastest accurate model in the 15:15 benchmark; override via $GEMINI_LOCATE_MODEL
DEFAULT_MAX_WIDTH = 640
DEFAULT_THINKING: str | int | None = 0   # thinking_budget=0 (neon/3.8-flash reject level MINIMAL)


@dataclass(frozen=True)
class Xform:
    """Maps the sent (cropped + scaled) image back to the original frame: u = u0 + x_sent / sx."""
    u0: int = 0
    v0: int = 0
    sx: float = 1.0
    sy: float = 1.0
    w: int = 0          # sent image size (px)
    h: int = 0

    def norm_to_px(self, point_yx: Sequence[float]) -> tuple[float, float]:
        """Gemini [y, x] in 0..1000 of the sent image -> (u, v) pixels in the original frame."""
        y, x = float(point_yx[0]), float(point_yx[1])
        return (self.u0 + x / 1000.0 * self.w / self.sx, self.v0 + y / 1000.0 * self.h / self.sy)


def prepare_image(frame: np.ndarray, crop: Sequence[int] | None = None, max_width: int | None = DEFAULT_MAX_WIDTH,
                  quality: int = 85) -> tuple[bytes, Xform]:
    """Crop to (u0, v0, u1, v1) (clamped), downscale to max_width, JPEG-encode. Returns (jpeg, xform)."""
    import cv2

    H, W = frame.shape[:2]
    u0, v0, u1, v1 = (0, 0, W, H) if crop is None else crop
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W, int(u1)), min(H, int(v1))
    if u1 <= u0 or v1 <= v0:
        raise ValueError(f"empty crop {crop} for frame {W}x{H}")
    im = frame[v0:v1, u0:u1]
    cw, ch = u1 - u0, v1 - v0
    s = 1.0
    if max_width and cw > max_width:
        s = max_width / cw
        im = cv2.resize(im, (max_width, max(1, round(ch * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    ok, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    return jpg.tobytes(), Xform(u0, v0, w / cw, h / ch, w, h)


def resolve_objects(objects: Sequence[str] | Mapping[str, str] | None) -> dict[str, str]:
    if objects is None:
        return dict(DEFAULT_OBJECTS)
    if isinstance(objects, Mapping):
        return dict(objects)
    return {o: DEFAULT_OBJECTS.get(o, o.replace("_", " ")) for o in objects}


def build_prompt(objects: Mapping[str, str]) -> str:
    lines = "\n".join(f'- "{k}": {v}' for k, v in objects.items())
    return ("Locate these objects in the image (top-down-ish table view with a robot arm):\n" + lines + "\n"
            'Answer ONLY with a JSON list: [{"label": "<label>", "point": [y, x], "confidence": <0..1>}], '
            "one entry per label, y and x normalised to 0-1000. Omit a label if it is not visible.")


def _point_ok(p: Any) -> bool:
    return (isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in p))


def parse_scene_json(text: str | None) -> list[dict]:
    """Tolerant parse of [{"label", "point": [y, x], "confidence"?}, ...].

    Handles ```json fences, prose around the list, a {"objects": [...]} wrapper, and a truncated list (keeps
    the complete entries). Drops entries without a valid label/point; clamps confidence to [0, 1] (default 1).
    """
    if not text:
        return []
    t = re.sub(r"```(?:json)?", "", text).strip()
    data: Any = None
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", t, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None
        if data is None:  # truncated: salvage each complete {...} object
            data = []
            for m in re.finditer(r"\{[^{}]*\}", t):
                try:
                    data.append(json.loads(m.group(0)))
                except json.JSONDecodeError:
                    pass
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    if not isinstance(data, list):
        return []
    out = []
    for d in data:
        if not isinstance(d, dict) or not _point_ok(d.get("point")) or not isinstance(d.get("label"), str):
            continue
        c = d.get("confidence", 1.0)
        try:
            c = min(1.0, max(0.0, float(c)))
        except (TypeError, ValueError):
            c = 1.0
        out.append({"label": d["label"], "point": [float(d["point"][0]), float(d["point"][1])], "confidence": c})
    return out


def to_pixels(entries: Sequence[dict], xf: Xform, labels: Sequence[str] | None = None) -> dict[str, tuple[float, float, float]]:
    """Parsed entries -> {label: (u, v, conf)} in original-frame pixels. First entry per label wins;
    points outside 0..1000 are dropped; with `labels`, unknown labels are dropped."""
    res: dict[str, tuple[float, float, float]] = {}
    for d in entries:
        lb = d["label"]
        if lb in res or (labels is not None and lb not in labels):
            continue
        if not all(0.0 <= c <= 1000.0 for c in d["point"]):
            continue
        u, v = xf.norm_to_px(d["point"])
        res[lb] = (u, v, d["confidence"])
    return res


@dataclass
class SceneResult:
    points: dict[str, tuple[float, float, float]]
    latency_s: float
    model: str
    attempts: int
    raw: str = ""
    xform: Xform = field(default_factory=Xform)
    error: str | None = None


def _thinking_config(types: Any, thinking: str | int | None) -> Any:
    if thinking is None:
        return None
    if isinstance(thinking, int):
        return types.ThinkingConfig(thinking_budget=thinking)
    return types.ThinkingConfig(thinking_level=thinking.upper())


_CLIENT: Any = None
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gemini-scene")


def _client() -> Any:
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return _CLIENT


def locate_scene_ex(frame: np.ndarray, objects: Sequence[str] | Mapping[str, str] | None = None, *,
                    model: str | None = None, max_width: int | None = DEFAULT_MAX_WIDTH,
                    crop: Sequence[int] | None = None, thinking: str | int | None = DEFAULT_THINKING,
                    json_mode: bool = True, temperature: float = 0.2, timeout_s: float = 6.0,
                    retries: int = 1, client: Any = None) -> SceneResult:
    """One Gemini call for all objects -> SceneResult (never raises on API/parse failure; check .error)."""
    from google.genai import types

    objs = resolve_objects(objects)
    model = model or os.environ.get("GEMINI_LOCATE_MODEL") or DEFAULT_MODEL
    jpg, xf = prepare_image(frame, crop, max_width)
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json" if json_mode else None,
        thinking_config=_thinking_config(types, thinking),
        # the API rejects HTTP deadlines < 10 s, so the real timeout is enforced client-side below
        http_options=types.HttpOptions(timeout=int(max(10.0, timeout_s + 5.0) * 1000)),
    )
    contents = [types.Part.from_bytes(data=jpg, mime_type="image/jpeg"), build_prompt(objs)]
    c = client or _client()
    t0 = time.time()
    err, text = None, ""
    for attempt in range(1, retries + 2):
        try:
            fut = _POOL.submit(c.models.generate_content, model=model, contents=contents, config=cfg)
            r = fut.result(timeout=timeout_s)   # on timeout the stray request finishes in the background
            text = r.text or ""
            pts = to_pixels(parse_scene_json(text), xf, list(objs))
            if pts:
                return SceneResult(pts, round(time.time() - t0, 2), model, attempt, text, xf)
            err = "no points parsed"
        except Exception as e:  # noqa: BLE001 - timeouts, HTTP errors: retry once
            err = f"{type(e).__name__}: {str(e)[:200]}"
    return SceneResult({}, round(time.time() - t0, 2), model, retries + 1, text, xf, err)


def locate_scene(frame: np.ndarray, objects: Sequence[str] | Mapping[str, str] | None = None,
                 **kw: Any) -> dict[str, tuple[float, float, float]]:
    """{label: (u, v, confidence)} in full-frame pixels; {} on failure. kw as in locate_scene_ex."""
    return locate_scene_ex(frame, objects, **kw).points
