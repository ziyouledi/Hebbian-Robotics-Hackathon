"""Side-view liquid meniscus tracker + HSV sticker visual servoing & optional ONNX liquid segmentation.

Design principles:
- Reads local camera (`cv2.VideoCapture`) directly at ~30 FPS in a daemon thread;
  never routes through RUA HTTP camera snapshots and never blocks the asyncio loop.
- Supports:
  1) Reference-frame row comparison (`mode="reference"`)
  2) Royal-blue backdrop disappearance (`mode="blue_bg"`)
  3) LabPics-trained ONNX liquid mask (`mode="onnx_seg"`, or hybrid HUD overlay when `liquid_seg.onnx` is present)
  4) `mode="auto"`: selects `blue_bg` when blue backdrop is present, `onnx_seg` when ONNX model is loaded
     and no blue card is present, otherwise `reference`.
- Auto-tracks a neon-green base sticker on the disposable cup (`auto_track_cup_sticker=True`) so if a judge
  nudges the cup or tray horizontally, `CupROI` smoothly recenters without losing the meniscus!
- Provides sub-millisecond `detect_color_sticker()` for wrist-camera Eye-in-Hand centering on neon-green
  (scoop handle & coffee box) and neon-magenta (tea box) matte stickers.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from typing import Literal

import cv2
import numpy as np

DetectionMode = Literal["auto", "reference", "blue_bg", "onnx_seg"]
StickerColor = Literal["green", "magenta", "orange"]

DEFAULT_ONNX_PATHS = (
    Path(__file__).resolve().parent.parent.parent / "artifacts" / "liquid_seg.onnx",
    Path(__file__).resolve().parent.parent.parent / "models" / "liquid_seg.onnx",
)


@dataclass(frozen=True)
class StickerDetection:
    """2D centroid, bounding size, pixel area, and principal axis angle of a matte color sticker."""

    color: StickerColor
    cx: float
    cy: float
    width_px: float
    height_px: float
    area_px: float
    angle_deg: float  # principal long-axis angle in image degrees [-90, +90]


def detect_color_sticker(
    frame_bgr: np.ndarray,
    color: StickerColor = "green",
    *,
    min_area_px: float = 20.0,
    search_box: tuple[int, int, int, int] | None = None,
    prefer_xy: tuple[float, float] | None = None,
    prefer_min_area_ratio: float = 0.3,
) -> StickerDetection | None:
    """Detect a matte neon-green or neon-magenta sticker in <1ms using HSV + image moments.

    `search_box` is optional `(x1, y1, x2, y2)` in pixel coordinates.
    `prefer_xy` (full-frame pixels) picks the qualifying blob whose centroid is nearest that point
    instead of the largest one -- needed when several same-colour stickers are in view
    (e.g. the long scoop-handle strip outsizes the round coffee-bag dot). Only blobs of at least
    `prefer_min_area_ratio` x the largest blob's area are considered, so small noise specks lose.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    if search_box is not None:
        x1 = max(0, min(w_img - 2, int(search_box[0])))
        y1 = max(0, min(h_img - 2, int(search_box[1])))
        x2 = max(x1 + 2, min(w_img, int(search_box[2])))
        y2 = max(y1 + 2, min(h_img, int(search_box[3])))
        sub = frame_bgr[y1:y2, x1:x2]
    else:
        x1, y1 = 0, 0
        sub = frame_bgr

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    if color == "green":
        # Bright / neon green matte label (avoids yellow robot arm H~20-32 & royal-blue card H~100-135)
        mask = cv2.inRange(hsv, np.array([38, 80, 55]), np.array([86, 255, 255]))
    elif color == "orange":
        # Orange/amber tab (H~20) on the scoop handle. H 14-23 stays clear of the lime tab and the Lipton
        # yellow label (H~26+) and the green/magenta/blue labels; S/V floors skip white props and the dim
        # brown coffee pouch (H~13, V<130). Margins are a few hue steps: re-measure under venue light.
        mask = cv2.inRange(hsv, np.array([14, 120, 120]), np.array([23, 255, 255]))
    else:
        # Neon pink / magenta matte label (avoids Lipton red H~0-10/175-180 & brown coffee)
        mask = cv2.inRange(hsv, np.array([140, 80, 60]), np.array([172, 255, 255]))

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    if prefer_xy is None:
        best = max(contours, key=cv2.contourArea)
    else:
        # Ignore specks far smaller than the dominant blob (real-camera noise near the reference
        # point must not beat the true sticker), then take the nearest remaining blob.
        largest_area = max(cv2.contourArea(c) for c in contours)
        min_candidate_area = max(min_area_px, prefer_min_area_ratio * largest_area)
        candidates = [c for c in contours if cv2.contourArea(c) >= min_candidate_area]
        if not candidates:
            return None

        def _dist_sq(c: np.ndarray) -> float:
            mc = cv2.moments(c)
            if mc["m00"] <= 1e-5:
                return float("inf")
            dx = x1 + mc["m10"] / mc["m00"] - prefer_xy[0]
            dy = y1 + mc["m01"] / mc["m00"] - prefer_xy[1]
            return dx * dx + dy * dy

        best = min(candidates, key=_dist_sq)
    area = float(cv2.contourArea(best))
    if area < min_area_px:
        return None

    m = cv2.moments(best)
    if m["m00"] <= 1e-5:
        return None
    cx = x1 + float(m["m10"] / m["m00"])
    cy = y1 + float(m["m01"] / m["m00"])

    # Principal axis angle from central second moments
    mu20 = m["mu20"] / m["m00"]
    mu02 = m["mu02"] / m["m00"]
    mu11 = m["mu11"] / m["m00"]
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    (_, _), (rw, rh), _ = cv2.minAreaRect(best)
    long_side = float(max(rw, rh))
    short_side = float(min(rw, rh))

    return StickerDetection(
        color=color,
        cx=cx,
        cy=cy,
        width_px=long_side,
        height_px=short_side,
        area_px=area,
        angle_deg=math.degrees(angle_rad),
    )


class ONNXLiquidSegmenter:
    """Lightweight OpenCV-DNN runner for LabPics-finetuned `liquid_seg.onnx` (1x3x256x256 -> 1x1x256x256)."""

    def __init__(self, onnx_path: Path, input_size: int = 256) -> None:
        self.onnx_path = onnx_path
        self.input_size = input_size
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))

    def predict_mask(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return float32 probability map [0..1] resized back to `crop_bgr.shape[:2]`."""
        h, w = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (resized - mean) / std
        blob = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
        self.net.setInput(blob)
        logits = self.net.forward()  # (1, 1, H, W)
        logits_2d = np.squeeze(logits).astype(np.float32)
        prob_small = 1.0 / (1.0 + np.exp(-np.clip(logits_2d, -20.0, 20.0)))
        return cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class CupROI:
    """Pixel bounding box of the clear cup in the side-view camera frame.

    `y_rim` is the 100% full target line; `y_bottom` is the 0% empty interior bottom (`y_bottom > y_rim`).
    """

    x_left: int
    y_rim: int
    x_right: int
    y_bottom: int
    center_width_ratio: float = 0.50

    def validate(self, frame_shape: tuple[int, ...]) -> "CupROI":
        h, w = frame_shape[:2]
        x1 = max(0, min(w - 2, self.x_left))
        x2 = max(x1 + 4, min(w, self.x_right))
        y1 = max(0, min(h - 4, self.y_rim))
        y2 = max(y1 + 10, min(h, self.y_bottom))
        ratio = min(0.95, max(0.15, self.center_width_ratio))
        return CupROI(x1, y1, x2, y2, ratio)

    def recentered_at(self, new_cx: float, frame_shape: tuple[int, ...]) -> "CupROI":
        """Translate `CupROI` horizontally to `new_cx` while preserving exact cup width."""
        _, w = frame_shape[:2]
        cup_w = self.x_right - self.x_left
        nx1 = int(round(new_cx - cup_w * 0.5))
        nx1 = max(0, min(w - cup_w, nx1))
        return CupROI(nx1, self.y_rim, nx1 + cup_w, self.y_bottom, self.center_width_ratio)

    def inner_x_bounds(self) -> tuple[int, int]:
        width = self.x_right - self.x_left
        margin = int(round(width * (1.0 - self.center_width_ratio) * 0.5))
        ix1 = self.x_left + margin
        ix2 = max(ix1 + 2, self.x_right - margin)
        return ix1, ix2

    @property
    def height_px(self) -> int:
        return max(1, self.y_bottom - self.y_rim)


@dataclass(frozen=True)
class LiquidReading:
    """Thread-safe snapshot of the latest liquid level state."""

    timestamp: float
    raw_ratio: float | None
    filtered_ratio: float | None
    meniscus_y: int | None
    valid: bool
    consecutive_invalid: int
    active_mode: str
    fps: float
    cup_sticker_cx: float | None = None


class LiquidAnalyzer:
    """Side-view liquid meniscus analyzer with cup-sticker ROI tracking & optional ONNX mask fusion."""

    def __init__(
        self,
        roi: CupROI,
        *,
        mode: DetectionMode = "auto",
        median_window: int = 5,
        row_fraction_threshold: float = 0.55,
        lab_diff_threshold: float = 18.0,
        blue_hue_range: tuple[int, int] = (92, 138),
        blue_min_saturation: int = 55,
        blue_min_value: int = 35,
        initial_baseline_ratio: float = 0.0,
        volume_lut: list[tuple[float, float]] | None = None,
        auto_track_cup_sticker: bool = True,
        onnx_model_path: Path | None = None,
    ) -> None:
        self.roi = roi
        self.mode: DetectionMode = mode
        self.row_fraction_threshold = row_fraction_threshold
        self.lab_diff_threshold = lab_diff_threshold
        self.blue_hue_range = blue_hue_range
        self.blue_min_saturation = blue_min_saturation
        self.blue_min_value = blue_min_value
        self.initial_baseline_ratio = initial_baseline_ratio
        self.volume_lut = sorted(volume_lut) if volume_lut else None
        self.auto_track_cup_sticker = auto_track_cup_sticker

        resolved_onnx = onnx_model_path
        if resolved_onnx is None:
            for cand in DEFAULT_ONNX_PATHS:
                if cand.is_file():
                    resolved_onnx = cand
                    break
        self.onnx_segmenter: ONNXLiquidSegmenter | None = None
        if resolved_onnx is not None and resolved_onnx.is_file():
            try:
                self.onnx_segmenter = ONNXLiquidSegmenter(resolved_onnx)
            except Exception:
                self.onnx_segmenter = None

        self._history: deque[float] = deque(maxlen=max(1, median_window))
        self._ref_lab_strip: np.ndarray | None = None
        self._last_onnx_prob: np.ndarray | None = None
        self._last_sticker_cx: float | None = None
        self._resolved_mode: Literal["reference", "blue_bg", "onnx_seg"] = (
            "blue_bg"
            if mode == "blue_bg"
            else ("onnx_seg" if mode == "onnx_seg" else "reference")
        )
        self._consecutive_invalid = 0

    def reset_history(self) -> None:
        self._history.clear()
        self._consecutive_invalid = 0

    def _maybe_track_cup_base_sticker(self, frame_bgr: np.ndarray) -> float | None:
        if not self.auto_track_cup_sticker:
            return None
        h, w = frame_bgr.shape[:2]
        roi = self.roi.validate(frame_bgr.shape)
        band_y1 = max(0, roi.y_bottom - int(max(24, roi.height_px * 0.14)))
        band_y2 = min(h, roi.y_bottom + 32)
        det = detect_color_sticker(
            frame_bgr,
            color="green",
            min_area_px=22.0,
            search_box=(0, band_y1, w, band_y2),
        )
        if det is None:
            return self._last_sticker_cx
        # Smooth EMA horizontal recentering so single-pixel jitter doesn't shake the ROI
        cur_cx = 0.5 * (roi.x_left + roi.x_right)
        blended_cx = 0.65 * det.cx + 0.35 * cur_cx if abs(det.cx - cur_cx) < 12 else det.cx
        self.roi = roi.recentered_at(blended_cx, frame_bgr.shape)
        self._last_sticker_cx = det.cx
        return det.cx

    def set_reference_frame(
        self, frame_bgr: np.ndarray, *, baseline_ratio: float | None = None
    ) -> str:
        """Store pre-pour reference frame (call once pitcher is poised over cup before tilting)."""
        self._maybe_track_cup_base_sticker(frame_bgr)
        roi = self.roi.validate(frame_bgr.shape)
        self.roi = roi
        ix1, ix2 = roi.inner_x_bounds()
        strip_bgr = frame_bgr[roi.y_rim : roi.y_bottom, ix1:ix2]
        blur = cv2.GaussianBlur(strip_bgr, (5, 5), 0)
        self._ref_lab_strip = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        if baseline_ratio is not None:
            self.initial_baseline_ratio = baseline_ratio

        if self.mode == "auto":
            top_rows = max(4, int(roi.height_px * 0.18))
            top_hsv = cv2.cvtColor(blur[:top_rows], cv2.COLOR_BGR2HSV)
            blue_mask = self._compute_blue_mask(top_hsv)
            blue_frac = float(np.mean(blue_mask))
            if blue_frac >= 0.55:
                self._resolved_mode = "blue_bg"
            elif self.onnx_segmenter is not None:
                self._resolved_mode = "onnx_seg"
            else:
                self._resolved_mode = "reference"
        else:
            self._resolved_mode = self.mode

        self.reset_history()
        return self._resolved_mode

    def _compute_blue_mask(self, hsv_strip: np.ndarray) -> np.ndarray:
        h = hsv_strip[:, :, 0]
        s = hsv_strip[:, :, 1]
        v = hsv_strip[:, :, 2]
        return (
            (h >= self.blue_hue_range[0])
            & (h <= self.blue_hue_range[1])
            & (s >= self.blue_min_saturation)
            & (v >= self.blue_min_value)
        )

    def _bottom_up_meniscus(self, liquid_row_mask: np.ndarray) -> int | None:
        """Top row of the liquid run touching the ROI bottom; gaps up to ~2% of cup height
        (bubbles, glints) are bridged. Returns None when the bottom rows hold no liquid."""
        n = int(liquid_row_mask.shape[0])
        if n == 0:
            return None
        max_gap = max(2, int(round(n * 0.02)))
        top: int | None = None
        gap = 0
        for y in range(n - 1, -1, -1):
            if liquid_row_mask[y]:
                top, gap = y, 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        return top

    def _height_to_volume_ratio(self, height_ratio: float) -> float:
        clamped = float(min(1.0, max(0.0, height_ratio)))
        if not self.volume_lut or len(self.volume_lut) < 2:
            return clamped
        xs = [pt[0] for pt in self.volume_lut]
        ys = [pt[1] for pt in self.volume_lut]
        return float(np.interp(clamped, xs, ys))

    def process_frame(self, frame_bgr: np.ndarray, *, fps: float = 0.0) -> LiquidReading:
        now = time.monotonic()
        if frame_bgr is None or frame_bgr.size == 0:
            self._consecutive_invalid += 1
            return LiquidReading(
                timestamp=now,
                raw_ratio=None,
                filtered_ratio=statistics.median(self._history)
                if self._history
                else None,
                meniscus_y=None,
                valid=False,
                consecutive_invalid=self._consecutive_invalid,
                active_mode=self._resolved_mode,
                fps=fps,
                cup_sticker_cx=self._last_sticker_cx,
            )

        sticker_cx = self._maybe_track_cup_base_sticker(frame_bgr)
        roi = self.roi.validate(frame_bgr.shape)
        ix1, ix2 = roi.inner_x_bounds()
        # Exclude the bottom 7% base-sticker zone from meniscus scan so the green base tape never triggers false liquid!
        sticker_guard_rows = int(roi.height_px * 0.08) if sticker_cx is not None else 0
        scan_y_bottom = max(roi.y_rim + 6, roi.y_bottom - sticker_guard_rows)

        strip_bgr = frame_bgr[roi.y_rim : scan_y_bottom, ix1:ix2]
        blur = cv2.GaussianBlur(strip_bgr, (5, 5), 0)

        active = self._resolved_mode
        if active == "reference" and self._ref_lab_strip is None:
            active = self.set_reference_frame(frame_bgr)  # type: ignore[assignment]

        # Run optional ONNX liquid segmentation on the full cup ROI if available
        if self.onnx_segmenter is not None:
            cup_crop = frame_bgr[roi.y_rim : roi.y_bottom, roi.x_left : roi.x_right]
            self._last_onnx_prob = self.onnx_segmenter.predict_mask(cup_crop)
        else:
            self._last_onnx_prob = None

        liquid_row_mask: np.ndarray
        if active == "onnx_seg" and self._last_onnx_prob is not None:
            rel_x1 = max(0, ix1 - roi.x_left)
            rel_x2 = max(rel_x1 + 2, ix2 - roi.x_left)
            prob_strip = self._last_onnx_prob[: (scan_y_bottom - roi.y_rim), rel_x1:rel_x2]
            liquid_row_mask = np.mean(prob_strip >= 0.50, axis=1) >= self.row_fraction_threshold
        elif active == "blue_bg":
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            is_blue = self._compute_blue_mask(hsv)
            non_blue_fraction = 1.0 - np.mean(is_blue, axis=1)
            liquid_row_mask = non_blue_fraction >= self.row_fraction_threshold
        else:
            assert self._ref_lab_strip is not None
            ref_slice = self._ref_lab_strip[: (scan_y_bottom - roi.y_rim)]
            if ref_slice.shape[:2] != blur.shape[:2]:
                self.set_reference_frame(frame_bgr, baseline_ratio=self.initial_baseline_ratio)
                ref_slice = self._ref_lab_strip[: (scan_y_bottom - roi.y_rim)]  # type: ignore[index]
            cur_lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
            dl = (cur_lab[:, :, 0] - ref_slice[:, :, 0]) * 0.55
            da = (cur_lab[:, :, 1] - ref_slice[:, :, 1]) * 1.15
            db = (cur_lab[:, :, 2] - ref_slice[:, :, 2]) * 1.15
            dist = np.sqrt(dl * dl + da * da + db * db)
            changed_fraction = np.mean(dist >= self.lab_diff_threshold, axis=1)
            liquid_row_mask = changed_fraction >= self.row_fraction_threshold

        # Scan bottom-up: the meniscus is the top of the liquid run connected to the cup bottom.
        # A top-down "first liquid row" scan latches onto anything above the surface (the falling
        # stream, the spout entering the ROI, droplets on the wall) and reads near 100% mid-pour;
        # on the 11-28 hand-pour video it overshot by 27-56% in blue_bg mode.
        full_h_px = roi.height_px
        meniscus_rel_row = self._bottom_up_meniscus(liquid_row_mask)

        if meniscus_rel_row is None:
            raw_height_ratio = self.initial_baseline_ratio
            meniscus_y = int(
                round(roi.y_bottom - raw_height_ratio * full_h_px)
            )
        else:
            raw_height_ratio = (full_h_px - meniscus_rel_row) / float(full_h_px)
            raw_height_ratio = max(self.initial_baseline_ratio, raw_height_ratio)
            meniscus_y = roi.y_rim + meniscus_rel_row

        raw_vol_ratio = self._height_to_volume_ratio(raw_height_ratio)
        self._history.append(raw_vol_ratio)
        self._consecutive_invalid = 0
        filtered = float(statistics.median(self._history))

        mode_label = f"{active}+onnx" if (self._last_onnx_prob is not None and active != "onnx_seg") else active
        return LiquidReading(
            timestamp=now,
            raw_ratio=raw_vol_ratio,
            filtered_ratio=filtered,
            meniscus_y=meniscus_y,
            valid=True,
            consecutive_invalid=0,
            active_mode=mode_label,
            fps=fps,
            cup_sticker_cx=sticker_cx,
        )

    def annotate_frame(
        self,
        frame_bgr: np.ndarray,
        reading: LiquidReading,
        *,
        target_ratio: float | None = None,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        roi = self.roi.validate(vis.shape)
        ix1, ix2 = roi.inner_x_bounds()

        # Blend glowing cyan LabPics ONNX liquid mask if loaded!
        if self._last_onnx_prob is not None:
            crop = vis[roi.y_rim : roi.y_bottom, roi.x_left : roi.x_right]
            if crop.shape[:2] == self._last_onnx_prob.shape[:2]:
                mask_bool = self._last_onnx_prob >= 0.50
                overlay = crop.copy()
                overlay[mask_bool] = (
                    0.62 * overlay[mask_bool] + 0.38 * np.array([255, 230, 0])
                ).astype(np.uint8)
                vis[roi.y_rim : roi.y_bottom, roi.x_left : roi.x_right] = overlay

        # Outer cup box (gray) and inner analyzed band (cyan)
        cv2.rectangle(vis, (roi.x_left, roi.y_rim), (roi.x_right, roi.y_bottom), (180, 180, 180), 1)
        cv2.rectangle(vis, (ix1, roi.y_rim), (ix2, roi.y_bottom), (255, 220, 0), 1)

        if reading.cup_sticker_cx is not None:
            sx = int(round(reading.cup_sticker_cx))
            cv2.circle(vis, (sx, roi.y_bottom - 6), 5, (80, 255, 80), -1)

        # Target line (red)
        if target_ratio is not None:
            ty = int(round(roi.y_bottom - target_ratio * roi.height_px))
            cv2.line(vis, (roi.x_left - 15, ty), (roi.x_right + 15, ty), (0, 0, 255), 2)
            cv2.putText(
                vis,
                f"TARGET {target_ratio*100:.0f}%",
                (roi.x_right + 8, max(20, ty - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

        # Current meniscus line (green)
        if reading.meniscus_y is not None and reading.filtered_ratio is not None:
            cv2.line(
                vis,
                (roi.x_left - 10, reading.meniscus_y),
                (roi.x_right + 10, reading.meniscus_y),
                (0, 255, 80),
                2,
            )
            cv2.putText(
                vis,
                f"FILL {reading.filtered_ratio*100:.1f}% ({reading.active_mode}, {reading.fps:.0f}fps)",
                (max(10, roi.x_left), max(24, roi.y_rim - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 80),
                2,
            )
        return vis


def resolve_camera_source(source: int | str) -> int | str:
    """Accept an OpenCV index, a video path, or a macOS camera name (e.g. "Cici's iPhone Camera").

    OpenCV indices on macOS shift whenever a camera is plugged/unplugged (11-28: unplugging the
    DJI moved the iPhone from 2 to 1), so a hard-coded index can silently read the wrong camera.
    Names are resolved through `ffmpeg -f avfoundation -list_devices true`.
    """
    if isinstance(source, int):
        return source
    if source.isdigit():
        return int(source)
    if Path(source).exists():
        return source
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
    ).stderr
    video_section = out.split("audio devices")[0]
    devices = [(int(m.group(1)), m.group(2).strip()) for m in re.finditer(r"\[(\d+)\] (.+)", video_section)]
    for idx, name in devices:
        if name == source:
            return idx
    raise RuntimeError(f"Camera {source!r} not found; available: {[n for _, n in devices]}")


class LiquidLevelMonitor:
    """Background daemon thread continuously reading OpenCV VideoCapture at ~30 FPS."""

    def __init__(
        self,
        source: int | str,
        analyzer: LiquidAnalyzer,
        *,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
    ) -> None:
        self.source = source
        self.analyzer = analyzer
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture_ref_requested = False
        self._capture_ref_baseline: float | None = None
        self._ref_ready_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_reading = LiquidReading(
            timestamp=0.0,
            raw_ratio=None,
            filtered_ratio=None,
            meniscus_y=None,
            valid=False,
            consecutive_invalid=999,
            active_mode=analyzer.mode,
            fps=0.0,
        )
        self._target_overlay: float | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="liquid-level-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def set_target_overlay(self, target_ratio: float | None) -> None:
        with self._lock:
            self._target_overlay = target_ratio

    def request_reference_capture(
        self, *, baseline_ratio: float = 0.0, timeout_s: float = 1.0
    ) -> bool:
        """Capture a fresh reference frame on the next camera tick."""
        with self._lock:
            self._ref_ready_event.clear()
            self._capture_ref_baseline = baseline_ratio
            self._capture_ref_requested = True
        return self._ref_ready_event.wait(timeout=timeout_s)

    def latest(self) -> LiquidReading:
        with self._lock:
            return self._latest_reading

    def latest_annotated_jpeg(self, quality: int = 80) -> bytes | None:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            reading = self._latest_reading
            target = self._target_overlay
        if frame is None:
            return None
        vis = self.analyzer.annotate_frame(frame, reading, target_ratio=target)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return bytes(buf) if ok else None

    def _loop(self) -> None:
        cap = cv2.VideoCapture(resolve_camera_source(self.source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        prev_t = time.monotonic()
        fps_ema = float(self.target_fps)

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                now = time.monotonic()
                dt = max(1e-4, now - prev_t)
                prev_t = now
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)

                if not ok or frame is None:
                    with self._lock:
                        inv = self._latest_reading.consecutive_invalid + 1
                        self._latest_reading = LiquidReading(
                            timestamp=now,
                            raw_ratio=None,
                            filtered_ratio=self._latest_reading.filtered_ratio,
                            meniscus_y=None,
                            valid=False,
                            consecutive_invalid=inv,
                            active_mode=self._latest_reading.active_mode,
                            fps=fps_ema,
                        )
                    time.sleep(0.02)
                    continue

                with self._lock:
                    need_ref = self._capture_ref_requested
                    baseline = self._capture_ref_baseline
                    self._capture_ref_requested = False

                if need_ref:
                    self.analyzer.set_reference_frame(frame, baseline_ratio=baseline)
                    self._ref_ready_event.set()

                reading = self.analyzer.process_frame(frame, fps=fps_ema)
                with self._lock:
                    self._latest_frame = frame
                    self._latest_reading = reading
        finally:
            cap.release()


def run_video_benchmark(
    video_path: Path,
    roi: CupROI,
    mode: DetectionMode,
    ref_frame_index: int = 0,
    baseline_ratio: float = 0.0,
    output_csv: Path | None = None,
) -> list[LiquidReading]:
    """Run offline video verification and print curve monotonicity stats."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    analyzer = LiquidAnalyzer(roi, mode=mode, initial_baseline_ratio=baseline_ratio)
    readings: list[LiquidReading] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx == ref_frame_index:
            chosen = analyzer.set_reference_frame(frame, baseline_ratio=baseline_ratio)
            print(
                f"[Frame {idx}] Reference captured (cup height={analyzer.roi.height_px}px, mode={chosen})"
            )
        if idx >= ref_frame_index:
            readings.append(analyzer.process_frame(frame, fps=30.0))
        idx += 1
    cap.release()

    if output_csv and readings:
        lines = ["frame,raw_ratio,filtered_ratio,meniscus_y\n"]
        for i, r in enumerate(readings):
            lines.append(
                f"{i + ref_frame_index},{r.raw_ratio:.4f},{r.filtered_ratio:.4f},{r.meniscus_y}\n"
            )
        output_csv.write_text("".join(lines))
        print(f"Saved curve CSV to {output_csv}")

    if readings:
        vals = [r.filtered_ratio or 0.0 for r in readings]
        diffs = np.diff(vals)
        max_drop = float(np.min(diffs)) if diffs.size else 0.0
        print(
            f"Processed {len(readings)} frames: start={vals[0]*100:.1f}% -> end={vals[-1]*100:.1f}% "
            f"(worst frame-to-frame dip={max_drop*100:+.2f}%)"
        )
    return readings


def main() -> None:
    parser = argparse.ArgumentParser(description="Test side-view liquid level tracker on a video or live camera.")
    parser.add_argument("--video", type=Path, help="Offline pouring video file to analyze.")
    parser.add_argument("--camera", type=int, default=None, help="Live local camera index to measure FPS/ROI.")
    parser.add_argument(
        "--roi",
        default="480,180,800,620",
        help="Cup ROI as x_left,y_rim,x_right,y_bottom (pixels).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "reference", "blue_bg", "onnx_seg"],
        default="auto",
        help="Meniscus detection mode.",
    )
    parser.add_argument("--onnx", type=Path, default=None, help="Optional path to liquid_seg.onnx.")
    parser.add_argument("--ref-frame", type=int, default=0, help="Frame index to capture reference.")
    parser.add_argument("--baseline", type=float, default=0.0, help="Pre-pour tea base ratio (e.g. 0.50).")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path for curve inspection.")
    parser.add_argument("--save-config", type=Path, default=None, help="Save calibrated CupROI JSON.")
    args = parser.parse_args()

    x1, y1, x2, y2 = (int(v.strip()) for v in args.roi.split(","))
    roi = CupROI(x_left=x1, y_rim=y1, x_right=x2, y_bottom=y2)

    if args.save_config:
        args.save_config.parent.mkdir(parents=True, exist_ok=True)
        args.save_config.write_text(
            json.dumps(
                {
                    "x_left": roi.x_left,
                    "y_rim": roi.y_rim,
                    "x_right": roi.x_right,
                    "y_bottom": roi.y_bottom,
                    "center_width_ratio": roi.center_width_ratio,
                },
                indent=2,
            )
        )
        print(f"Saved CupROI to {args.save_config}")

    if args.video:
        run_video_benchmark(
            args.video,
            roi,
            args.mode,
            ref_frame_index=args.ref_frame,
            baseline_ratio=args.baseline,
            output_csv=args.csv,
        )
    elif args.camera is not None:
        analyzer = LiquidAnalyzer(
            roi, mode=args.mode, initial_baseline_ratio=args.baseline, onnx_model_path=args.onnx
        )
        mon = LiquidLevelMonitor(args.camera, analyzer)
        mon.start()
        time.sleep(0.8)
        mon.request_reference_capture(baseline_ratio=args.baseline)
        print("Streaming live readings for 5 seconds (Ctrl+C to stop)...")
        try:
            for _ in range(25):
                r = mon.latest()
                print(
                    f"fill={((r.filtered_ratio or 0.0)*100):5.1f}% | valid={r.valid} | mode={r.active_mode} | fps={r.fps:.1f}"
                )
                time.sleep(0.2)
        finally:
            mon.stop()


if __name__ == "__main__":
    main()
