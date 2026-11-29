"""Fixed overview camera: LiveKit frame source, homography + parallax geometry, marker detection, bump detection.

Geometry model (oblique phone camera):
    px(xy, z) = H(xy) + kz * (z - z_ref)
    xy(uv, z) = H^-1(uv - kz * (z - z_ref))
H maps measured tool XY to marker pixels on the calibration plane z_ref (motions/ovcal, made by scripts/ov_calib.py).
kz (px per mm of height) is the parallax: a feature h mm BELOW the marker plane is at z = z_ref - h.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from hackathon.real.rig import Abort, Rig, log


# ---------------------------------------------------------------- frame sources
class FrameSource(Protocol):
    def frames(self, n: int = 3, settle: float = 1.0, timeout: float = 6.0) -> list[np.ndarray]: ...
    def close(self) -> None: ...


class LiveKitOverview:
    """Subscribe to one participant's video track in a background thread; keep only the latest frame.

    Credentials come from LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET (source .livekit.env). Never logged.
    Requires `livekit` + `livekit-api` (not in .venv; run via `uv run --with livekit --with livekit-api ...`).
    """

    def __init__(self, room: str, participant: str, *, identity_prefix: str = "cc-reallib",
                 first_frame_timeout: float = 30.0):
        self.room_name, self.participant, self.identity_prefix = room, participant, identity_prefix
        self.im: np.ndarray | None = None
        self.t = 0.0
        self.loop = asyncio.new_event_loop()
        self.room: Any = None
        self.ready = threading.Event()
        self._error: BaseException | None = None
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        if not self.ready.wait(first_frame_timeout):
            self.close()
            raise Abort(f"overview: no frame within {first_frame_timeout:.0f} s ({self._error or 'no track'})")

    @classmethod
    def from_rig(cls, rig: Rig, **kw) -> "LiveKitOverview":
        return cls(rig.room, rig.overview_participant, **kw)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._connect())
        except Exception as e:  # noqa: BLE001
            self._error = e
            return
        self.loop.run_forever()

    async def _connect(self) -> None:
        import cv2
        from livekit import api, rtc

        tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
               .with_identity(f"{self.identity_prefix}-{int(time.time())}").with_name(self.identity_prefix)
               .with_grants(api.VideoGrants(room_join=True, room=self.room_name, can_publish=False,
                                            can_subscribe=True)).to_jwt())
        self.room = rtc.Room()

        @self.room.on("track_subscribed")
        def on_track(track, pub, part):
            if part.identity != self.participant or track.kind != rtc.TrackKind.KIND_VIDEO:
                return

            async def pump():
                async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                    f = ev.frame
                    a = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)
                    self.im = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
                    self.t = time.time()
                    self.ready.set()
            asyncio.ensure_future(pump())

        await self.room.connect(os.environ["LIVEKIT_URL"], tok)

    def frames(self, n: int = 3, settle: float = 1.0, timeout: float = 6.0) -> list[np.ndarray]:
        """n distinct frames all newer than now+settle (so the arm has stopped shaking). Abort if stale."""
        t0 = time.time() + settle
        out: list[tuple[float, np.ndarray]] = []
        while len(out) < n:
            if time.time() - t0 > timeout:
                raise Abort("overview: stale frames (no new frame)")
            if self.im is not None and self.t > t0 and (not out or self.t > out[-1][0] + 0.15):
                out.append((self.t, self.im.copy()))
            time.sleep(0.05)
        return [im for _, im in out]

    def close(self) -> None:
        if self.room is not None:
            fut = asyncio.run_coroutine_threadsafe(self.room.disconnect(), self.loop)
            try:
                fut.result(10)
            except Exception as e:  # noqa: BLE001
                log(f"overview disconnect: {e}")
            self.room = None
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)


# ---------------------------------------------------------------- geometry
def _ptx(Hm: np.ndarray, p: Sequence[float]) -> list[float]:
    v = Hm @ np.array([p[0], p[1], 1.0])
    return [float(v[0] / v[2]), float(v[1] / v[2])]


@dataclass
class OverviewGeometry:
    H: np.ndarray                       # tool XY (mm) -> px, on the plane z_ref
    z_ref: float
    kz: tuple[float, float]             # px per mm of z above z_ref
    Hi: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, np.float64)
        self.Hi = np.linalg.inv(self.H)

    @classmethod
    def load(cls, path: str | Path, z_ref: float, kz: Sequence[float]) -> "OverviewGeometry":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["H_tool_to_px"], np.float64), float(z_ref), (float(kz[0]), float(kz[1])))

    @classmethod
    def from_rig(cls, rig: Rig) -> "OverviewGeometry":
        return cls.load(rig.homography, rig.homography_z_ref, rig.parallax_kz_px_per_mm)

    def px(self, xy: Sequence[float], z: float | None = None) -> list[float]:
        u, v = _ptx(self.H, xy)
        if z is None:
            return [u, v]
        dz = z - self.z_ref
        return [u + self.kz[0] * dz, v + self.kz[1] * dz]

    def xy(self, uv: Sequence[float], z: float | None = None) -> list[float]:
        if z is not None:
            dz = z - self.z_ref
            uv = [uv[0] - self.kz[0] * dz, uv[1] - self.kz[1] * dz]
        return _ptx(self.Hi, uv)


# ---------------------------------------------------------------- detection
@dataclass
class Blob:
    u: float
    v: float
    area: int
    bbox: tuple[int, int, int, int]

    @property
    def uv(self) -> list[float]:
        return [self.u, self.v]


def hsv_blob(im: np.ndarray, lo: Sequence[int], hi: Sequence[int], min_area: int,
             roi: Sequence[int] | None = None, near: Sequence[float] | None = None) -> Blob | None:
    """Largest (or nearest to `near`) HSV blob with centroid inside roi=(u0,u1,v0,v1)."""
    import cv2

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, np.array(lo), np.array(hi)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    cs = [i for i in range(1, n) if s[i, 4] >= min_area
          and (roi is None or (roi[0] < c[i][0] < roi[1] and roi[2] < c[i][1] < roi[3]))]
    if not cs:
        return None
    if near is not None:
        i = min(cs, key=lambda k: math.hypot(c[k][0] - near[0], c[k][1] - near[1]))
    else:
        i = max(cs, key=lambda k: s[k, 4])
    return Blob(float(c[i][0]), float(c[i][1]), int(s[i, 4]), tuple(int(v) for v in s[i, :4]))  # type: ignore[arg-type]


def median_blob(dets: Sequence[Blob | None]) -> Blob | None:
    ds = [d for d in dets if d]
    if not ds:
        return None
    return Blob(float(np.median([d.u for d in ds])), float(np.median([d.v for d in ds])),
                int(np.median([d.area for d in ds])), ds[-1].bbox)


# ---------------------------------------------------------------- bump detection
@dataclass
class BumpDetector:
    """Detect a moved phone: predicted (homography + parallax) vs observed marker error jumps.

    Only evaluated while the tool is inside the calibrated XY region (the homography extrapolates badly beyond it,
    so a fixed threshold at the grasp target would false-trigger). After a bump, recalibrate with scripts/ov_calib.py.
    """

    max_err_px: float = 10.0            # absolute: >~5 mm at 1.9 px/mm
    jump_px: float = 6.0                # relative to the running baseline
    calib_x: tuple[float, float] = (255.0, 305.0)
    calib_y: tuple[float, float] = (10.0, 60.0)
    history: list[float] = field(default_factory=list)

    def in_region(self, tool: Sequence[float]) -> bool:
        return self.calib_x[0] <= tool[0] <= self.calib_x[1] and self.calib_y[0] <= tool[1] <= self.calib_y[1]

    def observe(self, geo: OverviewGeometry, tool: Sequence[float], marker_uv: Sequence[float]) -> dict:
        p = geo.px(tool[:2], tool[2] if len(tool) > 2 else None)
        err = math.hypot(marker_uv[0] - p[0], marker_uv[1] - p[1])
        res: dict[str, Any] = {"pred_err_px": err, "in_region": self.in_region(tool), "bumped": False}
        if not res["in_region"]:
            return res
        base = float(np.median(self.history)) if self.history else None
        if err > self.max_err_px or (base is not None and err - base > self.jump_px):
            res["bumped"] = True
            res["baseline_px"] = base
        else:
            self.history.append(err)
        return res

    def check(self, geo: OverviewGeometry, tool: Sequence[float], marker_uv: Sequence[float]) -> dict:
        r = self.observe(geo, tool, marker_uv)
        if r["bumped"]:
            raise Abort(f"overview camera moved? marker error {r['pred_err_px']:.1f} px "
                        f"(baseline {r.get('baseline_px')}): recalibrate with scripts/ov_calib.py")
        return r
