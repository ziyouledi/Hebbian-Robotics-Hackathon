"""Liquid level read from another machine over the LAN, as a drop-in for LiquidLevelMonitor.

The side camera (an iPhone via Continuity Camera) is plugged into one Mac, which runs
`scripts/milk_level_live.py` and serves `GET /level` (JSON) plus the annotated MJPEG view. The robot
arm is on another laptop. On that laptop pass the Mac's URL instead of a camera index:

    python -m hackathon.hud_server --level-camera http://<camera-mac-ip>:8082 --order-port 8090

`build_liquid_monitor_from_layout` returns this class for http(s) sources, so skills.py and the HUD
use it unchanged: `latest()` gives a LiquidReading whose `filtered_ratio` is the remote `fill_ratio`
(volume / full cup). A reading older than STALE_S, or a failed request, is `valid=False`, and
`consecutive_invalid` counts such polls, so the pour's vision-dropout stop still works.

The remote reader needs no reference frame and no ROI, so `request_reference_capture` and the HUD's
ROI clicks do nothing here.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import time
import urllib.request

from hackathon.vision import CupROI, LiquidReading

STALE_S = 1.0


@dataclass
class _RemoteAnalyzer:
    """Only what the HUD touches (ROI clicks, reference baseline); unused remotely."""

    roi: CupROI
    initial_baseline_ratio: float = 0.0


class RemoteLevelMonitor:
    def __init__(self, base_url: str, poll_hz: float = 20.0, timeout_s: float = 0.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_s = 1.0 / poll_hz
        self.timeout_s = timeout_s
        self.analyzer = _RemoteAnalyzer(CupROI(x_left=0, y_rim=0, x_right=1, y_bottom=1))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._invalid = 0
        self._last_json: dict | None = None
        self._jpeg: bytes | None = None
        self._jpeg_at = 0.0
        self._reading = LiquidReading(
            timestamp=time.monotonic(), raw_ratio=None, filtered_ratio=None, meniscus_y=None,
            valid=False, consecutive_invalid=0, active_mode="remote", fps=0.0,
        )

    # -- LiquidLevelMonitor interface -------------------------------------------------------
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="remote-level", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def latest(self) -> LiquidReading:
        with self._lock:
            return self._reading

    def set_target_overlay(self, target_ratio: float | None) -> None:
        pass  # the camera Mac draws its own --target line

    def request_reference_capture(self, *, baseline_ratio: float = 0.0, timeout_s: float = 1.0) -> bool:
        return True  # the remote reader has no reference frame

    def latest_annotated_jpeg(self, quality: int = 80) -> bytes | None:
        """The camera Mac's latest frame, fetched at most twice a second for the HUD."""
        now = time.monotonic()
        if now - self._jpeg_at > 0.5:
            self._jpeg_at = now
            try:
                with urllib.request.urlopen(self.base_url + "/raw.jpg", timeout=self.timeout_s) as r:
                    self._jpeg = r.read()
            except OSError:
                pass
        return self._jpeg

    # -- polling ---------------------------------------------------------------------------
    def _fetch(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.base_url + "/level", timeout=self.timeout_s) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def poll_once(self) -> LiquidReading:
        t0 = time.monotonic()
        data = self._fetch()
        fresh = (
            data is not None
            and bool(data.get("valid"))
            and data.get("fill_ratio") is not None
            and (data.get("t") is None or time.time() - float(data["t"]) <= STALE_S)
        )
        self._invalid = 0 if fresh else self._invalid + 1
        with self._lock:
            prev = self._reading
            ratio = float(data["fill_ratio"]) if fresh else prev.filtered_ratio
            self._last_json = data
            self._reading = LiquidReading(
                timestamp=t0,
                raw_ratio=ratio,
                filtered_ratio=ratio,
                meniscus_y=None,
                valid=fresh,
                consecutive_invalid=self._invalid,
                active_mode="remote:" + str((data or {}).get("method", "?")),
                fps=1.0 / max(1e-3, t0 - prev.timestamp) if prev.timestamp else 0.0,
            )
            return self._reading

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.poll_once()
            self._stop.wait(max(0.0, self.poll_s - (time.monotonic() - t0)))


class LiveKitLevelMonitor(RemoteLevelMonitor):
    """Same reading, received as data packets (topic `milk_level`) in the station's LiveKit room,
    published by scripts/level_livekit_pub.py on the camera Mac. No shared LAN needed.

        python -m hackathon.hud_server --level-camera livekit:/path/to/creds.json

    creds.json is {"url": "wss://...", "token": "..."}; a watch-only token is enough (it can
    subscribe to data). A packet older than STALE_S (by its sender clock, or by arrival when the two
    clocks disagree) counts as no reading.
    """

    TOPIC = "milk_level"

    def __init__(self, creds_path: str, poll_hz: float = 20.0) -> None:
        super().__init__("livekit", poll_hz=poll_hz)
        self.creds = json.loads(open(creds_path).read())
        self._packet: dict | None = None
        self._packet_at = 0.0
        self._pkt_lock = threading.Lock()
        self._lk_thread: threading.Thread | None = None
        self.latency_s: float | None = None

    def start(self) -> None:
        if self._lk_thread is None:
            self._lk_thread = threading.Thread(target=self._run_room, name="livekit-level", daemon=True)
            self._lk_thread.start()
        super().start()

    def latest_annotated_jpeg(self, quality: int = 80) -> bytes | None:
        return None  # the annotated view is a video track in the room (meet.livekit.io / RUA viewer)

    def _on_packet(self, payload: bytes, topic: str) -> None:
        if topic != self.TOPIC:
            return
        try:
            data = json.loads(payload)
        except ValueError:
            return
        now = time.time()
        if data.get("sent_at"):
            self.latency_s = now - float(data["sent_at"])
        with self._pkt_lock:
            self._packet, self._packet_at = data, now

    def _fetch(self) -> dict | None:
        with self._pkt_lock:
            data, at = self._packet, self._packet_at
        if data is None or time.time() - at > STALE_S:
            return None
        data = dict(data)
        # Judge freshness by arrival time; the sender's clock may differ from ours.
        data["t"] = at
        return data

    def _run_room(self) -> None:
        import asyncio

        from livekit import rtc

        async def run() -> None:
            while not self._stop.is_set():
                room = rtc.Room()

                @room.on("data_received")
                def _rx(packet: "rtc.DataPacket") -> None:
                    self._on_packet(packet.data, packet.topic)

                try:
                    await room.connect(self.creds["url"], self.creds["token"])
                    while not self._stop.is_set() and room.isconnected():
                        await asyncio.sleep(0.5)
                except Exception:  # noqa: BLE001 - reconnect below; readings go stale meanwhile
                    pass
                finally:
                    try:
                        await room.disconnect()
                    except Exception:  # noqa: BLE001
                        pass
                if not self._stop.is_set():
                    await asyncio.sleep(2.0)

        asyncio.run(run())
