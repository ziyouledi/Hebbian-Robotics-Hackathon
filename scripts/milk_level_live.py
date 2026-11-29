"""Live liquid volume in the clear cup on the side camera (scripts/cup_level.py: a segmentation
network and a colour detector must agree on the liquid level; the cup's rim is the ruler).

Open http://127.0.0.1:8082 (run with --host 0.0.0.0 so other machines on the LAN can open
http://<this-mac-ip>:8082 too): rim tips and rim line (red), liquid level at the cup walls (green),
the reading in ml and POUR / SLOW / STOP against --target. Readings are medians over the last few valid
frames; frames where the cup is hidden give no reading, and a held value is dropped after 2 s.

    python scripts/milk_level_live.py --camera 1 --host 0.0.0.0 --method meridian_seg --target 140 --margin 10

HTTP endpoints:
  /            page with the annotated MJPEG stream (/stream.mjpg)
  /level       JSON for the pour program, CORS-open, served from the latest computed values:
               {"t": unix time of the latest camera frame, "valid": a detection within the last 0.5 s,
                "ml": median reading or null, "fill_ratio": ml / cup-to-the-rim ml or null,
                "target_ml": --target or null, "stop": ml >= target - margin, "method": "meridian",
                "last_valid_age_s": seconds since the last detection, "reason": why no detection now}
               Use "ml"/"stop" only while "valid" is true and "t" is fresh; treat valid=false (or a
               stale "t") as "stop pouring", because "stop" cannot turn true without a reading.
               With --method meridian_seg also "agree" (this frame: both detectors within tolerance,
               null if either has no level), "seg_ml" (network) and "geo_ml" (colour detector).
  /explain?on=1  (or on=0) switch the explain overlay (network mask, wall points, rim width, depth)
  /raw.jpg     latest un-annotated camera frame
  /cal?ml=N    optional one-point calibration: the cup currently holds N ml (not persisted)
"""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import statistics
import threading
import time

import cv2
import numpy as np

import milk_level_proto

ML_METHODS = ("color", "hybrid", "meridian", "meridian_seg")  # methods whose reading is in ml

PAGE = b"""<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>Milk level</title><style>body{margin:0;background:#111;color:#eee;font:16px system-ui}
img{width:100%;max-width:1280px;display:block;margin:auto}</style></head>
<body><img src="/stream.mjpg"></body></html>"""


class Live:
    """--method color: milk_level_proto (colour of tea/milk tea, cup-bottom width as the ruler, calibrated
    to ml; most accurate, but needs the phone's colours to stay as calibrated).
    --method rim: rim_level (liquid_seg.onnx surface, mm below the rim; colour-independent, see its notes)."""

    def __init__(self, camera: int, window: int, stops: dict[str, float], method: str) -> None:
        self.cap = cv2.VideoCapture(camera, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.values: deque[float] = deque(maxlen=window)
        self.depths: deque[float] = deque(maxlen=window)
        self.stops = stops
        self.method = method
        self.target: float | None = None
        self.log = None
        self.jpeg = b""
        self.raw_frame = None
        self.lock = threading.Lock()
        self.fps = 0.0
        self.fresh = threading.Condition()
        self.grab_frame, self.grab_t, self.grab_seq = None, 0.0, 0
        self.loop_ms: dict = {}
        self.reason = ""
        self.last_ok = 0.0
        self.margin = 5.0
        self.explain = False
        self.extra: dict = {}  # meridian_seg: per-frame agree / seg_ml / geo_ml
        self.status: dict = {"t": None, "valid": False, "ml": None, "fill_ratio": None, "target_ml": None,
                             "stop": False, "method": method}

    def grab_loop(self) -> None:
        """Keep only the newest camera frame. cap.read() blocks about one frame period; doing it here
        lets the measuring loop start on the freshest frame at once instead of waiting after each one."""
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.fresh:
                self.grab_frame, self.grab_t = frame, time.time()
                self.grab_seq += 1
                self.fresh.notify()

    def full_ml(self) -> float:
        """Volume of the cup filled to the rim, for fill_ratio."""
        if self.method in ("meridian", "meridian_seg"):
            import cup_level
            return float(cup_level.ml_from_q(0.0))
        return milk_level_proto.volume_ml(milk_level_proto.CUP_HEIGHT_MM)

    def _publish(self, t_frame: float) -> None:
        """Snapshot for GET /level (ml methods only; 'rim' reports depth, not ml)."""
        is_ml = self.method in ML_METHODS
        cur = statistics.median(self.values) if (self.values and is_ml) else None
        st = {
            "t": round(t_frame, 3),
            "valid": bool(cur is not None and t_frame - self.last_ok <= 0.5),
            "ml": None if cur is None else round(cur, 1),
            "fill_ratio": None if cur is None else round(cur / self.full_ml(), 3),
            "target_ml": self.target,
            "stop": bool(cur is not None and self.target is not None and cur >= self.target - self.margin),
            "method": self.method,
            # Extras: seconds since the last frame with a detection (None before the first one), and
            # why the current frame has none. A pour program should stop pouring when valid is false.
            "last_valid_age_s": None if not self.last_ok else round(t_frame - self.last_ok, 2),
            "reason": "" if t_frame == self.last_ok else self.reason,
            "fps": round(self.fps, 1),
            "loop_ms": {k: round(v, 1) for k, v in self.loop_ms.items()},
        }
        if self.method == "meridian_seg":
            # This frame only: did the two detectors agree, and what did each read (null = no level).
            st.update(agree=self.extra.get("agree"), seg_ml=self.extra.get("seg_ml"), geo_ml=self.extra.get("geo_ml"))
        with self.lock:
            self.status = st

    def _read(self, frame, vis):
        """Returns (value, unit, rising) and draws the detection on vis; value None if no reading."""
        if self.method == "color":
            r = milk_level_proto.analyze(frame)
            if r is None:
                return None
            blob = cv2.resize(r["blob"].astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
            cv2.line(vis, (0, int(r["top"])), (vis.shape[1], int(r["top"])), (255, 0, 255), 2)
            return r["ml"]
        if self.method == "meridian_seg":
            import cup_level
            dbg = {}
            m = cup_level.measure_seg(frame, dbg)
            geo, seg = dbg.get("geo"), dbg.get("seg")
            self.extra = {
                "agree": None if (geo is None or seg is None) else bool(dbg.get("agree")),
                "geo_ml": None if geo is None else round(geo["ml"], 1),
                "seg_ml": None if seg is None else round(seg["ml"], 1),
            }
            if self.explain:
                cup_level.draw_explain(vis, dbg, m)
            elif geo is not None:
                cup_level.draw(vis, geo, None)
                if seg is not None:  # the network's level at the two walls
                    for x, y in ((geo["x_el"], seg["y_el"]), (geo["x_er"], seg["y_er"])):
                        cv2.circle(vis, (int(x), int(y)), 9, (255, 0, 255), 2)
            if m is None:
                self.reason = dbg.get("reason", "")
                return None
            self.depths.append(m["q"])
            return m["ml"]
        if self.method == "meridian":
            import cup_level
            dbg: dict = {}
            m = cup_level.measure(frame, dbg)
            if m is None:
                self.reason = dbg.get("reason", "")
                return None
            cup_level.draw(vis, m, dbg)
            self.depths.append(m["q"])
            return m["ml"]
        import rim_level
        if self.method == "hybrid":
            m = rim_level.measure_hybrid(frame)
            if m is None:
                return None
            x0, x1 = int(m["rim_window"][0]), int(m["rim_window"][1])
            cv2.line(vis, (x0, int(m["rim_y"])), (x1, int(m["rim_y"])), (0, 0, 255), 2)
            cv2.line(vis, (x0, int(m["surface_y"])), (x1, int(m["surface_y"])), (0, 255, 0), 3)
            self.depths.append(m["depth_mm"])
            return rim_level.depth_to_ml(m["depth_mm"])
        m = rim_level.measure(frame)
        if m is None:
            return None
        x0, x1 = int(m["rim_window"][0]), int(m["rim_window"][1])
        cv2.line(vis, (x0, int(m["rim_y"])), (x1, int(m["rim_y"])), (0, 0, 255), 2)
        cv2.line(vis, (x0, int(m["surface_y"])), (x1, int(m["surface_y"])), (0, 255, 0), 3)
        return m["depth_mm"]

    def loop(self) -> None:
        last = time.time()
        unit = "ml" if self.method in ML_METHODS else "mm below rim"
        seen = 0
        threading.Thread(target=self.grab_loop, daemon=True).start()
        while True:
            t_a = time.perf_counter()
            with self.fresh:
                while self.grab_seq == seen:
                    self.fresh.wait(timeout=1.0)
                seen, frame, t_frame = self.grab_seq, self.grab_frame, self.grab_t
            t_b = time.perf_counter()
            vis = frame.copy()
            with self.lock:
                self.raw_frame = frame  # encoded only when /raw.jpg is asked for
            val = self._read(frame, vis)
            t_c = time.perf_counter()
            if val is not None:
                self.values.append(val)
                self.last_ok = t_frame
            elif self.values and t_frame - self.last_ok > 2.0:
                # Cup hidden for a while: drop the held value rather than keep showing a stale number.
                self.values.clear()
                self.depths.clear()
            self._publish(t_frame)
            lines = []
            if self.values:
                cur = statistics.median(self.values)
                lines.append((f"{cur:5.1f} {unit}", 1.4))
                # color: value rises with milk (ml); rim: value falls (depth). Next stop = nearest not yet reached.
                if self.method in ML_METHODS:
                    todo = [(n, v - cur) for n, v in self.stops.items() if v - cur > -1]
                else:
                    todo = [(n, cur - v) for n, v in self.stops.items() if cur - v > -0.5]
                if todo:
                    n, gap = min(todo, key=lambda t: t[1])
                    lines.append((f"next stop '{n}': {gap:4.1f} {unit.split()[0]} to go", 1.0))
                else:
                    lines.append(("past every stop", 1.0))
            else:
                lines.append(("no reading", 1.4))
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - last)
            last = now
            lines.append(((f"[{self.method}] live" if val is not None else f"[{self.method}] no detection: {self.reason}" + (" - holding last" if self.values else "")) + f"   {self.fps:4.1f} fps", 0.7))
            if self.target is not None and self.values and self.method in ML_METHODS:
                cur = statistics.median(self.values)
                word, color = (("STOP", (0, 0, 255)) if cur >= self.target - self.margin else
                               ("SLOW", (0, 200, 255)) if cur >= self.target - 15 else ("POUR", (0, 200, 0)))
                cv2.rectangle(vis, (vis.shape[1] - 420, 20), (vis.shape[1] - 20, 160), color, -1)
                cv2.putText(vis, word, (vis.shape[1] - 400, 135), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (255, 255, 255), 10, cv2.LINE_AA)
                cv2.putText(vis, f"target {self.target:.0f} ml", (vis.shape[1] - 410, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
            if self.log is not None:
                self.log.write(f"{time.time():.3f},{'' if val is None else round(val, 2)},{'' if not self.values else round(statistics.median(self.values), 2)}\n")
                self.log.flush()
            for i, (line, size) in enumerate(lines):
                y = 55 + i * 48
                cv2.putText(vis, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(vis, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.lock:
                    self.jpeg = buf.tobytes()
            # Where the loop's time goes (smoothed ms): waiting for the camera, measuring, drawing + JPEG.
            t_d = time.perf_counter()
            for key, dt in (("camera", t_b - t_a), ("measure", t_c - t_b), ("draw_encode", t_d - t_c)):
                self.loop_ms[key] = 0.9 * self.loop_ms.get(key, dt * 1000) + 0.1 * dt * 1000


def handler(live: Live):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/cal?ml="):
                import rim_level
                ml = float(self.path.split("=", 1)[1])
                with live.lock:
                    d = statistics.median(live.depths) if live.depths else None
                if d is not None and live.method in ("meridian", "meridian_seg"):
                    import cup_level
                    k = cup_level.set_known_volume(d, ml)
                    live.values.clear()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(f"calibrated: depth q={d:.3f} = {ml:.0f} ml, VOL_K {k:.1f}".encode())
                    return
                if d is None:
                    self.send_response(409)
                    self.end_headers()
                    self.wfile.write(b"no reading to calibrate on")
                    return
                h = rim_level.set_known_volume(d, ml)
                live.values.clear()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(f"calibrated: depth {d:.1f} mm = {ml:.0f} ml, rim height {h:.1f} mm".encode())
                return
            if self.path.split("?")[0] == "/level":
                # Latest reading as JSON for the pour program on another machine; no processing here.
                with live.lock:
                    body = json.dumps(live.status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/explain"):
                # /explain?on=1 or /explain?on=0: switch the explain overlay without restarting.
                live.explain = not self.path.endswith("on=0")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(f"explain overlay {'on' if live.explain else 'off'}".encode())
                return
            if self.path == "/raw.jpg":
                with live.lock:
                    raw_frame = live.raw_frame
                jpg = b"" if raw_frame is None else cv2.imencode(".jpg", raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(jpg)
                return
            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while True:
                        with live.lock:
                            jpg = live.jpeg
                        if jpg:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=1, help="OpenCV camera index (check which one is the phone).")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from the phone on the same network")
    ap.add_argument("--window", type=int, default=9, help="median over this many valid frames (~0.4 s)")
    ap.add_argument("--method", choices=["meridian_seg", "meridian", "hybrid", "color", "rim"], default="meridian_seg",
                    help="meridian_seg: cup_level.py, segmentation network + colour detector must agree on the "
                         "liquid level at the cup walls, rim tips as ruler (default); meridian: colour detector only; "
                         "hybrid/color/rim: earlier attempts, kept for comparison")
    ap.add_argument("--margin", type=float, default=5.0, help="show STOP this many ml before --target (pour a bit less)")
    ap.add_argument("--target", type=float, default=None, help="show POUR / SLOW / STOP for this many ml (color method)")
    ap.add_argument("--explain", action="store_true",
                    help="meridian_seg: draw the network mask, both detectors' wall points, rim width and depth")
    ap.add_argument("--log", default=None, help="append t,raw,median readings to this CSV")
    ap.add_argument("--stops", default=None,
                    help="name=value list; ml for --method color (default less=120,normal=140,more=160), "
                         "mm below rim for --method rim (default less=33.7,normal=28.7,more=16.9)")
    args = ap.parse_args()
    default = "less=33.7,normal=28.7,more=16.9" if args.method == "rim" else "less=120,normal=140,more=160"
    stops = {k: float(v) for k, v in (kv.split("=") for kv in (args.stops or default).split(","))}
    live = Live(args.camera, args.window, stops, args.method)
    live.target = args.target
    live.margin = args.margin
    live.explain = args.explain
    if args.log:
        live.log = open(args.log, "a")
        live.log.write("t,raw,median\n")
    threading.Thread(target=live.loop, daemon=True).start()
    print(f"Milk level live view at http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), handler(live)).serve_forever()


if __name__ == "__main__":
    main()
