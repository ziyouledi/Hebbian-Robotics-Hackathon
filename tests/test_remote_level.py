import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hackathon.agent import build_liquid_monitor_from_layout
from hackathon.remote_level import RemoteLevelMonitor


def serve(payloads):
    """Serves the next payload from `payloads` on each GET /level (last one repeats)."""
    state = {"i": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/level":
                self.send_response(404)
                self.end_headers()
                return
            p = payloads[min(state["i"], len(payloads) - 1)]
            state["i"] += 1
            body = json.dumps(p(time.time()) if callable(p) else p).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_http_source_gives_the_remote_monitor():
    assert isinstance(build_liquid_monitor_from_layout("http://10.0.0.5:8082"), RemoteLevelMonitor)


def test_fresh_reading_maps_fill_ratio_and_stale_or_invalid_counts_as_dropout():
    fresh = lambda now: {"t": now, "valid": True, "ml": 147.0, "fill_ratio": 0.70, "method": "hybrid"}
    stale = lambda now: {"t": now - 5, "valid": True, "ml": 147.0, "fill_ratio": 0.70}
    hidden = lambda now: {"t": now, "valid": False, "ml": None, "fill_ratio": None}
    srv, url = serve([fresh, stale, hidden, fresh])
    m = RemoteLevelMonitor(url)
    r = m.poll_once()
    assert r.valid and r.filtered_ratio == 0.70 and r.consecutive_invalid == 0 and r.active_mode == "remote:hybrid"
    r = m.poll_once()
    assert not r.valid and r.consecutive_invalid == 1 and r.filtered_ratio == 0.70  # holds the last value
    r = m.poll_once()
    assert not r.valid and r.consecutive_invalid == 2
    r = m.poll_once()
    assert r.valid and r.consecutive_invalid == 0
    srv.shutdown()


def test_unreachable_camera_mac_is_invalid_not_a_crash():
    m = RemoteLevelMonitor("http://127.0.0.1:9", timeout_s=0.2)
    r = m.poll_once()
    assert not r.valid and r.consecutive_invalid == 1 and r.filtered_ratio is None


def test_livekit_packets_feed_the_same_reading_and_go_stale(tmp_path, monkeypatch):
    import hackathon.remote_level as rl

    creds = tmp_path / "c.json"
    creds.write_text('{"url": "wss://x", "token": "y"}')
    m = rl.LiveKitLevelMonitor(str(creds))
    assert not m.poll_once().valid  # nothing received yet
    m._on_packet(json.dumps({"valid": True, "ml": 140.0, "fill_ratio": 0.667, "method": "meridian",
                             "t": 0.0, "sent_at": time.time()}).encode(), "milk_level")
    r = m.poll_once()  # sender clock "t": 0.0 is ignored; arrival time decides freshness
    assert r.valid and r.filtered_ratio == 0.667 and r.active_mode == "remote:meridian"
    m._on_packet(b'{"valid": true, "fill_ratio": 0.9}', "other_topic")  # ignored
    assert m.poll_once().filtered_ratio == 0.667
    monkeypatch.setattr(rl, "STALE_S", 0.0)
    time.sleep(0.01)
    r = m.poll_once()
    assert not r.valid and r.consecutive_invalid == 1
