import numpy as np
import pytest

from hackathon.real.gemini_scene import (Xform, build_prompt, locate_scene_ex, parse_scene_json, prepare_image,
                                         resolve_objects, to_pixels)


def test_norm_to_px_identity():
    xf = Xform(0, 0, 1.0, 1.0, 1280, 720)
    assert xf.norm_to_px([500, 250]) == pytest.approx((320.0, 360.0))


def test_prepare_image_scale_and_crop_roundtrip():
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, xf = prepare_image(frame, None, 640)
    assert (xf.w, xf.h) == (640, 360)
    assert xf.norm_to_px([1000, 1000]) == pytest.approx((1280.0, 720.0))
    _, xf = prepare_image(frame, (100, 50, 1100, 650), 500)        # 1000x600 crop -> 500x300
    assert (xf.u0, xf.v0, xf.w, xf.h) == (100, 50, 500, 300)
    assert xf.norm_to_px([0, 0]) == pytest.approx((100.0, 50.0))
    assert xf.norm_to_px([500, 500]) == pytest.approx((600.0, 350.0))
    assert xf.norm_to_px([1000, 1000]) == pytest.approx((1100.0, 650.0))


def test_prepare_image_clamps_crop_and_no_upscale():
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, xf = prepare_image(frame, (-20, -5, 400, 900), 640)         # clamped to 400x720, smaller than 640: no resize
    assert (xf.u0, xf.v0, xf.w, xf.h, xf.sx) == (0, 0, 400, 720, 1.0)
    with pytest.raises(ValueError):
        prepare_image(frame, (500, 0, 400, 100), 640)


def test_parse_plain_and_fenced():
    t = '[{"label": "a", "point": [100, 200], "confidence": 0.9}]'
    assert parse_scene_json(t) == [{"label": "a", "point": [100.0, 200.0], "confidence": 0.9}]
    assert parse_scene_json("Sure:\n```json\n" + t + "\n```\nDone.")[0]["label"] == "a"


def test_parse_wrapper_missing_conf_and_clamp():
    out = parse_scene_json('{"objects": [{"label": "a", "point": [1, 2]}, {"label": "b", "point": [3, 4], "confidence": 7}]}')
    assert [o["confidence"] for o in out] == [1.0, 1.0]


@pytest.mark.parametrize("bad", ["", None, "no json here", "[1, 2, 3]", '{"label": "a"}',
                                 '[{"label": "a", "point": [1]}]', '[{"label": "a", "point": ["x", 2]}]',
                                 '[{"point": [1, 2]}]'])
def test_parse_malformed_returns_empty(bad):
    assert parse_scene_json(bad) == []


def test_parse_truncated_keeps_complete_entries():
    t = '[{"label": "a", "point": [10, 20], "confidence": 0.8}, {"label": "b", "point": [30'
    assert [o["label"] for o in parse_scene_json(t)] == ["a"]


def test_to_pixels_filters_and_dedups():
    xf = Xform(100, 50, 0.5, 0.5, 500, 300)
    ents = [{"label": "a", "point": [500.0, 500.0], "confidence": 0.7},
            {"label": "a", "point": [0.0, 0.0], "confidence": 0.1},
            {"label": "b", "point": [1200.0, 10.0], "confidence": 1.0},
            {"label": "zzz", "point": [1.0, 1.0], "confidence": 1.0}]
    out = to_pixels(ents, xf, ["a", "b"])
    assert out == {"a": pytest.approx((600.0, 350.0, 0.7))}


def test_prompt_lists_labels():
    objs = resolve_objects(["green_strip", "my_thing"])
    p = build_prompt(objs)
    assert '"green_strip"' in p and '"my_thing": my thing' in p


class _FakeModels:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def generate_content(self, **kw):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return type("R", (), {"text": r})()


def test_locate_scene_retries_once_then_succeeds():
    fake = type("C", (), {})()
    fake.models = _FakeModels([TimeoutError("slow"), '[{"label": "pink_plate", "point": [500, 500], "confidence": 0.9}]'])
    r = locate_scene_ex(np.zeros((720, 1280, 3), np.uint8), ["pink_plate"], client=fake, model="m")
    assert r.attempts == 2 and r.error is None
    assert r.points["pink_plate"] == pytest.approx((640.0, 360.0, 0.9))


def test_locate_scene_gives_up_after_retry():
    fake = type("C", (), {})()
    fake.models = _FakeModels([TimeoutError("a"), "garbage"])
    r = locate_scene_ex(np.zeros((720, 1280, 3), np.uint8), ["pink_plate"], client=fake, model="m", retries=1)
    assert r.points == {} and r.error == "no points parsed" and fake.models.calls == 2
