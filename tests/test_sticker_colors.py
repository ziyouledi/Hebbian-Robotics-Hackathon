"""Each sticker color must pick out its own sticker and nothing else in the wrist-camera scene.

Colors are the sim's RGBA values (src/hackathon/mujoco_sim.py) plus the on-hand sticky tabs
(white-balanced from a photo). The scoop strip is a bigger blob than the coffee-bag dot, which is
what made the largest-green-blob detector pick the scoop when both were green; now the scoop is
green and the coffee bag orange.
"""

import numpy as np
import pytest

from hackathon.vision import detect_color_sticker

SCENE_RGB = {
    "coffee_pouch_brown": (0.46, 0.35, 0.26),
    "coffee_tab_brown": (0.38, 0.28, 0.20),
    "tea_tab_red": (0.82, 0.12, 0.14),
    "white_box": (0.95, 0.95, 0.96),
    "white_riser": (0.95, 0.95, 0.94),
    "blue_card": (0.04, 0.28, 0.88),
    "cyan_coaster": (0.15, 0.72, 0.85),
    "grey_scoop": (0.26, 0.28, 0.30),
}
GREEN = (0.10, 0.94, 0.18)  # scoop handle strip, cup base strip
MAGENTA = (0.94, 0.14, 0.78)  # tea bag dot
ORANGE = (0.95, 0.74, 0.33)  # coffee bag dot


def _bgr(rgb, scale=1.0):
    return [int(round(min(1.0, c * scale) * 255)) for c in reversed(rgb)]


def _scene(scale=1.0):
    """640x480 frame: background props as large patches, then the three stickers."""
    img = np.full((480, 640, 3), 30, dtype=np.uint8)
    x = 0
    for rgb in SCENE_RGB.values():
        img[300:480, x : x + 80] = _bgr(rgb, scale)
        x += 80
    img[60:80, 40:80] = _bgr(ORANGE, scale)  # coffee dot, 20x40 = 800 px
    img[60:80, 300:340] = _bgr(MAGENTA, scale)  # tea dot
    img[150:190, 420:560] = _bgr(GREEN, scale)  # scoop strip, 40x140 = 5600 px (bigger than the dot)
    return img


@pytest.mark.parametrize("scale", [1.0, 0.75, 0.55])  # full light down to a shadowed shelf
def test_each_color_finds_only_its_own_sticker(scale):
    img = _scene(scale)
    green = detect_color_sticker(img, color="green")
    magenta = detect_color_sticker(img, color="magenta")
    orange = detect_color_sticker(img, color="orange")
    assert orange is not None and (orange.cx, orange.cy) == pytest.approx((59.5, 69.5), abs=2)
    assert magenta is not None and (magenta.cx, magenta.cy) == pytest.approx((319.5, 69.5), abs=2)
    assert green is not None and (green.cx, green.cy) == pytest.approx((489.5, 169.5), abs=2)


@pytest.mark.parametrize("scale", [1.0, 0.75, 0.55])
def test_props_alone_trigger_no_sticker(scale):
    img = np.full((480, 640, 3), 30, dtype=np.uint8)
    x = 0
    for rgb in SCENE_RGB.values():
        img[100:480, x : x + 80] = _bgr(rgb, scale)
        x += 80
    for color in ("green", "magenta", "orange"):
        assert detect_color_sticker(img, color=color) is None, color


def test_orange_ignores_the_other_on_hand_tabs():
    """The sticky-tab pack: pink, green, lime, orange, blue (photo, white-balanced). Only orange is orange.

    Lime (H~26) is the near miss: 6 hue steps from orange (H~20)."""
    tabs = {
        "pink": (0.95, 0.43, 0.55),
        "green": (0.83, 0.95, 0.48),
        "lime": (0.95, 0.88, 0.38),
        "blue": (0.32, 0.74, 0.95),
    }
    img = np.full((480, 640, 3), 30, dtype=np.uint8)
    for i, rgb in enumerate(tabs.values()):
        img[100:300, 20 + i * 120 : 120 + i * 120] = _bgr(rgb)
    assert detect_color_sticker(img, color="orange") is None
    img[350:400, 500:600] = _bgr(ORANGE)
    found = detect_color_sticker(img, color="orange")
    assert found is not None and found.cx == pytest.approx(549.5, abs=2)
