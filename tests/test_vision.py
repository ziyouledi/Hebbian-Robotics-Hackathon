"""Synthetic regression tests for the side-view liquid level analyzer (no camera/video needed)."""
import numpy as np
import pytest

from hackathon.vision import CupROI, LiquidAnalyzer

BLUE = (180, 60, 20)    # BGR royal blue backdrop
TEA = (20, 60, 140)     # BGR brown-red tea
ROI = CupROI(x_left=100, y_rim=50, x_right=300, y_bottom=450)


def frame(level_y: int | None, stream: bool = False) -> np.ndarray:
    img = np.zeros((500, 400, 3), np.uint8)
    img[:] = BLUE
    if level_y is not None:
        img[level_y:450, 100:300] = TEA
        if stream:  # falling stream from above the ROI down to the surface, ~30% of the analysed band
            img[0:level_y, 185:215] = TEA
    return img


@pytest.mark.parametrize("mode", ["reference", "blue_bg"])
def test_reads_surface_not_falling_stream(mode):
    an = LiquidAnalyzer(ROI, mode=mode, median_window=1)
    an.set_reference_frame(frame(None))
    still = an.process_frame(frame(300))
    pouring = an.process_frame(frame(300, stream=True))
    assert still.meniscus_y == pytest.approx(300, abs=3)
    assert pouring.meniscus_y == pytest.approx(300, abs=3)


@pytest.mark.parametrize("mode", ["reference", "blue_bg"])
def test_ignores_blob_above_surface(mode):
    """A spout/droplet blob above the surface that spans the band must not be read as the level."""
    an = LiquidAnalyzer(ROI, mode=mode, median_window=1)
    an.set_reference_frame(frame(None))
    img = frame(350)
    img[120:140, 100:300] = TEA  # wide blob well above the surface, not connected to it
    assert an.process_frame(img).meniscus_y == pytest.approx(350, abs=3)
