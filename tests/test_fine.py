"""位置の細かさ：小数の画素だけずれた二枚で、答えが本当のずれから離れないか"""
import numpy as np
import pytest

from zreso import align as AL

H, W = 220, 300
FY, FX = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]


def moved(seed, x, y):
    """端でつながる、なめらかな絵を、波の位相で正確に動かした物（右へ x・下へ y）"""
    r = np.random.default_rng(seed)
    f = np.fft.rfft2(r.normal(0, 1, (H, W))) * np.exp(-2 * np.pi ** 2 * 3. ** 2 * (FX ** 2 + FY ** 2))
    v = np.fft.irfft2(f * np.exp(-2j * np.pi * (FX * x + FY * y)), (H, W))
    return 128 + 25 * v / v.std()


def test_reading_between_pixels_keeps_a_ramp():
    y, x = np.mgrid[:40, :50].astype(np.float32)
    for s in (.1, .25, .4, .7):
        assert np.abs(AL.Fine(3 * x - 2 * y)(x + s, y - s) - (3 * (x + s) - 2 * (y - s)))[12:-12, 12:-12].max() < 1e-3


@pytest.mark.parametrize("x, y", [(.25, -.25), (1.3, .7), (-2.2, 1.75)])
def test_a_part_of_a_pixel_is_measured_truly(x, y):
    r = np.random.default_rng(1)
    a, b = (np.float32(np.clip(np.rint(moved(3, *at) + r.normal(0, 1, (H, W))), 0, 255))[..., None] for at in ((0, 0), (x, y)))
    none = np.zeros((H, W), bool)
    got = AL.align(a, b, none, none)
    c = np.float64([(W - 1) / 2, (H - 1) / 2, 1])
    assert np.hypot(*(got.M[:2] @ c - c[:2] + (x, y))) < .015          # 前の読み方では .03〜.05
