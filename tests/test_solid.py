import numpy as np
import pytest
from scipy import ndimage

from make import dicom
from zreso.cli import main, rules
from zreso.compare import Rules
from zreso.read import Picture
from zreso.solid import compare
from zreso.volume import Volume

BODY = [((0, 0, 0), (20, 34, 38), 1040), ((-4, 10, -12), (9, 10, 12), 60), ((5, -12, 8), (8, 9, 12), -50), ((3, 14, 16), (5, 5, 6), 120)]


def body(shape=(36, 90, 100), gap=(1., 1., 1.), more=(), turn=0., slide=(0, 0, 0), sd=20., seed=1):
    """だ円の体と臓器。more：(まん中 mm, 半径 mm, 差)。turn：たて・よこの面での傾き（度）"""
    z, y, x = np.meshgrid(*((np.arange(n) - (n - 1) / 2) * g for n, g in zip(shape, gap)), indexing="ij")
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    z, y, x = z + slide[0], c * y - s * x + slide[1], s * y + c * x + slide[2]
    v = np.full(shape, -1000., np.float32)
    for (a, b, d), r, h in [*BODY, *((p, (q, q, q), h) for p, q, h in more)]:
        far = (np.sqrt(((z - a) / r[0]) ** 2 + ((y - b) / r[1]) ** 2 + ((x - d) / r[2]) ** 2) - 1) * min(r)
        v += h / (1 + np.exp(np.clip(far / .5, -30, 30)))
    n = ndimage.gaussian_filter(np.random.default_rng(seed).normal(0, 1, shape), (0, .7, .7))
    return Volume((v + n * sd / n.std()).astype(np.float32), gap, "HU")


SPOT = ((2, -8, -14), 5, 22)             # 半径 5 mm、差は雑音とほぼ同じ


def test_faint_ball_is_found_only_as_a_solid():
    """断面 1 枚では雑音に埋もれる薄い影が、立体では見つかる"""
    a, b = body(), body(more=[SPOT], seed=2)
    got = compare(a, b, rules("values"))
    assert [c["kind"] for c in got["changes"]] == ["増えた"]
    c = got["changes"][0]
    assert np.abs(np.subtract(c["at"], (49.5 - 14, 44.5 - 8, 17.5 + 2))).max() < 2 and abs(c["diameter_mm"] - 10) < 2 and abs(c["difference"] - 22) < 13          # 同じ条件 10 回で 21.3 ± 5.1
    from zreso.compare import compare as flat
    assert not flat(Picture(a.values[19], unit="HU"), Picture(b.values[19], unit="HU"), rules("values"))["changes"]


def test_tilt_and_shift_are_not_changes():
    got = compare(body(), body(turn=1.5, slide=(1.3, -2.2, .7), seed=3))
    assert not got["changes"] and got["place"]["how"] == "重ねた" and got["place"]["turn"] == pytest.approx(1.5, abs=.1)


def test_other_slice_thickness_and_count():
    """前回と今回で、断面の厚さも枚数も画素の間隔も違う時は、mm で重ねる"""
    a = body((24, 100, 110), (1.5, .9, .9))
    assert not compare(a, body(seed=4))["changes"]
    got = compare(a, body(more=[((2, -8, -14), 4, 90)], seed=4))
    assert [c["kind"] for c in got["changes"]] == ["増えた"]


def test_names_and_sizes():
    base = [((2, -8, -14), 5, 150)]
    kinds = lambda now: [c["kind"] for c in compare(body(more=base), body(more=now, seed=5))["changes"]]      # noqa: E731
    assert kinds([]) == ["消えた"] and kinds([((2, -8, -14), 7, 150)]) == ["形が変わった"] and kinds([((2, -8, -14), 5, 230)]) == ["変わった"]


def test_noise_only_and_same():
    a = body()
    assert compare(a, a)["verdict"] == "同じ"
    assert not any(compare(body(seed=s), body(seed=s + 50))["changes"] for s in (10, 11, 12))


def test_refusals():
    a = body((8, 40, 40))
    v = Volume(a.values, None, "HU")
    assert compare(a, v)["verdict"] == "比べられない"
    assert compare(a, Volume(a.values, a.spacing, "℃"))["verdict"] == "比べられない"
    assert compare(Volume(a.values[:2], a.spacing), Volume(a.values[:2] + 1, a.spacing))["verdict"] == "比べられない"


def test_light_of_mri_is_matched():
    """値の意味が撮影ごとに変わる物は、倍と足しを合わせる。単位のある物は合わせない"""
    a, b = body(), body(seed=6)
    a.unit = b.unit = None
    b.values = b.values * 1.2 + 90
    got = compare(a, b, Rules())
    assert not got["changes"] and got["light"][0]["times"] == pytest.approx(1.2, abs=.02)


def test_folders_from_the_command(tmp_path, capsys):
    for name, v in (("前", body((14, 60, 70), (3, 1.3, 1.3))), ("今", body((14, 60, 70), (3, 1.3, 1.3), more=[((2, -8, -14), 6, 90)], seed=7))):
        (tmp_path / name).mkdir()
        for k, s in enumerate(np.rint(v.values).astype(np.int16)):
            dicom(tmp_path / name / f"{k:02d}.dcm", s, spacing=(1.3, 1.3), signed=True, position=3. * k)
    out = tmp_path / "答え"
    assert main(["compare", str(tmp_path / "前"), str(tmp_path / "今"), "-o", str(out)]) == 1
    said = capsys.readouterr().out
    assert "断面" in said and "mm³" in said and (out / "違う断面.png").exists()
    page = (out / "見る画面.html").read_text(encoding="utf-8")
    assert page.count('"ids"') >= 14 and "やわらかい所" in page
    assert main(["compare", str(tmp_path / "前"), str(tmp_path / "今"), "--leave", "x.png"]) == 2
