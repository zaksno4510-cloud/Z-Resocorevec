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


SPOTS = {"新しい": (-6, 4, -34), "太った": (8, -6, 32), "同じ": (-14, 12, 30)}      # 肺の中の場所（奥, たて, よこ。前の立体での mm）


def chest(deep=0., spots=(), seed=1, sd=18., shape=(56, 84, 100), gap=1.5):
    """肺・血管・横隔膜。deep：呼吸で横隔膜のそばが動いた量（mm）。spots：(前の場所, 直径 mm, 差)。固い物なので、肺が伸び縮みしても形は変わらない。
    戻り値（立体, 今の場所 → 前の場所）"""
    P = np.stack(np.meshgrid(*((np.arange(n) - (n - 1) / 2) * gap for n in shape), indexing="ij"))
    soft = lambda d, w=.6: 1 / (1 + np.exp(np.clip(d / w, -40, 40)))                                  # noqa: E731

    def back(p):
        go = soft(-(p[0] - 4) / 14, 1.)
        return p + np.stack([deep * go, -.3 * deep * go, 0 * go])
    q = back(P)
    z, y, x = q
    air = np.maximum(*(soft((np.sqrt(((z + 4) / 50) ** 2 + (y / 44) ** 2 + ((x - s * 34) / 28) ** 2) - 1) * 28) for s in (-1, 1))) * soft(z - 30 + (y / 20) ** 2)
    v = -1000 + 1040 * soft((np.sqrt((y / 58) ** 2 + (x / 70) ** 2) - 1) * 58) - 860 * air
    rng = np.random.default_rng(5)
    for _ in range(44):                                       # 血管
        a, way = np.float64([rng.uniform(-40, 28), rng.uniform(-30, 30), rng.choice([-1, 1]) * 34 + rng.uniform(-20, 20)]), rng.normal(0, 1, 3)
        way /= np.linalg.norm(way)
        o = q - a[:, None, None, None]
        t = np.tensordot(way, o, (0, 0))
        v += 800 * air * soft(np.sqrt(np.maximum((o ** 2).sum(0) - t ** 2, 0)) - rng.uniform(.8, 2.2)) * soft(np.abs(t) - rng.uniform(12, 30), 1.5)
    for at, size, h in spots:
        to = np.float64(at)
        for _ in range(50):
            to = to - .8 * (back(to[:, None])[:, 0] - at)
        v += h * soft(np.sqrt(((P - to[:, None, None, None]) ** 2).sum(0)) - size / 2, .4)
    n = ndimage.gaussian_filter(np.random.default_rng(seed).normal(0, 1, shape), (0, .7, .7))
    v = ndimage.gaussian_filter(v, (0, .7, .7)) + n * sd / n.std()
    return Volume(np.rint(v).astype(np.float32), (gap,) * 3, "HU"), back


def test_breath_is_undone_and_told():
    """呼吸で動いただけの胸に、違いは無い。直した量を答えに書き、どこがどこへ動いたかも合っている。動いていない胸は、直さない"""
    a, (b, back) = chest()[0], chest(6., seed=2)
    got = compare(a, b)
    assert not got["changes"] and 3 < got["place"]["flex_mm"] < 7                              # 全体のずれは、先に別に直しているので、6.2 より小さい
    P = np.stack(np.meshgrid(np.linspace(-30, 24, 7), np.linspace(-24, 24, 7), np.linspace(-50, 50, 9), indexing="ij"))
    off = np.sqrt(((got["_"]["where"](P) - back(P)) ** 2).sum(0))
    assert np.median(off) < .25 and np.quantile(off, .95) < .8                             # 直さなければ 中央 1.9・95% 6.2
    assert compare(a, b, Rules(bend=False))["changes"]
    still = compare(a, chest(seed=3)[0])
    assert not still["changes"] and "flex_mm" not in still["place"]


def test_volume_of_new_and_grown_things():
    """呼吸で押されながら大きくなった物の体積が、± つきで合う。大きさの変わらない物は、押されて動いても、違いと言わない"""
    ball = lambda d: np.pi / 6 * (d ** 3 + d * (np.pi * .4 * 2) ** 2)                       # ぼけた縁も数えた体積（mm³）    # noqa: E731
    a = chest(spots=[(SPOTS["太った"], 7, 420), (SPOTS["同じ"], 10, 420)])[0]
    b = chest(5., [(SPOTS["新しい"], 8, 420), (SPOTS["太った"], 10, 420), (SPOTS["同じ"], 10, 420)], seed=2)[0]
    got = compare(a, b)
    assert len(got["changes"]) == 2
    new, grown = sorted((c["volume"] for c in got["changes"]), key=lambda v: v["was"][0])
    assert new["was"][0] == 0 and abs(new["now"][0] - ball(8)) < min(3 * new["now"][1], .15 * ball(8))
    want = ball(10) - ball(7)
    assert abs(grown["change"][0] - want) < min(3 * grown["change"][1], .15 * ball(10)) and abs(grown["was"][0] - ball(7)) < .25 * ball(7)


def test_thing_that_was_only_pushed():
    """前も今も同じ体積で、少し動いただけの物は、違いに数えず、わけを書く"""
    from zreso.solid import _pushed
    v = lambda **k: {"volume": {"now": [1000., 40.], "was": [990., 40.], "change": [10., 25.], "moved": .4} | k}        # noqa: E731
    assert _pushed(v()) and not _pushed(v(change=[90., 25.])) and not _pushed(v(change=[10., 120.])) and not _pushed(v(moved=6.)) and not _pushed({"volume": {"why": "測っていない"}})


def test_blur_of_a_solid():
    """ぼけは、縁の向きごとに分けて測る（断面が厚い立体では、奥とよこで違う）"""
    from zreso.bulk import blur3
    fine = np.zeros((90, 90, 90), np.float32)
    z, y, x = np.mgrid[:90, :90, :90] - 44.5
    fine[((y / 30) ** 2 + (x / 38) ** 2 < 1) & (np.abs(z + .15 * y) < 30)] = 900
    fine[(z - 2) ** 2 + (y + 4) ** 2 + (x - 9) ** 2 < 13 ** 2] = 200
    for gap, blur in (((1., 1., 1.), (1.1, 1.1, 1.1)), ((3., 1., 1.), (1.6, 1.2, 1.2))):
        v = ndimage.gaussian_filter(fine, blur)[int(gap[0] // 2)::int(gap[0])]
        v = v + np.random.default_rng(1).normal(0, 10, v.shape).astype(np.float32)
        got, vague = blur3(v, np.ones(v.shape, bool), 10., gap)
        assert np.abs(got / blur - 1).max() < .12 and vague < .2             # 体積の当てはめは、ぼけに .12 のあいまいさを見込んでいる


def test_folders_from_the_command(tmp_path, capsys):
    for name, v in (("前", body((14, 60, 70), (3, 1.3, 1.3))), ("今", body((14, 60, 70), (3, 1.3, 1.3), more=[((2, -8, -14), 6, 90)], seed=7))):
        (tmp_path / name).mkdir()
        for k, s in enumerate(np.rint(v.values).astype(np.int16)):
            dicom(tmp_path / name / f"{k:02d}.dcm", s, spacing=(1.3, 1.3), signed=True, position=3. * k)
    out = tmp_path / "答え"
    assert main(["compare", str(tmp_path / "前"), str(tmp_path / "今"), "-o", str(out)]) == 1
    said = capsys.readouterr().out
    assert "断面" in said and "mm³" in said and (out / "違う断面.png").exists()
    page = (out / "結果を見る.html").read_text(encoding="utf-8")
    assert page.count('"ids"') >= 14 and "やわらかい所" in page
    assert main(["compare", str(tmp_path / "前"), str(tmp_path / "今"), "--leave", "x.png"]) == 2
