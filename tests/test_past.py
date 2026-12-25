"""過去の絵を全部使う：いつから・どんな進み方か、日ごとの値、途中だけのゴミ、揺れとの見分け"""
import cv2
import numpy as np
import pytest

from zreso import report as R
from zreso.cli import main
from zreso.compare import CompareError, compare as pair
from zreso.past import compare, shapes
from zreso.read import Picture

N, DAYS, SIGMA = 5, [0, 100, 160, 300, 400], 10.


def ground():
    r = np.random.default_rng(7)
    v = cv2.GaussianBlur(np.float32(r.normal(0, 1, (200, 200))), (0, 0), 20) * 4000 + 2000
    for _ in range(14):
        cv2.circle(v, tuple(int(q) for q in r.integers(10, 190, 2)), int(r.integers(3, 9)), float(r.uniform(1200, 2800)), -1, cv2.LINE_AA)
    return v


def disc(x, y, d):
    yy, xx = np.mgrid[:200, :200]
    return np.clip(d / 2 + .5 - np.hypot(xx - x, yy - y), 0, 1).astype(np.float32)


def series(add=lambda k: 0., seed=0, n=N, sway=0.):
    r, out = np.random.default_rng(seed), []
    y, x = np.mgrid[:200, :200].astype(np.float32)
    for k in range(n):
        s = ground() + add(k)
        if sway:
            dx = float(r.normal(0, sway)) * np.exp(-((x - 100) ** 2 + (y - 100) ** 2) / 2 / 45 ** 2)
            s = cv2.remap(np.float32(s), np.float32(x + dx), y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out.append(Picture(np.float32(s + cv2.GaussianBlur(r.normal(0, 1, s.shape), (0, 0), .7) * 2.4 * SIGMA), name=f"{k + 1}回目"))
    return out


def at(got, x, y):
    return [c for c in got["changes"] if abs(c["at"][0] - x) < 6 and abs(c["at"][1] - y) < 6]


def test_shapes_are_balanced():
    ways = shapes(np.float64(DAYS))
    assert [w.name for w in ways] == ["途中から"] * 3 + ["今だけ", "少しずつ"]
    assert all(abs(w.weight.sum()) < 1e-12 and abs(np.abs(w.weight).sum() - 2) < 1e-12 for w in ways)


@pytest.mark.parametrize("since", (1, 3, 4))
def test_tells_when_it_began(since):
    got = compare(series(lambda k: 60 * disc(120, 60, 9) * (k >= since)), DAYS)
    hit = at(got, 120, 60)
    assert len(got["changes"]) == 1 and len(hit) == 1
    w = hit[0]["when"]
    assert w["since"] == f"{since + 1}回目" and w["sure"] and w["shape"] == ("今だけ" if since == 4 else "途中から")
    course = np.float64(hit[0]["course"])
    assert (np.abs(course[:, 0] - 60 * (np.arange(N) >= since)) < 4 * course[:, 1] + 6).all()


def test_slow_growth_has_a_speed():
    got = compare(series(lambda k: DAYS[k] / 400 * 80 * disc(60, 140, 10)), DAYS)
    hit = at(got, 60, 140)
    assert len(hit) == 1 and hit[0]["when"]["shape"] == "少しずつ"
    v, e = hit[0]["when"]["speed"]
    assert abs(v - 80 / 400) < 4 * e + .02 and "／" not in R.say_past(got) and "進む速さ" in R.say_past(got) and "/ 日" in R.say_past(got)


def test_spreading_thing_has_an_area():
    size = 8 + 10 * np.float64(DAYS) / 400
    got = compare(series(lambda k: 120 * disc(160, 40, size[k])), DAYS)
    hit = [c for c in at(got, 160, 40) if "area" in c]
    assert len(hit) == 1
    a = np.float64(hit[0]["area"])
    assert (np.abs(a[:, 0] - np.pi * size ** 2 / 4) < 3 * a[:, 1] + .12 * np.pi * size ** 2 / 4).all()


def test_weaker_than_two_pictures_can_show():
    """二枚では言えない弱い変化が、五枚を合わせると言える"""
    one, many = 0, 0
    for seed in range(6):
        s = series(lambda k: 15 * disc(120, 60, 9) * (k >= 2), seed=seed)
        one, many = one + bool(at(pair(s[0], s[-1]), 120, 60)), many + bool(at(compare(s, DAYS), 120, 60))
    assert many >= 3 and many > one


def test_dirt_in_the_middle_is_not_todays_change():
    got = compare(series(lambda k: 200 * disc(120, 60, 9) * (k == 2)), DAYS)
    assert not got["changes"] and len(got["once"]) == 1 and got["once"][0]["time"] == "3回目"
    assert abs(got["once"][0]["at"][0] - 120) < 2 and "3回目" in R.say_past(got)


def test_nothing_changed_and_swaying_says_nothing():
    assert not compare(series(seed=3), DAYS)["changes"]
    assert not compare(series(seed=4, sway=1.), DAYS)["changes"]


def test_two_pictures_and_refusals():
    s = series(lambda k: 150 * disc(120, 60, 9) * (k >= 1), n=2)
    got = compare(s)
    assert len(got["changes"]) == 1 and not got["dated"]
    with pytest.raises(CompareError):
        compare(s[:1])
    with pytest.raises(CompareError):
        compare(s, [5, 5])
    with pytest.raises(CompareError):
        compare(s, [1, 2, 3])


def test_from_the_command(tmp_path, capsys):
    for k, p in enumerate(series(lambda k: 90 * disc(120, 60, 9) * (k >= 2), n=4)):
        cv2.imencode(".png", np.uint16(np.clip(p.stored, 0, 65535)))[1].tofile(tmp_path / f"{k}.png")
    names = [str(tmp_path / f"{k}.png") for k in range(4)]
    assert main(["past", *names, "--when", "2024-01-05", "2024-03-01", "2024-07-01", "2025-01-10", "-o", str(tmp_path / "out")]) == 1
    said = capsys.readouterr().out
    assert "3 枚目（2.png）から" in said and "371 日目" in said
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"経年変化の結果データ.json", "位置番号の図.png", "変化した所.png", "経年変化の図.png", "結果を見る.html"}
    hide = np.zeros((*series(n=1)[0].stored.shape[:2],), np.uint8)
    hide[45:76, 105:136] = 255                               # 比べない範囲に入れた物は、知らせない
    cv2.imencode(".png", hide)[1].tofile(tmp_path / "隠す.png")
    assert main(["past", *names, "--leave", str(tmp_path / "隠す.png")]) == 0
    assert main(["past", *names, "--when", "きのう", "きょう", "あす", "あさって"]) == 2


def test_ripples_from_resampling_are_not_changes_but_a_spot_on_the_line_is():
    """細い線は、重ねるたびに 1 画素ごとのさざ波が出る。何枚まとめても消えないが、変化ではない。線の上の点は、変化"""
    def drawn(k, spot):
        v = np.full((200, 200), 200., np.float32)
        cv2.rectangle(v, (40, 50), (160, 150), 30., 2)
        v += 25 * disc(100, 50, 9) * (spot and k >= 2)
        r = np.random.default_rng(k)
        go = np.float32([[1, 0, [.5, .1, 0, .35, 0][k]], [0, 1, [0, .45, .1, .5, 0][k]]])
        return Picture(np.float32(cv2.warpAffine(v, go, (200, 200), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) + r.normal(0, 1, v.shape)))
    away = lambda c: max(0, max(40 - c["at"][0], c["at"][0] - 160, 50 - c["at"][1], c["at"][1] - 150)) or min(abs(c["at"][0] - 40), abs(c["at"][0] - 160), abs(c["at"][1] - 50), abs(c["at"][1] - 150))    # 線からの遠さ。平らな所の偶然は、ここでは見ない
    assert not [c for c in compare([drawn(k, False) for k in range(5)], DAYS)["changes"] if away(c) < 8]
    got = compare([drawn(k, True) for k in range(5)], DAYS)
    assert at(got, 100, 50) and len([c for c in got["changes"] if away(c) < 8]) == 1
