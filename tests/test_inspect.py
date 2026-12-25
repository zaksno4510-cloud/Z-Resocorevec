"""良品の範囲で見る検査：振り切れた空気のある板（鋳物に似せた物）・一本ずつ違う帯（溶接に似せた物）・線の強さ・透かして見た球の大きさ"""
import cv2
import numpy as np
import pytest

from make import plate, strip
from zreso import normal, shapes, size
from zreso.cli import main, rules
from zreso.compare import compare
from zreso.ends import bounded
from zreso.places import OUTSIDE
from zreso.read import Picture
from zreso.draw import changes_picture, colour_picture
from zreso.report import say_changes


def xray(v, name="x"):
    return Picture(v, limits=(0, 65535), name=str(name))


def near(rows, x, y, far=8):
    return [c for c in rows if np.hypot(c["at"][0] - x, c["at"][1] - y) < far]


@pytest.fixture(scope="module")
def plates():
    return normal.build([xray(plate(s), s) for s in range(6)])


@pytest.fixture(scope="module")
def strips():
    return normal.build([Picture(strip(s), name=str(s)) for s in range(6)], people=True)


def test_the_blown_air_around_is_not_a_change(plates):
    """まわりの空気は振り切れている。線の量が違っても空気の値は同じままなので、明るさ合わせに入れると、板の全体が違って見える"""
    assert 0 < np.abs(plates.ends).min(-1).max() <= 1 and plates.ends.dtype.kind == "f"      # 何割の良品で振り切れていたか
    wrong = 0
    for s in (50, 51, 52):
        got = compare(plates, xray(plate(s)))
        wrong += len(got["changes"])
        assert np.median(np.abs(got["_"]["diff"][60:85, 105:200])) < 400                       # 雑音は 250
    assert wrong <= 1


def test_blown_values_only_say_at_least():
    r = np.tile(np.float32([5, -5]), (20, 10))
    left, none = np.zeros((20, 20), np.float32), np.zeros((20, 20), np.int8)
    left[:, :10] = 1
    got = bounded(r, left, none)                                                              # 基準の左半分が、上に振り切れている：暗い時だけが違い
    assert got[:, :10].max() == 0 and got[:, :10].min() == -5 and (got[:, 10:] == r[:, 10:]).all()
    got = bounded(r, none.astype(np.float32), np.int8(left))                                  # 今の左半分が、上に振り切れている：明るい時だけが違い
    assert got[:, :10].max() == 5 and got[:, :10].min() == 0 and (got[:, 10:] == r[:, 10:]).all()
    dots = np.float32(np.random.default_rng(1).random((20, 20)) < .2)                          # 雑音が、ところどころ端に付いただけの所は、そのまま。片方の向きだけを消すと、平均がかたよって違いに見える
    assert (bounded(r, dots, none) == r).all()


def test_a_bubble_in_a_plate_and_its_size(plates):
    got = compare(plates, xray(plate(54, (180, 60, 5, .8))), rules("xray"))
    row = near(got["changes"], 180, 60)[0]
    assert row["no"] == 1 and row["difference"] > 0
    area, error = row["size"]["area"]
    assert abs(area - np.pi * 25) < 2.5 * error + 3


@pytest.mark.parametrize("ball", (True, False))
def test_area_of_a_ball_and_of_a_flat_hole_seen_through(ball):
    r, fine, n, rng = 7., 6, 60, np.random.default_rng(5)
    y, x = np.mgrid[:n * fine, :n * fine]
    q = 1 - (((x + .5) / fine - 30.7) ** 2 + ((y + .5) / fine - 30.2) ** 2) / r ** 2
    m = np.sqrt(np.clip(q, 0, None)) if ball else (q > 0).astype(float)
    m = cv2.GaussianBlur(m, (0, 0), 1.2 * fine).reshape(n, fine, n, fine).mean((1, 3))
    d = 14 * m + rng.normal(0, 1, m.shape)
    link = np.zeros((9, 9))
    link[4, 4] = 1
    got = size.lump(d, cv2.GaussianBlur(d, (0, 0), 1.) > 5, size.Noise(np.ones(d.shape), link), np.ones(d.shape, bool), (1.2, .1), None, True)
    area, error = got["area"]
    assert abs(area / (np.pi * r * r) - 1) < .06 and error < .2 * area


def test_lines_are_compared_direction_by_direction():
    """正常な絵にも、横へ走る強い線がある（少しずつ場所が違う）。それを横切る弱い線は隠れず、同じ向きの線は知らせない"""
    y, x = np.mgrid[:150, :150].astype(float)

    def one(seed, more=0.):
        r = np.random.default_rng([3, seed])
        return (14 * np.exp(-((y - 75 - r.normal(0, 1.5) - 1.5 * np.sin(x / 30 + r.uniform(0, 6))) / 1.6) ** 2 / 2) + more + r.normal(0, 2, x.shape)).astype(np.float32)
    goods, off = np.stack([one(s) for s in range(8)]), np.zeros(x.shape, bool)
    crack = 6 * np.exp(-((x - 60) / 1.4) ** 2 / 2) * (np.abs(y - 78) < 16)
    rows, _ = shapes.beyond(one(50, crack), goods, off, ("線",))
    top = rows[0]
    assert top["strength"] >= 1 and top["shape"] == "線" and top["side"] == "高い" and abs(top["at"][0] - 60) < 4 and abs(top["at"][1] - 78) < 18
    assert sum(q["strength"] >= 1 for s in range(51, 55) for q in shapes.beyond(one(s), goods, off, ("線",))[0]) <= 3        # 1 枚に .5 か所までの決まり


def test_a_crack_in_one_of_a_kind_weld(strips):
    """溶接は一本ずつ違う。帯にそった場所には意味が無い"""
    assert strips.loose and strips.gaps is None                                                # 左右差は覚えない
    clean = [compare(strips, Picture(strip(s))) for s in (50, 51, 52)]
    assert sum(len(g["changes"]) for g in clean) <= 1
    assert all(abs(g["place"]["shift"][0]) < 3 for g in clean)                                 # 帯にそって動かさない
    p = Picture(strip(53, (200, 100, 60, 20, 40)))
    got = compare(strips, p)
    row = got["changes"][0]
    assert row["kind"] == OUTSIDE and row["form"] == {"kind": "線", "side": "高い"} and near([row], 200, 100)
    assert 48 < row["size"]["length"][0] < 72
    assert "範囲の外" in say_changes(got) and "値が高い、細長い所" in say_changes(got)
    assert changes_picture(got, p).shape[0] == colour_picture(got, p).shape[0] == 180


def test_a_crack_across_the_whole_weld_and_beside_it(strips):
    for s, crack in ((54, (120, 90, 50, 90, 40)), (55, (250, 70, 80, 3, 30))):
        got = compare(strips, Picture(strip(s, crack)))
        x, y, long, way, _ = crack
        rows = [c for c in got["changes"] if c["box"][0] - 6 < x < c["box"][0] + c["box"][2] + 6 and c["box"][1] - 8 < y < c["box"][1] + c["box"][3] + 8]
        assert rows and {c["kind"] for c in got["changes"]} == {OUTSIDE}, crack


def test_welds_from_the_command(tmp_path, capsys):
    for s in range(4):
        np.save(tmp_path / f"良品{s}.npy", strip(s))
    np.save(tmp_path / "今.npy", strip(53, (200, 100, 60, 20, 40)))
    assert main(["normal", *(str(tmp_path / f"良品{s}.npy") for s in range(4)), "--people", "-o", str(tmp_path / "良品.npz")]) == 0
    assert main(["compare", str(tmp_path / "良品.npz"), str(tmp_path / "今.npy"), "--field", "xray", "-o", str(tmp_path / "答え")]) == 1
    assert "範囲の外" in capsys.readouterr().out
    assert "範囲の外" in (tmp_path / "答え" / "結果を見る.html").read_text(encoding="utf-8")
