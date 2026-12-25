"""物の並び：縦横・一列・円の読み取り、無い場所、外れた物"""
import numpy as np

from zreso.order import find


def grid(nx=6, ny=4, step=40., turn=.05, seed=0, shake=.3):
    r = np.random.default_rng(seed)
    q = np.array([(i, j) for j in range(ny) for i in range(nx)], float) * step
    c, s = np.cos(turn), np.sin(turn)
    return q @ np.array([[c, s], [-s, c]]) + (60, 50) + r.normal(0, shake, q.shape)


def test_a_missing_one_and_a_shifted_one_in_a_grid():
    at = grid()
    hole = at[9].copy()
    left = np.delete(at, 9, 0)
    left[3] += (6, -4)
    got = find(left, (300, 400), 10)
    assert got.how == "縦横" and abs(got.pitch - 40) < 1.5 and len(got.gone) == 1 and np.hypot(*(got.gone[0] - hole)) < 2
    off = np.hypot(*(left - got.want).T)
    assert off.argmax() == 3 and off[3] > 5 and np.sort(off)[-2] < 2


def test_a_row_and_a_ring():
    row = grid(9, 1, 30.)
    got = find(np.delete(row, 4, 0), (120, 400), 8)
    assert got.how == "一列" and len(got.gone) == 1 and np.hypot(*(got.gone[0] - row[4])) < 2
    a = np.arange(12) * np.pi / 6 + .2
    ring = np.stack([150 + 80 * np.cos(a), 140 + 80 * np.sin(a)], 1)
    got = find(np.delete(ring, 5, 0), (300, 300), 8)
    assert got.how == "円" and len(got.gone) == 1 and np.hypot(*(got.gone[0] - ring[5])) < 2


def test_scattered_things_have_no_order():
    r = np.random.default_rng(3)
    at = []
    while len(at) < 18:
        q = r.uniform(20, 380, 2)
        if all(np.hypot(*(q - p)) > 45 for p in at):
            at.append(q)
    assert find(at, (400, 400), 10) is None and find(at[:3], (400, 400), 10) is None


def test_a_place_cut_by_the_edge_is_not_called_missing():
    at = grid(6, 4, 40., 0.) - (45, 0)                        # 左の列は、絵の端で切れている
    got = find(at[at[:, 0] > 20], (300, 400), 18)
    assert got.how == "縦横" and not got.gone
