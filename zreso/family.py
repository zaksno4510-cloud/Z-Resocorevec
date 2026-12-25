"""同じ形の物が並んだ絵から、仲間を探して重ねる。

  切り出す  縁が一周はっきりした所のうち、大きさ・細長さ・詰まり方・濃さのそろった物を集める。合わせた広さが一番大きい組を、仲間とする
  重ねる    仲間どうしを、位置（と、向きがばらばらなら回り）と、ゆるい明るさの傾きだけ合わせて重ねる。大きさは合わせない（大きさの違いも、見つけたい違いだから）
  足す      切り出しで落ちた仲間（欠けた物・となりとくっついた物・地とまぎれた物）を、形の似かたで探して足す
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from . import tree as TR
from .base import prepare
from .kit import grow
from .read import Picture

FEW = 4                      # 仲間がこれより少なければ、どれが普通か決まらない
SMALL = 100                  # px：縮めた絵で、これより小さい物は、中の違いを比べられない
LOOK = 640                   # px：切り出しは、長い辺をこの大きさに縮めて行う
ROOM = .12                   # 物の外も、直径のこの割合だけ見る（はみ出し・まわりの汚れ）
ALIKE = dict(px=.35, long=.3, full=.15, tone=.35)            # 仲間と認める違い：大きさ（対数）・細長さ（対数）・詰まり方・濃さ（まわりとの差に対する割合）
ODD_SIZE = 1.8               # 大きさ（広さの対数）がこれだけ違っても、ほかがそろっていれば「仲間なのに大きさが違う物」
TURNED = .93                 # 回した時の合わなさ（2 乗）が、半分より多い仲間で、回さない時のこれより小さければ、向きがばらばらの仲間
HEADS = 12                   # 向きをそろえる時、手本の候補にする仲間の数
MATCH = .6                   # 仲間の真ん中の絵との似かたが、これより高い所は、切り出しで落ちた仲間
TINY = 36                    # px：形で探す時の、物の直径
WAYS = 24                    # 向きがばらばらの時に試す向きの数
SURELY = .8                  # 仲間の半分より多くが、真ん中の絵とこれより似ていなければ、同じ形の物とは言わない


@dataclass
class Family:
    at: np.ndarray           # (数, 2) 真ん中 [右, 下]
    turn: np.ndarray         # (数,) 向き（ラジアン）
    r: int                   # 写し取る範囲の半径
    mask: np.ndarray         # 見る範囲（半径 r の正方形の中。物と、そのまわり少し）
    core: np.ndarray         # 物そのものの形
    goal: np.ndarray         # 仲間の真ん中の絵（明るさをそろえた物）
    marks: np.ndarray        # 物ごとの番号（絵の大きさ。1 から）
    gain: np.ndarray         # (数, 色) その場所の明るさ
    shade: np.ndarray        # (数, 6, 色) 物の中の、ゆるい明るさの傾き（curve の係数）
    agree: np.ndarray        # (数,) 仲間の真ん中の絵との似かた
    free: bool               # 向きがばらばらか
    rest: list               # 形は似ているのに仲間に入らなかった物：(右, 下, 仲間の何倍の大きさか)

    def light(self, i, x, y) -> np.ndarray:
        """物 i の、真ん中から（まっすぐにした向きで）x, y の所の明るさ（色ごと）"""
        return np.float32(self.gain[i] * (1 + curve(x, y, self.r) @ self.shade[i]))


def square(r) -> tuple[np.ndarray, np.ndarray]:
    """真ん中を 0 とした、半径 r の正方形の (右, 下)"""
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    return x, y


def curve(x, y, r) -> np.ndarray:
    """ゆるい明るさの形：全体・傾き・丸み"""
    x, y = np.float64(x) / r, np.float64(y) / r
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)


def spots(at, turn, r) -> tuple[np.ndarray, np.ndarray]:
    """真ん中 at・向き turn の物をまっすぐにした正方形の画素が、絵の中のどこか"""
    x, y = square(r)
    k, q = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    return np.float32(at[0]) + k * x - q * y, np.float32(at[1]) + q * x + k * y


def patch(v, at, turn, r) -> np.ndarray:
    """真ん中 at・向き turn の物を、まっすぐにして写し取る（高さ, 幅, 色）。絵の外は NaN"""
    x, y = spots(at, turn, r)
    return cv2.remap(v, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 4).reshape(2 * r + 1, 2 * r + 1, -1)


def find(p: Picture) -> Family | None:
    """絵の中の仲間。並んでいる物が無ければ None"""
    v, miss = prepare(p)
    v = np.where(miss[..., None], np.nanmedian(np.where(miss[..., None], np.nan, v), (0, 1)), v).astype(np.float32)
    k = min(1., LOOK / max(v.shape[:2]))
    small = v if k == 1 else cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).reshape(int(round(v.shape[0] * k)), int(round(v.shape[1] * k)), -1)
    use = np.ones(small.shape[:2], bool) if not miss.any() else cv2.resize(np.uint8(miss), small.shape[1::-1], interpolation=cv2.INTER_AREA) == 0
    many, rest = _group(small, use)
    if not many:
        return None
    marks = np.zeros(v.shape[:2], np.int32)
    for i, g in enumerate(many, 1):
        marks[(cv2.resize(np.uint8(g["m"]) * 255, v.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 127) if k < 1 else g["m"]] = i
    home = lambda g: ((g["at"][0] + .5) / k - .5, (g["at"][1] + .5) / k - .5)                                          # noqa: E731
    at = np.float64([home(g) for g in many])
    far = [np.hypot(*(np.argwhere(marks == i + 1)[:, ::-1] - at[i]).T).max() for i in range(len(many))]
    r = int(np.ceil(np.median(far) * (1 + 2 * ROOM) + 4))
    got = _lay(v, marks, at, r)
    if np.median(got["agree"]) < SURELY:
        return None
    x, y, turn = _missed(v, got, miss)
    if len(x):
        for one in zip(x, y, turn):
            on = back(got["core"], one[:2], one[2], v.shape[:2])
            marks[on & (marks == 0)] = marks.max() + 1
        got = _lay(v, marks, np.vstack([got["at"], np.stack([x, y], 1)]), r, np.concatenate([got["turn"], turn]), got["free"])
    usual, (h, w) = float(np.median([g["px"] for g in many])), marks.shape
    odd: list = []
    for x, y, s in sorted(((*home(g), float(np.sqrt(g["px"] / usual))) for g in rest), key=lambda q: abs(np.log(q[2]))):
        if not marks[min(max(int(round(y)), 0), h - 1), min(max(int(round(x)), 0), w - 1)] and all(np.hypot(x - a, y - b) > .5 * r for a, b, _ in odd):             # あとから形で見つけた物は、もう仲間。縁と、その内側の縁は、同じ物
            odd.append((x, y, s))
    return Family(r=r, marks=marks, rest=odd, **got)


# ---- 切り出す

def _planes(v) -> list:
    """切り出しに使う面：明るさと、色あいが一番違う向き"""
    if v.shape[2] == 1:
        return [v[..., 0]]
    grey = v.mean(-1)
    c = (v - grey[..., None]).reshape(-1, v.shape[2])
    w, U = np.linalg.eigh(np.cov(c[:: max(1, len(c) // 20000)].T))
    span = float(np.ptp(np.percentile(grey, (1, 99))))
    return [grey] + ([(c @ U[:, -1]).reshape(grey.shape).astype(np.float32)] if np.sqrt(w[-1]) > .02 * span + 1e-9 else [])


def _traits(g, q) -> bool:
    """細長さ・詰まり方・濃さを書き足す。絵の端で切れている物は False"""
    ys, xs = np.nonzero(g["m"])
    h, w = q.shape
    if ys.min() <= 1 or xs.min() <= 1 or ys.max() >= h - 2 or xs.max() >= w - 2:
        return False
    box = np.s_[max(0, ys.min() - 5):ys.max() + 6, max(0, xs.min() - 5):xs.max() + 6]
    m = np.uint8(g["m"][box])
    a, b = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([ys, xs]))), 0) + 1 / 12)
    line = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    ring = (cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0) & (m == 0)
    tone, out = float(np.median(q[box][m > 0])), float(np.median(q[box][ring]))
    g.update(long=float(b / a), full=float(len(ys) / max(cv2.contourArea(cv2.convexHull(line)), 1.)), at=(float(xs.mean()), float(ys.mean())), tone=tone, step=abs(tone - out))
    return True


def _group(v, use) -> tuple[list, list]:
    """(並んでいる物の組, 似ているのに仲間に入らなかった物)。面ごとに切り出し、そろった物を集めて、合わせた広さ × (1 − 2/数) が一番の組"""
    over = lambda a, b: (a["m"][b["box"]] & b["m"][b["box"]]).any()                                                    # noqa: E731
    near = lambda a, b, px, more=1.: a["sign"] == b["sign"] and abs(np.log(b["px"] / a["px"])) < px and abs(np.log(b["long"] / a["long"])) < more * ALIKE["long"] \
        and abs(b["full"] - a["full"]) < more * ALIKE["full"] and abs(b["tone"] - a["tone"]) < ALIKE["tone"] * a["step"]                 # noqa: E731
    best, top, seen = [], 0., []
    for q in _planes(v):
        found = [g for g in TR.find(q, use) if g["px"] >= SMALL and _traits(g, q)]
        for a in found:
            many = []
            for b in found:
                if near(a, b, ALIKE["px"]) and not any(over(c, b) for c in many):
                    many.append(b)
            if len(many) >= FEW and (s := sum(b["px"] for b in many) * (1 - 2 / len(many))) > top:
                best, top, seen = many, s, found
    if not best:
        return [], []
    usual = {"sign": best[0]["sign"], **{k: float(np.median([b[k] for b in best])) for k in ("px", "long", "full", "tone", "step")}}
    return best, [g for g in seen if near(usual, g, ODD_SIZE, 2.) and not any(over(b, g) for b in best)]


# ---- 重ねる

def rays(p, r) -> np.ndarray:
    """極座標を、向きの周波数にした物：（半径, 91, 色）。半径の平方根で重みをかける"""
    t, s = 2 * np.pi * np.arange(180) / 180, np.arange(1, r + 1)
    out = cv2.remap(np.nan_to_num(p).astype(np.float32), np.float32(r + np.outer(s, np.cos(t))), np.float32(r + np.outer(s, np.sin(t))), cv2.INTER_LINEAR).reshape(len(s), 180, -1)
    out = (out - out.mean((0, 1))) * np.sqrt(s)[:, None, None]
    return np.fft.rfft(out / np.sqrt((out ** 2).sum() + 1e-12), axis=1)


def spin(a, b) -> tuple[float, float]:
    """b を何ラジアン回すと a に合うか：(回り, 合わせた時の似かた)。a・b は rays の答え"""
    c = np.fft.irfft((a * np.conj(b)).sum((0, 2)), 180)
    k = int(c.argmax())
    l, m, n = c[k - 1], c[k], c[(k + 1) % 180]
    return 2 * np.pi * (k + .5 * (l - n) / (l - 2 * m + n - 1e-12)) / 180, float(m)


def settle(v, at, turn, goal, w, r, free) -> tuple[np.ndarray, float]:
    """仲間の真ん中の絵 goal に、位置（と回り）を細かく合わせる：(真ん中, 向き)。w は見る範囲"""
    x, y = (np.float64(q) for q in square(r))
    gx, gy = (np.stack([cv2.Sobel(np.float32(goal[..., c]), cv2.CV_32F, *o, scale=1 / 8) for c in range(goal.shape[2])], -1).astype(np.float64) for o in ((1, 0), (0, 1)))
    J = [gx, gy] + ([-y[..., None] * gx + x[..., None] * gy] if free else [])
    J = np.stack([q[w].reshape(-1) for q in J], 1)
    at, turn = np.float64(at), float(turn)
    for _ in range(10):
        e = np.nan_to_num(patch(v, at, turn, r) - goal)[w].reshape(-1)
        s = 1.4826 * np.median(np.abs(e)) + 1e-9
        u = 1 / (1 + (e / (3 * s)) ** 2) ** 2
        d = np.linalg.lstsq((J * u[:, None]).T @ J + 1e-9 * np.eye(J.shape[1]), (J * u[:, None]).T @ e, rcond=None)[0]
        k, q = np.cos(turn), np.sin(turn)                     # 写した絵(x) ≒ goal(x + d) なので、真ん中を d だけ戻す
        at = at - [k * d[0] - q * d[1], q * d[0] + k * d[1]]
        turn = turn - (d[2] if free else 0.)
        if np.abs(d[:2]).max() < .01:
            break
    return at, turn


def _even(at, tones, shape) -> np.ndarray:
    """場所ごとの明るさ（色ごと）：物の中とまわりの濃さを、ゆるい面で当てはめる。一つだけ濃さの違う物には引かれない"""
    n, h, w = len(at), *shape
    x, y = (at[:, 0] / w - .5) * 2, (at[:, 1] / h - .5) * 2
    T = np.stack([x, y] + ([x * x, x * y, y * y] if n >= 9 else []), 1)
    out = np.ones((n, tones[0].shape[1]))
    for c in range(out.shape[1]):
        A, b = [], []
        for k, t in enumerate(tones):
            q = t[:, c]
            if (q > 0).all() and np.abs(np.log(q / np.median(q))).max() <= 1.5:
                A.append(np.hstack([T, np.eye(len(tones))[k][None].repeat(n, 0)]))
                b.append(np.log(q))
        if A:
            co = steady(np.vstack(A), np.concatenate(b), np.diag([1e-3 * n * len(b)] * T.shape[1] + [1e-9] * len(tones)), 1e-4)
            out[:, c] = np.exp(T @ co[:T.shape[1]])
    return out


def steady(A, b, soft, least=1e-9) -> np.ndarray:
    """外れた物に引かれない、最小二乗の当てはめ"""
    W = np.ones(len(b))
    for _ in range(30):
        co = np.linalg.solve((A * W[:, None]).T @ A + soft, (A * W[:, None]).T @ b)
        e = b - A @ co
        s = 1.4826 * np.median(np.abs(e)) + least
        W, old = 1 / (1 + (e / (2 * s)) ** 2) ** 2, W
        if np.abs(W - old).max() < .02:
            break
    return co


def shading(q, goal, w, r) -> np.ndarray:
    """物の中のゆるい明るさの違い（6, 色）：q ≒ goal × (1 + curve @ 係数)。違う所（傷）には引かれない"""
    ys, xs = np.nonzero(w)
    k = max(1, len(ys) // 4000)
    ys, xs = ys[::k], xs[::k]
    T, out = curve(xs - r, ys - r, r), np.zeros((6, goal.shape[-1]))
    for c in range(goal.shape[-1]):
        g, v = goal[ys, xs, c], q[ys, xs, c]
        A, b = (T * g[:, None])[np.isfinite(v)], (v - g)[np.isfinite(v)]
        if len(b) > 60:
            out[:, c] = steady(A, b, 1e-3 * np.diag((A ** 2).sum(0)) + 1e-12 * np.eye(6))
    return out


def middle(S) -> np.ndarray:
    """仲間の真ん中の絵。どの仲間にも写っていない所は 0"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nan_to_num(np.nanmedian(S, 0)).astype(np.float32)


def _lay(v, marks, at, r, turn=None, free=None) -> dict:
    """仲間を重ねる。turn・free が分かっていれば、向きは探し直さない"""
    n, scale = len(at), float(np.std(v)) + 1e-12
    inside, x, y = [marks == i + 1 for i in range(n)], *square(r)
    rings = [(cv2.dilate(np.uint8(m), np.ones((9, 9), np.uint8)) > 0) & (marks == 0) for m in inside]
    tone = lambda many: np.stack([np.median(v[m], 0) if m.any() else np.zeros(v.shape[2]) for m in many])              # noqa: E731
    out = tone(rings)
    gain = _even(at, [out, tone(inside)], v.shape[:2])
    bare, out, disc = [v / np.float32(g * scale) for g in gain] if n * v.size < 2e8 else _Lazy(v, gain * scale), out / gain / scale, np.hypot(x, y) <= r

    def solo(i, xy):
        """物だけの極座標。回りは、物だけを見て決める。まわりの物（台の縁など）まで入れると、そちらの向きにそろってしまう"""
        mine = cv2.dilate(np.uint8(patch(np.float32(inside[i]), at[i], 0., r)[..., 0] > .5), np.ones((7, 7), np.uint8)) > 0
        return rays(np.where((mine & disc)[..., None], patch(bare[i], xy, 0., r) - out[i], 0), r)

    def lay(spun, start, look=False):
        """仲間の真ん中の絵に、一つずつ合わせる。look：全部の向きから選び直す"""
        here, turn = np.float64(at), np.float64(start)
        for k in range(3):
            goal = middle(np.stack([patch(bare[i], here[i], turn[i], r) for i in range(n)]))
            if look and k:                                    # 初めは頭の一つに合わせただけなので、真ん中の絵に合わせて選び直す
                aim = rays(np.where(w[..., None], goal - np.median(out, 0), 0), r)
                turn = np.array([-spin(aim, solo(i, here[i]))[0] for i in range(n)])
            core = np.mean([np.nan_to_num(patch(np.float32(inside[i]), here[i], turn[i], r)[..., 0]) for i in range(n)], 0) > .5
            wide = max(3, int(round(2 * np.sqrt(core.sum() / np.pi) * ROOM)))
            w = grow(core, wide) & disc
            for i in range(n):
                here[i], turn[i] = settle(bare[i], here[i], turn[i], goal, w, r, spun)
        S, shade = np.stack([patch(bare[i], here[i], turn[i], r) for i in range(n)]), np.zeros((n, 6, v.shape[2]))
        if (gain != 1).any():                                 # 値に負の数がある絵（CT など）では、明るさの倍は使わない
            goal, was = middle(S), S
            for _ in range(2):
                shade = np.stack([shading(q, goal, w, r) for q in was])
                S = was / np.float32(1 + np.einsum("yxk,nkc->nyxc", curve(x, y, r), shade))
                goal = middle(S)
        goal = middle(S)
        S, one = np.nan_to_num(S)[:, w], goal[w]
        off = np.array([np.mean(np.minimum((q - one) ** 2, 9 * np.median((q - one) ** 2))) for q in S])
        return {"at": here, "turn": turn, "mask": w, "core": core, "goal": goal * scale, "shade": shade, "agree": np.array([np.corrcoef(one.ravel(), q.ravel())[0, 1] for q in S]), "gain": gain}, off
    if free is not None:
        return {**lay(free, turn if free else np.zeros(n))[0], "free": free}
    each = [solo(i, at[i]) for i in range(n)]
    heads = np.unique(np.linspace(0, n - 1, min(n, HEADS)).astype(int))
    turns = np.array([[spin(each[i], q) for q in each] for i in heads])
    (still, a), (spun, b) = lay(False, np.zeros(n)), lay(True, -turns[int(np.median(turns[..., 1], 1).argmax()), :, 0], True)
    free = bool(np.median(b / np.maximum(a, 1e-12)) < TURNED)
    return {**(spun if free else still), "free": free}


class _Lazy:
    """大きな絵で、物ごとに明るさを直した写しを、全部は持たないための入れ物"""

    def __init__(self, v, gain):
        self.v, self.gain = v, gain

    def __getitem__(self, i):
        return self.v / np.float32(self.gain[i])


# ---- 足す

def back(core, at, turn, shape) -> np.ndarray:
    """まっすぐな形 core を、絵の中の場所 at・向き turn に置く"""
    r, k, q = core.shape[0] / 2 - .5, np.cos(turn), np.sin(turn)
    M = np.float64([[k, q, r - k * at[0] - q * at[1]], [-q, k, r + q * at[0] - k * at[1]]])                             # 絵 → 形
    return cv2.warpAffine(np.uint8(core), M, shape[::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0


def _missed(v, got, miss) -> tuple:
    """形で探して見つけた、まだ数えていない仲間：(右, 下, 向き)"""
    w, core, r = got["mask"], got["core"], got["core"].shape[0] // 2
    k = min(1., TINY / (2 * np.sqrt(core.sum() / np.pi)))
    small = np.float32(cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)).reshape(*(int(round(q * k)) for q in v.shape[:2]), -1)
    s = int(np.ceil(r * k))
    best, turn = np.full(small.shape[:2], -1., np.float32), np.zeros(small.shape[:2], np.float32)
    if min(small.shape[:2]) < 2 * s + 2:
        return (np.zeros(0),) * 3
    soft = (cv2.GaussianBlur(got["goal"], (0, 0), .5 / k) if k < 1 else got["goal"]).reshape(*w.shape, -1)
    x, y = (q / np.float32(k) for q in square(s))
    for t in (2 * np.pi * np.arange(WAYS) / WAYS if got["free"] else (0.,)):
        c, q = np.float32(np.cos(-t)), np.float32(np.sin(-t))                                 # まっすぐな形を、向き t に回す
        at = c * x - q * y + r, q * x + c * y + r
        like = _like(small, cv2.remap(soft, *at, cv2.INTER_LINEAR).reshape(2 * s + 1, 2 * s + 1, -1), cv2.remap(np.float32(w), *at, cv2.INTER_LINEAR) > .5)
        go = like > best[s:-s, s:-s]
        best[s:-s, s:-s][go], turn[s:-s, s:-s][go] = like[go], t
    tiny = cv2.resize(np.uint8(core), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    taken = np.any([back(tiny, (np.float64(a) + .5) * k - .5, t, best.shape) for a, t in zip(got["at"], got["turn"])], 0)
    best[taken], (yy, xx) = -1, np.mgrid[:best.shape[0], :best.shape[1]]
    out = []
    for _ in range(2000):
        j, i = np.unravel_index(int(best.argmax()), best.shape)
        if best[j, i] < MATCH or len(out) >= 300:
            break
        on = back(tiny, (i, j), turn[j, i], best.shape)
        if (on & taken).sum() <= .25 * on.sum():              # もう数えた物と重なる所は、同じ物を少しずらして見ているだけ
            out.append(((i + .5) / k - .5, (j + .5) / k - .5, float(turn[j, i])))
            taken |= on
            best[on] = -1
        best[np.hypot(xx - i, yy - j) < 2.5] = -1
    seen = [q for q in out if not miss[min(max(int(q[1]), 0), v.shape[0] - 1), min(max(int(q[0]), 0), v.shape[1] - 1)]]
    return tuple(np.float64([q[c] for q in seen]) for c in range(3))


def _like(v, goal, m) -> np.ndarray:
    """窓 m の中での、絵 v と形 goal の似かた（-1〜1）。色はまとめて。戻り値の大きさは、窓がはみ出さない所だけ"""
    m, n = np.float32(m), v.shape[2]
    size = float(m.sum()) * n
    g = np.float32((goal - float((goal * m[..., None]).sum()) / size) * m[..., None])
    turn = lambda q, w: cv2.matchTemplate(np.float32(q), np.float32(w), cv2.TM_CCORR)                                  # noqa: E731
    cross = sum(turn(v[..., c], g[..., c]) for c in range(n))
    one, two = sum(turn(v[..., c], m) for c in range(n)), sum(turn(v[..., c] ** 2, m) for c in range(n))
    return cross / np.sqrt(np.maximum(two - one ** 2 / size, 1e-6 * float(np.var(v)) * size) * float((g ** 2).sum()) + 1e-12)
