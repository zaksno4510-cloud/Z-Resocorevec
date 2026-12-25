"""断面を重ねた立体どうしの、違う所。考え方は平面（compare）と同じで、となりの断面の情報もいっしょに使う。

一枚ずつ比べるのと違う所：
  * 病変が何枚もの断面にまたがる分だけ、足し合わせて見る。雑音は断面ごとに別なので、薄い物ほど得をする
  * 奥の方向のずれと、傾きも合わせる。一枚ずつだと、奥にずれただけで別の断面と比べてしまう
  * 間隔（mm）を使う。断面が厚い時は、奥の方向だけ窓をせまくする
場所は（奥, たて, よこ）の画素。答えの at・box は、平面と同じ並びで（よこ, たて, 奥）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from . import compare as C, flex, noise as NO, seek as SE
from .base import digits
from .bulk import Bulks
from .compare import Rules
from .kit import tukey
from .volume import Volume
from .say import phrase
from .work import median

SCALES = (.7, 1.4, 2.8, 5.6)             # px：窓の広さ（標準偏差、よこの画素で）
POINTS = 200000                          # 位置合わせに使う点の数
GROW = .4                                # 雑音だけの立体で、偶然の山が狙いの回数になる値（160 個ずつ、薄い断面と厚い断面で確かめた）
TELL = (3., 6., 12.)                     # px：見つけられる弱さを言う、球の直径
SAME, PUSHED = .15, 3.                   # 体積の違いが（誤差の 2 倍を足しても）この割合より小さく、動きがこの mm より小さければ、「押されただけ」
THICK = 1.5                              # 断面の間隔が、よこの画素のこの倍より広い時は、切り方の違いを見込む


# ───────── 位置合わせ（ずれと傾き。大きさは変えない。大きさの違いは変化かもしれないので）

def _grid(shape, gap):
    return (np.float64(shape) - 1) / 2, np.float64(gap)


def _refine(ref, test, off_ref, off_test, gr, gt, turn, slide, soft, turns=30):
    """x_ref = 回す(x_test) ＋ slide（mm、まん中が原点）。戻り値 (回し, ずれ, 誤差のもと, 似かた)"""
    a, b = (ndimage.gaussian_filter(v, soft / g) for v, g in ((ref, gr), (test, gt)))
    ca, cb = (np.float64(s.shape) - 1 for s in (a, b))
    ca, cb = ca / 2, cb / 2
    G = [ndimage.sobel(a, k) / 32 / gr[k] for k in range(3)]
    rng = np.random.default_rng(0)
    steep = np.sqrt(sum(ndimage.sobel(b, k) ** 2 for k in range(3)))
    good = np.flatnonzero(~off_test)
    strong = good[steep.ravel()[good] >= np.quantile(steep.ravel()[good], .8)]
    pick = np.unique(np.concatenate([rng.choice(v, min(len(v), n), replace=False) for v, n in ((strong, POINTS * 3 // 4), (good, POINTS // 4))]))
    P = (np.stack(np.unravel_index(pick, b.shape), 1) - cb) * gt
    T = b.ravel()[pick].astype(np.float64)
    cov, agree = None, -1.
    for t in range(turns):
        slack = max(.1, .6 ** t)
        q = turn.apply(P)
        at = ((q + slide) / gr + ca).T
        ok = ((at >= 1) & (at <= np.float64(a.shape)[:, None] - 2)).all(0) & (T == T)
        if ok.sum() < 500:
            return turn, slide, None, -1.
        ok[ok] = ndimage.map_coordinates(off_ref.astype(np.float32), at[:, ok], order=1) < .01
        W = ndimage.map_coordinates(a, at[:, ok], order=1).astype(np.float64)
        g = np.stack([ndimage.map_coordinates(v, at[:, ok], order=1) for v in G], 1).astype(np.float64)
        d, y = T[ok], q[ok]
        J3 = np.column_stack([np.cross(y, g), g])                                       # 小さく回す分（mm の軸ごと）と、ずれの分
        A2 = np.column_stack([W, np.ones(len(W))])
        w = np.ones(len(W))
        for _ in range(4):
            k = np.linalg.lstsq((A2 * w[:, None]).T @ A2, (A2 * w[:, None]).T @ d, rcond=None)[0]
            e = d - A2 @ k
            s = NO.mad(e) + 1e-9 * (np.abs(d).max() + 1)
            w = 1 / (1 + e * e / (9 * s * s + (3 * slack * float(gt.min()) * k[0]) ** 2 * (g ** 2).sum(1))) ** 2
        J = np.column_stack([J3 * k[0], A2])
        H = (J * w[:, None]).T @ J
        scale = np.sqrt(np.diag(H)) + 1e-30
        inv = np.linalg.pinv(H / scale[:, None] / scale) / scale[:, None] / scale
        step = inv @ ((J * w[:, None]).T @ e)
        turn, slide = Rotation.from_rotvec(step[:3]) * turn, slide + step[3:6]
        slide = slide if np.abs(slide).max() < np.abs(P).max() else np.zeros(3)
        cov = inv[:6, :6] * float((w * e * e).sum() / w.sum())
        agree = float(np.corrcoef(W, d)[0, 1]) if W.std() > 0 and d.std() > 0 else -1.
        if slack == .1 and np.abs(step[:3]).max() * np.abs(P).max() < .003 * gt.min() and np.abs(step[3:6]).max() < .003 * gt.min():
            break
    return turn, slide, cov, agree


def _coarse(v, off, gap, step, box):
    """間隔 step mm の、粗い立体（まん中をそろえ、大きさ box に）"""
    c, g = _grid(v.shape, gap)
    fill = float(median(v[~off])) if not off.all() else 0.
    soft = ndimage.gaussian_filter(np.where(off, fill, v).astype(np.float32), .5 * step / g)
    return ndimage.affine_transform(soft, step / g, c - (np.float64(box) - 1) / 2 * step / g, tuple(box), order=1, mode="nearest")


def align(ref, test, off_ref, off_test, gr, gt) -> dict:
    """test の画素 → ref の画素（M, 足し）と、どう合わせたか"""
    (ca, gr), (cb, gt) = _grid(ref.shape, gr), _grid(test.shape, gt)
    size = np.maximum(np.float64(ref.shape) * gr, np.float64(test.shape) * gt)
    step = float(max(size.max() / 64, gt.min()))
    box = np.maximum(8, np.ceil(size / step).astype(int))
    a, b = (_coarse(v, o, g, step, box) for v, o, g in ((ref, off_ref, gr), (test, off_test, gt)))
    w = 1.
    for k, n in enumerate(box):
        w = w * np.hanning(n + 2)[1:-1].reshape([-1 if j == k else 1 for j in range(3)])
    p, q = ((v - v.mean()) * w for v in (a, b))
    c = np.fft.rfftn(p) * np.conj(np.fft.rfftn(q))
    r = ndimage.gaussian_filter(np.fft.irfftn(c / (np.abs(c) + 1e-3 * np.abs(c).max() + 1e-30), tuple(box), axes=(0, 1, 2)), .7, mode="wrap")
    top = np.float64(np.unravel_index(int(r.argmax()), r.shape))
    top = np.where(top > box / 2, top - box, top) * step
    none, still = np.zeros(a.shape, bool), Rotation.identity()
    cube = np.full(3, step)
    tries = [_refine(a, b, none, none, cube, cube, still, s, 1. * step) for s in (np.zeros(3), top)]
    turn, slide, cov, agree = max(tries, key=lambda t: t[3])
    fine = float(gt.min())
    for soft in sorted({s for s in (4 * fine, 2 * fine, 1.2 * fine) if s < 1.5 * step}, reverse=True):
        turn, slide, cov, agree = _refine(ref, test, off_ref, off_test, gr, gt, turn, slide, soft)
    corner = np.array(np.meshgrid(*[(-s, s) for s in cb * gt], indexing="ij")).reshape(3, -1).T
    err = np.inf
    if cov is not None:
        err = 0.
        for c in corner:
            y = turn.apply(c)
            K = np.column_stack([-np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]]), np.eye(3)]) / gt[:, None]
            err = max(err, 6 * float(np.sqrt(np.trace(K @ cov @ K.T))))                  # 6：なました画素のつながりの分
    R = turn.as_matrix()
    M = R * gt[None, :] / gr[:, None]
    plus = slide / gr + ca - M @ cb
    far = float(np.abs((corner @ R.T + slide - corner) / gt).max())
    how = "重ねた"
    if not np.isfinite(err) or err > 1.5 or agree < .35:
        how, turn, slide = "確かめられない", still, np.zeros(3)
    elif ref.shape == test.shape and np.allclose(gr, gt, rtol=1e-3) and far < max(4 * err, .05):
        how = "そのまま"
    if how != "重ねた":
        M, plus = np.diag(gt / gr), ca - cb * gt / gr
        slide, turn = np.zeros(3), still
    told = {"how": how, "shift_mm": [round(float(v), 3) for v in slide[::-1]], "turn": round(float(np.degrees(turn.magnitude())), 3), "error_px": round(err, 3) if np.isfinite(err) else None, "agree": round(agree, 3)}
    return {"M": M, "plus": plus, "how": how, "error": err, "told": told}


def lay(v, off, laid, shape):
    flex = laid.get("flex")
    if laid["how"] == "そのまま" and v.shape == shape and flex is None:
        return v, off
    fill = np.where(off, median(v[~off]), v) if off.any() else v
    if flex is None:
        put = lambda q, order, **k: ndimage.affine_transform(q, laid["M"], laid["plus"], shape, order=order, output=np.float32, **k)      # noqa: E731
    else:
        put = lambda q, order, **k: _flow(q, laid, shape, order, **k)                       # noqa: E731
    out = put(fill, 3, mode="nearest")
    # 端から 1 画素（1 断面）の内側は、間を補う材料が片側にしか無い。狂った値で比べるより、「比べていない」と言う
    hole = ndimage.binary_dilation(off).astype(np.float32) if off.any() else np.zeros(v.shape, np.float32)
    for k in range(3):
        hole[tuple(slice(None) if j != k else [0, -1] for j in range(3))] = 1
    return out, put(hole, 1, mode="constant", cval=1.) > .01


def _flow(v, laid, shape, order, **k):
    """なだらかなずれも入れて、v を今の立体の場所に置き直す。大きい立体でも足りるよう、断面を何枚かずつ"""
    out, v = np.empty(shape, np.float32), ndimage.spline_filter(v, order, output=np.float32) if order > 1 else v
    step = max(1, 4_000_000 // (shape[1] * shape[2]))
    for a in range(0, shape[0], step):
        p = np.stack(np.meshgrid(np.arange(a, min(a + step, shape[0])), *(np.arange(n) for n in shape[1:]), indexing="ij")).astype(np.float64)
        ndimage.map_coordinates(v, origin(laid, p), order=order, prefilter=False, output=out[a:a + step], **k)
    return out


def _between(A, laid) -> np.ndarray:
    """断面の切り方の違いで起こりうる差の、もと。厚い断面では、細い血管が、前は 7 枚目、今は 8 枚目に濃く写る、という事が起こる。
    となりの断面との値の変わり方 × 断面の位置の端数（前の断面とぴったり重なる所は 0、ちょうど間は 1）"""
    s = ndimage.gaussian_filter(A, (0, .7, .7))
    out = ndimage.maximum_filter1d(s, 3, axis=0) - ndimage.minimum_filter1d(s, 3, axis=0)
    for k in range(len(A)):
        p = np.stack(np.meshgrid([k], *(np.arange(n) for n in A.shape[1:]), indexing="ij")).astype(np.float64)
        f = origin(laid, p)[0][0] % 1
        out[k] *= 4 * f * (1 - f)
    return out


def origin(laid, p):
    """今の立体の場所 p（画素。3, …）に当たる、前の立体の場所（画素）"""
    x = np.tensordot(laid["M"], p, (1, 0)) + laid["plus"].reshape(3, *[1] * (np.ndim(p) - 1))
    return x if laid.get("flex") is None else x + laid["flex"].at(p) / laid["gap"].reshape(3, *[1] * (np.ndim(p) - 1))


# ───────── 窓

def _widths(gap):
    """窓ごとの標準偏差（画素。奥, たて, よこ）"""
    flat = float(np.mean(gap[1:]))
    return [tuple(s * flat / g if s * flat / g > .3 else 0. for g in gap) for s in SCALES]


def _line(s):
    if not s:
        return np.ones(1)
    r = int(np.ceil(3 * s))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / 2 / s ** 2)
    return k / np.sqrt((k ** 2).sum())


def _filter(v, width):
    for axis, s in enumerate(width):
        if s:
            v = ndimage.correlate1d(v, _line(s), axis, mode="constant")
    return v


def _area(width):
    """窓の（重みの合計, 山の半分より強い画素の数）"""
    k = np.einsum("i,j,k->ijk", *[_line(s) for s in width])
    return float(k.sum()), int((k > .5 * k.max()).sum())


def threshold(times, pixels, widths) -> float:
    from scipy import stats
    looks = pixels * sum(1 / _area(w)[1] for w in widths)
    k = 5.
    for _ in range(20):
        k = float(np.sqrt(stats.chi2.isf(min(times / looks / max(1., k * k / 9) ** GROW, .01), 1)))
    return k


def _light(A, B, use):
    """全体の倍と足し（MRI など、値の意味が撮影ごとに変わる物）"""
    at = np.flatnonzero(use)
    at = at[:: max(1, len(at) // 100000)]
    a, b = (ndimage.gaussian_filter(v, 1.).ravel()[at].astype(np.float64) for v in (A, B))
    X, best = np.column_stack([a - median(a), np.ones(len(a))]), None
    for start in (None, 1.):
        w = np.ones(len(a))
        if start:
            e = b - a
            w = (np.abs(e - median(e)) < 4.7 * NO.mad(e) + 1e-9).astype(float)
        for _ in range(15):
            k = np.linalg.lstsq((X * w[:, None]).T @ X, (X * w[:, None]).T @ b, rcond=None)[0]
            e = b - X @ k
            s = NO.mad(e) + 1e-9
            w = tukey(e, s)
        if best is None or s < best[0]:
            best = (s, k)
    k, mid = best[1], median(a)
    tone = lambda v: (k[0] * (v - mid) + k[1]).astype(np.float32)                                    # noqa: E731
    out = tone(A)
    return out, {"times": round(float(k[0]), 4), "plus": digits(median((out - A)[use]))}, tone


# ───────── 比べる

def _place(a, b, ma, mb, gr, gt, fit: bool, rules, base) -> dict:
    """重ね方。呼吸などのなだらかな伸び縮みは、明るさを合わせてから見る"""
    laid = align(a, b, ma, mb, gr, gt)
    laid["gap"], base["place"] = gr, laid["told"]
    if rules.bend and laid["how"] != "確かめられない":
        near = a
        if fit:
            A, gone = lay(a, ma, laid, b.shape)
            if (~(gone | mb)).sum() > 2000:
                near = _light(A, b, ~(gone | mb))[2](a)
        bent, told = flex.bend(near, b, ma, mb, laid["M"], laid["plus"], gr, gt)
        if bent is not None:
            laid["flex"] = bent
            base["place"] = {**laid["told"], "flex_mm": told["most_mm"], "flex_middle_mm": told["middle_mm"]}
    return laid


def _yardstick(A, b, R, use, laid, gr, gt) -> tuple[np.ndarray, list]:
    """(画素ごとの雑音, 縁の重ね残り・厚い断面の間を埋めた分の、見込み（雑音の何倍か）)"""
    flat = float(np.mean(gt[1:]))
    near = tuple(flat / g for g in gt)
    level = ndimage.gaussian_filter((A + np.where(use, b, A)) / 2, near)
    s = ndimage.gaussian_filter(A, .7)
    steep = ndimage.maximum_filter(s, 3) - ndimage.minimum_filter(s, 3)
    del s
    whole = np.abs(b - np.rint(b)).max() == 0
    sig, k = NO.measure(R, level, steep, use, max(.41 if whole else 0., 1e-7 * float(np.abs(A).max() + 1e-30)))
    rough = [np.where(use, k * steep / sig, 0).astype(np.float32)]
    if laid["how"] == "重ねた" and max(gr[0], gt[0]) > THICK * flat:
        rough.append(np.where(use, _between(A, laid) / sig, 0).astype(np.float32))
    return sig, rough


class _Seeker:
    """立体の取り出し（平面の seek.Seeker と同じ考え方）：いちばん確かな所から一つずつ取り出し、その分を差し引いて、次を探す"""

    def __init__(self, Z, rough, use, widths):
        self.Z, self.use, self.widths = Z, use, widths
        self.F = [_filter(Z, w) for w in widths]
        self.soft = [[ndimage.gaussian_filter(r, w) for w in widths] for r in rough]
        self.total = [_area(w)[0] for w in widths]
        self.clean = use.copy()                               # まだ何も取り出していない所。雑音は、ここだけで測り直す
        self.measure()

    def measure(self) -> None:
        """unit 窓ごとの雑音・more 縁などで足す分"""
        at = np.flatnonzero(self.clean)
        at = at[np.random.default_rng(0).integers(0, len(at), 200000)] if len(at) > 200000 else at
        self.unit, self.more = [], []
        for n, (f, t) in enumerate(zip(self.F, self.total)):
            v = f.ravel()[at]
            m = max(NO.mad(v), .3)
            m *= float(np.clip(np.quantile(np.abs(v), .99) / m / 2.576, 1, 1.4))
            self.unit.append(m)
            self.more.append([NO.over(v[:, None], q[n].ravel()[at], m, t) for q in self.soft])

    def score(self, n, box=np.s_[:, :, :]):
        return np.abs(self.F[n][box]) / np.sqrt(self.unit[n] ** 2 + sum((m * q[n][box]) ** 2 for m, q in zip(self.more[n], self.soft)))

    def peaks(self, box=np.s_[:, :, :]):
        out = self.score(0, box)
        for n in range(1, len(self.widths)):
            np.maximum(out, self.score(n, box), out=out)
        return out

    def _shape(self, at, taken) -> tuple:
        """山 at の (窓の番号, 囲み, 広がり)。広がりは、足りる強さの中で一番細かい窓の、その場の山の半分で決める（広い窓の高さは、物より広い分だけ薄まっている）"""
        F, total, widths = self.F, self.total, self.widths
        one = tuple(slice(v, v + 1) for v in at)
        n = int(np.argmax([float(self.score(j, one).ravel()[0]) for j in range(len(widths))]))
        high = float(F[n][at]) / total[n]
        fine, side = n, np.sign(high)
        loc = tuple(slice(max(0, v - q), v + q + 1) for v, q in zip(at, (int(np.ceil(2 * w)) for w in widths[n])))
        for j in range(n):
            f = np.where(self.use[loc] & ~taken[loc], F[j][loc] * side, 0)
            if f.max() / 2 > 3 * self.unit[j]:
                fine, high = j, side * float(f.max()) / total[j]
                at = tuple(int(q) + s.start for q, s in zip(np.unravel_index(int(f.argmax()), f.shape), loc))
                break
        return n, at, *_spread(F[fine], high * total[fine] / 2, at, self.use & ~taken)

    def _take(self, n, box, where, best, taken) -> None:
        """見つけた分を、全部の窓から差し引く"""
        away = [max(1, int(np.ceil(1.5 * w))) for w in self.widths[n]]
        reach = [int(np.ceil(3 * max(w[k] for w in self.widths))) for k in range(3)]
        big = tuple(slice(max(0, s.start - r - g), min(m, s.stop + r + g)) for s, r, g, m in zip(box, reach, away, self.use.shape))
        area = np.zeros([s.stop - s.start for s in big], bool)
        area[tuple(slice(s.start - t.start, s.stop - t.start) for s, t in zip(box, big))] = where
        d = ndimage.distance_transform_edt(~area, sampling=[1 / v for v in away]) <= 1
        cut = np.where(d, self.Z[big], 0).astype(np.float32)
        self.Z[big] -= cut
        for j, w in enumerate(self.widths):
            self.F[j][big] -= _filter(cut, w)
        taken[big] |= d
        best[big] = np.where(self.use[big] & ~taken[big], self.peaks(big), 0)

    def run(self, R, K, weak, rules) -> tuple[list, list, int, bool, np.ndarray]:
        """(確か, 候補, 小さ過ぎて数えなかった数, 途中で止めたか, 取り出した所)。先に「確か」（高さ K）を全部、その後で「候補」（weak）まで下げる"""
        use = self.use
        best, taken = np.where(use, self.peaks(), 0), np.zeros(use.shape, bool)
        rows, maybe, small, line, fresh = [], [], 0, K, True
        while len(rows) + len(maybe) + small < SE.MOST:
            at = tuple(int(v) for v in np.unravel_index(int(best.argmax()), best.shape))
            top = float(best[at])
            if top <= line:
                if fresh and line == K and weak < K:
                    line = weak
                    continue
                if fresh:
                    break
                self.clean = use & ~taken
                if self.clean.sum() < 2000:
                    break
                self.measure()
                best, fresh = np.where(use & ~taken, self.peaks(), 0), True
                continue
            fresh = False
            n, at, box, where = self._shape(at, taken)
            inside = R[box][where]
            diff = float(median(inside)) if len(inside) > 4 else float(inside.mean())
            if (rules.least is None or abs(diff) >= rules.least) and where.sum() >= rules.least_px:
                (rows if line == K else maybe).append({"box": box, "where": where, "strength": round(top, 2), "diff": diff, "at": at})
            else:
                small += 1
            self._take(n, box, where, best, taken)
        return rows, maybe, small, float(best.max()) > line, taken


def compare(ref: Volume, test: Volume, rules: Rules | None = None) -> dict:
    rules = rules or Rules()
    a, b = (np.asarray(p.values, np.float32) for p in (ref, test))
    ma, mb = (np.zeros(p.values.shape, bool) if p.missing is None else p.missing for p in (ref, test))
    notes = [*(phrase("基準：{0}", n) for n in ref.notes), *test.notes]
    base = {"size": list(b.shape[::-1]), "unit": test.unit, "spacing_mm": test.spacing, "rules": rules.name, "notes": notes}
    cannot = lambda why: {"verdict": "比べられない", "why": why, **base, "changes": [], "maybe": [], "_": {}}          # noqa: E731
    if ref.unit != test.unit and ref.unit and test.unit:
        return cannot(phrase("値の単位が違います（{0} と {1}）", ref.unit, test.unit))
    if bool(ref.spacing) != bool(test.spacing) or (not test.spacing and a.shape != b.shape):
        return cannot("片方の間隔（mm）が分からないので、重ねられません。--spacing で教えてください")
    if min(b.shape) < 3 or min(a.shape) < 3:
        return cannot("断面が 3 枚より少ないので、立体では比べられません")
    if a.shape == b.shape and ref.spacing == test.spacing and np.array_equal(a, b) and np.array_equal(ma, mb):
        return {"verdict": "同じ", **base, "changes": [], "maybe": [], "seen": round(float((~mb).mean()), 4), "_": {}}
    if ma.all() or mb.all():
        return cannot("値のある画素がありません")
    gr, gt = (np.float64(p.spacing or (1, 1, 1)) for p in (ref, test))
    fit = rules.light == "fit" and not test.unit              # HU のように単位のある値は、そのものに意味があるので合わせない
    laid = _place(a, b, ma, mb, gr, gt, fit, rules, base)
    A, gone = lay(a, ma, laid, b.shape)
    use = ~(gone | mb)
    base["seen"] = round(float(use.mean()), 4)
    if laid["how"] == "確かめられない":
        if a.shape != b.shape:
            return cannot("同じ形が見つからず、位置を合わせられません")
        notes.append("位置を確かめる手がかりが足りない。ずれていないものとして比べた")
    if use.sum() < 2000:
        return cannot("重なる所が、ほとんどありません")
    told, tone = None, lambda v: v                            # noqa: E731
    if fit:
        A, told, tone = _light(A, b, use)
    base["light"] = [told] if told else None
    R = np.where(use, b - A, 0).astype(np.float32)
    sig, rough = _yardstick(A, b, R, use, laid, gr, gt)
    widths = _widths(gt)
    K, weak = (threshold(t, int(use.sum()), widths) for t in (rules.false_per_picture, rules.false_per_picture + rules.maybe_per_picture))
    seeker = _Seeker(np.where(use, R / sig, 0).astype(np.float32), rough, use, widths)
    hot = float((np.maximum(seeker.score(0), seeker.score(1)) > K)[use].mean())
    base["differs"] = round(hot, 5)
    if hot > C.WIDE:
        return cannot(phrase("見える所の {0:.0%} が違います。別の物か、位置が合っていません", hot))
    usual = use & (np.maximum(np.abs(seeker.F[0]) / seeker.unit[0], np.abs(seeker.F[1]) / seeker.unit[1]) > K)
    rows, maybe, small, more, taken = seeker.run(R, K, weak, rules)
    base["limit"] = _limits(sig, use, seeker.unit, K, widths, gt, bool(test.spacing))
    marks = np.zeros(b.shape, np.int32)
    out, guess = (_places(q, marks, A, b, R, sig, use, gt, test, taken) for q in (rows, maybe))
    if test.spacing and (out or guess):
        there = lambda p: origin(laid, np.asarray(p) / gt[:, None]) * gr[:, None]                         # noqa: E731
        Bulks(tone(a), b, ma, mb, R, sig, use, marks, gr, gt, there).put(out + guess)
        push = [c for c in out + guess if _pushed(c)] if laid.get("flex") is not None else []
        for c in push:
            m = marks == c["no"]
            usual |= m
            marks[m] = 0
        out, guess = ([c for c in q if c not in push] for q in (out, guess))
        if push:
            base["pushed"] = push
            notes.append(phrase("{0} か所は、前と今の体積が誤差の中で同じ。まわりが伸び縮みして押されただけと見て、違いに数えず、灰色で見せた", len(push)))
    return {"verdict": "違う所がある" if out else "違いは見つからない", **base, "changes": out, "maybe": guess, "small": small, "more": more, "threshold": round(K, 2),
            "_": {"ref": A, "see": use, "marks": marks, "usual": usual & (marks == 0), "diff": R, "where": lambda c: _mm(laid, c, a.shape, b.shape, gr, gt)}}


def _pushed(c) -> bool:
    """まわりに押されて動いただけの物か。固い物は、まわりが伸び縮みしても形が変わらないので、前を今の形に合わせると、縁に差が残る。
    そう言うのは、前と今の体積の違いが誤差で説明でき、「変わっていない」と言えるだけ細かく測れた時だけ"""
    v = c.get("volume") or {}
    if not {"now", "was", "change", "moved"} <= v.keys():
        return False
    d, e = v["change"]
    return abs(d) < 2 * e and abs(d) + 2 * e < SAME * max(v["now"][0], v["was"][0]) and v["moved"] < PUSHED


def _mm(laid, c, old, new, gr, gt):
    """今の場所 → 前の場所。どちらも、立体の真ん中を 0 とした mm（3, …。奥, たて, よこ）"""
    side = lambda v: np.reshape(v, (3, *[1] * (np.ndim(c) - 1)))                                     # noqa: E731
    return (origin(laid, c / side(gt) + side((np.float64(new) - 1) / 2)) - side((np.float64(old) - 1) / 2)) * side(gr)


def _spread(f, half, at, use):
    """at を含む、half より強い（同じ向きの）つながり。戻り値（外枠, 外枠の中の真偽）"""
    r = 16
    while True:
        box = tuple(slice(max(0, v - r), min(n, v + r + 1)) for v, n in zip(at, f.shape))
        lab, _ = ndimage.label((f[box] * np.sign(half) > abs(half)) & use[box], np.ones((3, 3, 3)))
        here = tuple(v - s.start for v, s in zip(at, box))
        if not lab[here]:
            return tuple(slice(v, v + 1) for v in at), np.ones((1, 1, 1), bool)
        m = lab == lab[here]
        s = ndimage.find_objects(m.astype(np.uint8))[0]
        if r >= max(f.shape) or not any((q.start == 0 and b.start > 0) or (q.stop == n and b.stop < t) for q, b, n, t in zip(s, box, m.shape, f.shape)):
            return tuple(slice(b.start + q.start, b.start + q.stop) for b, q in zip(box, s)), m[s]
        r *= 2


def _places(rows, marks, A, B, R, sig, use, gap, test, taken) -> list:
    """近くて同じ向きの物をつなぎ、番号・名前・大きさを付ける。marks に番号を書く"""
    first = int(marks.max())
    lab = np.zeros(marks.shape, np.int32)
    for sign in (1, -1):
        m = np.zeros(marks.shape, bool)
        for r in rows:
            if np.sign(r["diff"]) == sign:
                m[r["box"]] |= r["where"]
        q, _ = ndimage.label(ndimage.binary_dilation(m, np.ones((3, 3, 3))), np.ones((3, 3, 3)))
        lab = np.where(m & (marks == 0) & (lab == 0), q + (lab.max() if q.max() else 0) * (q > 0), lab)
    heard: dict = {}
    for r in rows:
        ids = lab[r["box"]][r["where"]]
        ids = ids[ids > 0]
        if len(ids):
            n = int(np.bincount(ids).argmax())
            heard[n] = max(heard.get(n, 0), r["strength"])
    spots, out = ndimage.find_objects(lab), []
    for n in sorted(heard, key=lambda n: -heard[n]):
        s = spots[n - 1]
        m = lab[s] == n
        no = first + len(out) + 1
        marks[s][m] = no
        mid = [float(q.mean()) + t.start for q, t in zip(np.nonzero(m), s)]
        count = int(m.sum())
        row = {"no": no, "kind": _kind(s, m, A, B, use, gap, taken, float(median(sig[s]))), "at": [round(q, 1) for q in mid[::-1]], "box": [t.start for t in s[::-1]] + [t.stop - t.start for t in s[::-1]], "px": count,
               "strength": heard[n], "difference": round(float(median(R[s][m])), 3), "was": round(float(median(A[s][m])), 3), "now": round(float(median(B[s][m])), 3)}
        if test.spacing:
            row["mm3"] = round(count * float(np.prod(gap)), 3)
            if row["kind"] in ("増えた", "消えた"):           # 物まるごとの時だけ。太った分（殻）を球に直しても、意味が無い
                row["diameter_mm"] = round((6 * row["mm3"] / np.pi) ** (1 / 3), 2)
        out.append(row)
    return out


def _kind(s, m, A, B, use, gap, busy, noise) -> str:
    """平面の _kind と同じ決め方を、立体のまわりで"""
    flat = float(np.mean(gap[1:]))
    pad = [max(1, int(np.ceil(5 * flat / g))) for g in gap]
    big = tuple(slice(max(0, t.start - p), min(n, t.stop + p)) for t, p, n in zip(s, pad, A.shape))
    on = np.zeros([t.stop - t.start for t in big], bool)
    on[tuple(slice(t.start - u.start, t.stop - u.start) for t, u in zip(s, big))] = m
    far = ndimage.distance_transform_edt(~on, sampling=np.float64(gap) / flat)
    ring = (far > 2) & (far <= 5) & use[big] & ~busy[big]
    if ring.sum() < 8:
        ring = (far > 2) & (far <= 5) & use[big]
        if ring.sum() < 8:
            return "変わった"
    old, new = float(median(A[big][on])), float(median(B[big][on]))
    d = new - old or 1e-9
    soft = float(np.clip(3 * noise / abs(d), .8, 2.))         # 薄い差ほど、雑音に惑わされないよう、ならしてから見る
    a, b = (ndimage.gaussian_filter(v[big], [soft * flat / g for g in gap]) for v in (A, B))
    # 変わった所の面のうち、少しでない分（1 割 4 分以上）が「前から今と同じ値だった所」に、残りが「今も前と同じ値の所」に接していれば、境が動いた
    dist, near = ndimage.distance_transform_edt(~on, sampling=np.float64(gap) / flat, return_indices=True)
    skin = (dist > 1) & (dist <= 2.5) & use[big] & (np.abs(b - a) < .35 * abs(d))
    if skin.any():
        spot = np.ravel_multi_index([q[skin] for q in near], on.shape)
        new_like = np.abs(b[skin] - new) < np.abs(b[skin] - old)
        share = len(np.unique(spot[new_like])) / len(np.unique(spot))
        least = .14 if abs(d) > 2 * noise else .25 if abs(d) > noise else .35            # 雑音と同じくらい薄い差では、面の値が揺れるので、控えめに言う
        if least < share < 1 - least:
            return "形が変わった"
    was, now = (old - float(median(a[ring]))) / d, (new - float(median(b[ring]))) / d
    return "増えた" if abs(was) < .35 and now > .65 else "消えた" if abs(now) < .35 and was < -.65 else "変わった"


def _limits(sig, use, unit, K, widths, gap, mm) -> list:
    """9 割見つかる見こみの、一番弱い差（丸い球・真ん中の雑音の所）"""
    s, flat, out = float(median(sig[use])), float(np.mean(gap[1:])), []
    for d in TELL:
        r = [int(np.ceil(d * flat / g / 2)) + 1 for g in gap]
        z, y, x = np.meshgrid(*(np.arange(-q, q + 1) * g / flat for q, g in zip(r, gap)), indexing="ij")
        ball = np.clip(d / 2 + .5 - np.sqrt(z * z + y * y + x * x), 0, 1)
        gain = 0.
        for w, u in zip(widths, unit):
            v = ball
            for k, q in enumerate(w):
                t = np.arange(-r[k], r[k] + 1)
                e = np.exp(-t ** 2 / 2 / q ** 2) / np.sqrt((np.exp(-np.arange(-int(np.ceil(3 * q)), int(np.ceil(3 * q)) + 1) ** 2 / q ** 2)).sum()) if q else (t == 0).astype(float)
                v = np.tensordot(e, v, (0, 0))
            gain = max(gain, float(v) / u)
        row = {"diameter_px": d, "least_difference": float(f"{(K + 1.28) / gain * s:.3g}")}
        if mm:
            row["diameter_mm"] = round(d * flat, 2)
        out.append(row)
    return out
