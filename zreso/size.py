"""見つけた違いの、面積・幅・長さ・動いた量を、画素より細かく、誤差と一緒に測る。

  ぼけた境の画素は「中が何割か」を表している。だから、画素を数えず、差の合計を「中身の濃さ」で割る。
    まとまり   面積＝差の合計 ÷ 中身の濃さ。小さくて中身の濃さが見えない物は、だ円をぼかした形を当てはめる
    線        線に沿って横切りを重ね、「幅のある帯をぼかした形」を当てはめる（幅）。両端も同じ（長さ）
    動き・成長  物を丸ごと囲み、差の重心のかたより ÷ 物の濃さの合計（動き）、差の合計 ÷ 中身の濃さ（面積の変化）
  ぼけの強さは、同じ絵の、はっきりした縁から測る。ぼけより細い物は、幅と濃さを分けられないので、「これ以下」とだけ言う。
  誤差は 1 標準偏差。雑音の量と、隣どうしの雑音のつながりと、ぼけの強さのあいまいさから出す。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.special import ndtr
from scipy.sparse.csgraph import dijkstra
from .base import BROAD
from .kit import disc, grow
from .say import phrase
from .work import median

LAG = 4                                  # px：雑音のつながりを見る広さ
BLUR = (.35, 3.)                         # px：ぼけの強さとして信じる範囲
MODEL = .015                             # 当てはめる形そのもののあいまいさ（高さに対する割合）。これより細かい食い違いは、信じない
BENDS = .03                              # 線の曲がり方の普通の大きさ（1 px 進む間に変わる向き。ラジアン）
TURN = 1.                                # 道を 7.5 度曲げる時の減点
FRESH = 9                                # 道の印：前からつながず、ここから始まる
VAGUE = .08                              # ぼけの強さのあいまいさ（割合）
MANY = 60                                # 一つに 0.1〜0.4 秒かかるので、測るのはここまで
EASY = .3                                # 横切り 1 本の合計の雑音が、線の濃さのこの割合より小さければ「はっきりした線」
CLEAR_LINE = .2                          # 線の幅は、これより粗い答えなら言わない（弱い線は、たどった道のぶれで太く見えやすい）
CLEAN, APART = 5., .2                   # 差が雑音のこの倍より強いのに、面積が、切った広さとこの割合より食い違う時は、当てはめを信じず、切った広さで言う
CLEAR = .4                               # 誤差が答えのこの割合を超えたら、幅は「これ以下」とだけ言う


def blur_of(v: np.ndarray, use: np.ndarray, sigma: float) -> tuple[float, float]:
    """(ぼけの標準偏差 px, そのあいまいさ)。はっきりした縁を 2 通りの強さでならし、縁の鈍り方の比から出す。縁が無ければ、広いあいまいさを返す"""
    t1, t2 = 1., 2.
    g = [cv2.GaussianBlur(v.astype(np.float32), (0, 0), t) for t in (t1, t2)]
    G = [np.hypot(cv2.Sobel(q, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(q, cv2.CV_32F, 0, 1, scale=1 / 8)) for q in g]
    top = (G[0] == cv2.dilate(G[0], np.ones((3, 3), np.uint8))) | (G[0] > .97 * cv2.dilate(G[0], np.ones((5, 5), np.uint8)))
    ok = top & use & (G[0] > max(8 * sigma * .2, 1e-9)) & (cv2.erode(use.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if ok.sum() < 30:
        return 1., .5
    r2 = (G[0][ok] / np.maximum(G[1][ok], 1e-9)) ** 2
    s2 = (t2 ** 2 - r2 * t1 ** 2) / np.maximum(r2 - 1, 1e-3) - 1 / 3          # 1/3：傾きの出し方（3 画素の幅）の分
    s2 = s2[(s2 > BLUR[0] ** 2) & (s2 < BLUR[1] ** 2)]
    if len(s2) < 30:
        return 1., .5
    s = float(np.sqrt(median(s2)))
    return s, max(VAGUE * s, .05)


def link_of(z: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """雑音のつながり：(2 LAG + 1)² の、ずらした時の似かた。真ん中が 1"""
    q = np.where(clean & (np.abs(z) < 5), z, 0).astype(np.float64)
    m = (clean & (np.abs(z) < 5)).astype(np.float64)
    out = np.zeros((2 * LAG + 1,) * 2)
    h, w = z.shape
    for dy in range(0, LAG + 1):
        for dx in range(-LAG, LAG + 1):
            a, b = np.s_[:h - dy, max(0, -dx):w - max(0, dx)], np.s_[dy:, max(0, dx):w - max(0, -dx)]
            out[LAG + dy, LAG + dx] = out[LAG - dy, LAG - dx] = (q[a] * q[b]).sum() / max(1., (m[a] * m[b]).sum())
    out /= max(out[LAG, LAG], 1e-12)
    far = np.hypot(*(np.mgrid[-LAG:LAG + 1, -LAG:LAG + 1]))
    return _possible(np.where((np.abs(out) < .02) | (far > LAG + .5), 0, out))


def _possible(link: np.ndarray) -> np.ndarray:
    """つながりの表を、ありうる表に直す。網目のようにくり返す雑音では、LAG で切った表の「周波数ごとの強さ」が大きく負になり、
    足し合わせた雑音の分散まで負になる。強さの負の所を 0 に寄せる。切り口のさざ波（山の 1 割まで）は害が無いので、触らない"""
    n, size = len(link), 4 * len(link)

    def power(v):
        q = np.zeros((size, size))
        q[:n, :n] = v
        return np.fft.fft2(np.roll(q, (-LAG, -LAG), (0, 1))).real
    P = power(link)
    if P.min() > -.1 * P.max():
        return link
    shape = link != 0
    for _ in range(30):
        link = np.where(shape, np.roll(np.fft.ifft2(np.maximum(P, 0)).real, (LAG, LAG), (0, 1))[:n, :n], 0)
        P = power(link)
        if P.min() > -.005:
            break
    link[LAG, LAG] += max(0., .005 - P.min())
    return link / link[LAG, LAG]


class Noise:
    """重み w を掛けて足した時の、雑音による揺れ（標準偏差）"""

    def __init__(self, sigma: np.ndarray, link: np.ndarray):
        self.sigma, self.link = sigma, link

    def of(self, w: np.ndarray, box) -> np.ndarray:
        """w：(…, 高さ, 幅) の重み。戻り値は、重みどうしの共分散の表"""
        q = np.reshape(w, (-1, *np.shape(w)[-2:])) * self.sigma[box]
        f = np.stack([cv2.filter2D(v, cv2.CV_64F, self.link, borderType=cv2.BORDER_CONSTANT) for v in q])
        return np.einsum("ihw,jhw->ij", q, f)


def _room(m, away, shape):
    y, x = np.nonzero(m)
    return np.s_[max(0, y.min() - away):min(shape[0], y.max() + away + 1), max(0, x.min() - away):min(shape[1], x.max() + away + 1)]


def _solve(model, p, data, prior, noise, turns=30):
    """重みつき最小二乗（後戻り付き）。model(p) → data と同じ形。prior：{番目: (値, 標準偏差)}。戻り値 (p, 共分散, 残りの大きさ)"""
    data = np.asarray(data, float)
    s = noise if np.ndim(noise) else np.full(data.shape, float(noise))
    keys = list(prior)

    def rest(q):
        return np.concatenate([((data - model(q)) / s).ravel(), [(prior[k][0] - q[k]) / prior[k][1] for k in keys]])
    p, lam = np.float64(p), 1e-2
    e = rest(p)
    J = None
    for _ in range(turns):
        d = np.maximum(1e-3, 1e-3 * np.abs(p))
        J = np.stack([(rest(p + d * (np.arange(len(p)) == k)) - e) / d[k] for k in range(len(p))], 1)
        H, g = J.T @ J, J.T @ e
        for _ in range(8):
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            q = rest(p + step)
            if q @ q < e @ e:
                break
            lam *= 5
        else:
            break
        gain = e @ e - q @ q
        p, e, lam = p + step, q, lam / 5
        if gain < 1e-3:
            break
    return p, J, e


# ── まとまり ─────────────────────────────────

def _oval(shape, fine=3, ball=False):
    """だ円をぼかした形。ball：透かして見た球（縁ほど薄い）"""
    h, w = shape
    yy, xx = (np.arange(n * fine) for n in (h, w))
    yy, xx = np.meshgrid((yy + .5) / fine - .5, (xx + .5) / fine - .5, indexing="ij")

    def draw(p):
        """p = (濃さ, x, y, 半径の対数 1・2, 傾き, ぼけ, 地)"""
        c, x, y, a, b, t, s, g = p
        a, b = np.exp(np.clip([a, b], -3, 6))
        X, Y = xx - x, yy - y
        u, v = (np.cos(t) * X + np.sin(t) * Y) / a, (-np.sin(t) * X + np.cos(t) * Y) / b
        r = np.hypot(u, v) + 1e-9
        far = (r - 1) * r / np.hypot(u / a, v / b).clip(1e-9)                             # 縁までの距離（近似）
        m = np.clip(.5 - far * fine, 0, 1).astype(np.float32)
        m = m * np.sqrt(np.clip(1 - r * r, 0, 1)).astype(np.float32) if ball else m
        m = cv2.GaussianBlur(m, (0, 0), max(.2, float(np.sqrt(max(s * s - 1 / 12, .04)))) * fine)       # 1/12：画素の広さの分は、縮める時に入る
        return c * cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(float) + g
    return draw


def lump(D, m, noise: Noise, use, blur, others=None, through=False) -> dict:
    """差 D（正の向きにそろえた物）の、まとまり m の面積。others：ほかの違いのある所（数えない）。
    through：透かして見た絵（X 線など）。丸い穴や塊は縁ほど薄く写るので、球と平らな板の両方を当てはめ、合う方で測る"""
    s, vague = blur
    away = int(np.ceil(3 * s + 3))
    box = _room(m, away, m.shape)
    d, on, ok = D[box], m[box], use[box]
    near = grow(on, 2.5 * s + .5)
    away_from = np.zeros(on.shape, bool) if others is None else grow(others[box] & ~on, 1.5 * s)
    mixed = bool((near & away_from).any())
    if not mixed:
        ok = ok & ~away_from
    else:
        ok = ok & (~away_from | on)
    ring = ok & ~near
    if ring.sum() < 12:
        return {"why": "まわりが見えない"}
    if (near & ~use[box]).any():
        return {"why": "見えない所にかかっている"}
    ground = float(median(d[ring]))
    soft = cv2.GaussianBlur(np.where(ok, d - ground, 0).astype(np.float32), (0, 0), .7)
    body = near & (soft > .5 * float(np.quantile(soft[on], .8)))                         # 半分の高さで切った形。拾った範囲 on は、ぼけの裾まで入っていて広い
    deep = ndimage.distance_transform_edt(body) > 1.8 * s + .5
    total = float((d[near] - ground).sum())
    if deep.sum() >= 9 and not mixed and not through:
        high = (float(d[deep].mean()) - ground) / float(cv2.GaussianBlur(body.astype(float), (0, 0), s)[deep].mean())      # ぼけで薄まった分を戻す
        w = near.astype(float) - ring * near.sum() / ring.sum() - (total / high) * (deep / deep.sum() - ring / ring.sum())
        area, sd = total / high, float(np.sqrt(noise.of(w, box)[0, 0])) / high
        uneven = float(d[deep].std()) / high                                          # 中身の濃さのむらは、分母のあいまいさ
        sd = float(np.hypot(sd, area * uneven / np.sqrt(deep.sum()) * 1.5))
    else:
        yy, xx = np.nonzero(on)
        high, a0 = float(np.quantile(d[on], .9)) - ground, max(1., np.sqrt(on.sum() / np.pi))
        first = [high, xx.mean(), yy.mean(), np.log(a0), np.log(a0) - .1, .5, s, ground]
        sig = np.where(ok, noise.sigma[box], 1e6)
        fit = lambda ball: _solve(_oval(d.shape, ball=ball), first, d, {6: (s, vague), 3: (np.log(a0), 1.5), 4: (np.log(a0), 1.5), 5: (.5, 2.)}, sig)      # noqa: E731
        (p, J, e), other = fit(through), None
        if through:
            flat = fit(False)
            alone = max(1., float(noise.link.sum()))                                        # つながった雑音の、何画素で独立な 1 個か
            gain = (float(e @ e) - float(flat[2] @ flat[2])) / alone / max(1., float((e @ e) / max(1, (sig < 1e5).sum())))
            (p, J, e), other = (flat, None) if gain > 9 else ((p, J, e), None if gain < -9 else flat[0])      # はっきり合う方。決められない時は球とみて、板だった時との差を誤差に足す
        n = d.size
        inv = np.linalg.pinv(J.T @ J)
        C = inv @ (noise_through(J[:n].reshape(*d.shape, -1), noise.link) + J[n:].T @ J[n:]) @ inv
        area = float(np.pi * np.exp(p[3] + p[4]))
        sd = area * float(np.sqrt(max(0., C[3, 3] + C[4, 4] + 2 * C[3, 4])))
        rest = float((e[:n] ** 2)[(sig < 1e5).ravel()].mean())
        sd *= max(1., np.sqrt(rest))
        if other is not None:
            sd = float(np.hypot(sd, .6 * abs(area - np.pi * np.exp(other[3] + other[4]))))
        high = float(p[0])
        if sd > CLEAR * area or p[0] <= 0:                                            # ぼけより小さい。面積と濃さは分けられず、積だけが分かる
            return {"product": [total, None], "most": round(max(float(np.pi * (2 * s) ** 2), min(area + 2 * sd, float(near.sum()))), 3), "why": "ぼけと同じくらい小さいので、大きさと濃さを分けられない"}
    if area <= 0:
        return {"why": "差が弱い"}
    cut = float(body.sum())                                                           # 半分の高さで切った広さ。中に文字や縁取りがあると、上の二つの測り方は大きく外れる
    if deep.sum() >= 9 and not through and abs(high) > CLEAN * float(noise.sigma[box].mean()) and abs(area - cut) > max(3 * sd, APART * cut):
        around = float((body & ~ndimage.binary_erosion(body)).sum())
        area, sd = cut, float(np.hypot(.3 * around, .1 * cut))
    return {"area": [area, sd], "diameter": [2 * np.sqrt(area / np.pi), sd / np.sqrt(np.pi * area)], "high": high}


def noise_through(J, link):
    """Jᵀ Σ J：J（高さ, 幅, 数）は雑音 1 に直した物"""
    f = np.stack([cv2.filter2D(J[..., k], cv2.CV_64F, link, borderType=cv2.BORDER_CONSTANT) for k in range(J.shape[-1])], -1)
    return np.einsum("hwi,hwj->ij", J, f)


# ── 線 ─────────────────────────────────

def _spine(m, D):
    """線の真ん中を通る道（y, x）。画素のつながりの中の、いちばん長い道を、なめらかにした物"""
    q = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lab, n = ndimage.label(q, np.ones((3, 3)))
    if n > 1:                                                                         # 途切れた線は、すき間をつなぐ
        q = cv2.morphologyEx(np.pad(q.astype(np.uint8), 12), cv2.MORPH_CLOSE, disc(10))[12:-12, 12:-12] > 0
        lab, n = ndimage.label(q, np.ones((3, 3)))
        q = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    at = np.stack(np.nonzero(q), 1)
    if not 8 < len(at) < 60000:
        return None
    no = -np.ones(q.shape, int)
    no[q] = np.arange(len(at))
    soft = cv2.GaussianBlur(np.maximum(D, 0).astype(np.float32), (0, 0), 1.)
    cost = 1 / (soft[q] / (np.quantile(soft[q], .9) + 1e-9) + .15)                      # 濃い所ほど通りやすい
    I, K, V = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a, b = no[:q.shape[0] - dy, max(0, -dx):q.shape[1] - max(0, dx)], no[dy:, max(0, dx):q.shape[1] - max(0, -dx)]
        ok = (a >= 0) & (b >= 0)
        I.append(a[ok]), K.append(b[ok]), V.append(np.hypot(dy, dx) * .5 * (cost[a[ok]] + cost[b[ok]]))
    G = sparse.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(K))), shape=(len(at),) * 2).tocsr()
    far = lambda k: (lambda r: (np.where(np.isfinite(r[0]), r[0], -1), r[1]))(dijkstra(G, directed=False, indices=k, return_predecessors=True))        # noqa: E731
    a = int(np.argmax(far(0)[0]))
    d, back = far(a)
    k, way = int(np.argmax(d)), []
    while k >= 0:
        way.append(k)
        k = back[k]
    return at[way].astype(float)


def _even(p, step=1.):
    l = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.arange(0, l[-1], step)
    return np.stack([np.interp(t, l, p[:, k]) for k in (0, 1)], 1)


def _smooth(p, s):
    """道をなめらかに（端は、傾きを保って延ばしてからならす）"""
    n = int(3 * s) + 1
    n = min(n, len(p) - 1)
    q = np.concatenate([2 * p[0] - p[n:0:-1], p, 2 * p[-1] - p[-2:-n - 2:-1]])
    return ndimage.gaussian_filter1d(q, s, axis=0)[n:n + len(p)]


def _road(d, m, p, window, t, full, rough):
    """弱い線の道：線らしい続き方のうち、差がいちばんよく説明できる道と両端を、全体から一度に選ぶ（1 歩ずつ寄せると、弱い線では途中でそれる）。
    1 歩の点数は「線がある」と「無い」の確からしさの比。線がもう無い所へ延ばすと点が減るので、端もここで決まる"""
    ways, step = 48, 3.
    angle = np.arange(ways) * 2 * np.pi / ways
    half = int(np.ceil(np.hypot(t[-1], step / 2))) + 1
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    near = ndimage.distance_transform_edt(~m) < 60
    gain = np.empty((ways, *d.shape), np.float32)
    for k in range(ways // 2):
        c, s = np.cos(angle[k]), np.sin(angle[k])
        along, side = x * c + y * s, x * -s + y * c
        g = np.interp(side, t, window, left=0, right=0) * np.clip(step / 2 + .5 - np.abs(along), 0, 1)
        g *= window.sum() * step / g.sum()                                              # 横切りの合計 × 1 歩の長さ、にそろえる
        run = cv2.filter2D(d.astype(np.float32), -1, g.astype(np.float32), borderType=cv2.BORDER_CONSTANT) / full
        gain[k] = gain[k + ways // 2] = np.where(near, (run - .5 * step) / rough ** 2, -1e3)
    turns = (-1, 0, 1)
    score, from_, best = gain.copy(), [], (-np.inf,)
    for no in range(int(3 * max(d.shape) / step)):
        top = float(score.max())
        if top > best[0]:
            best = top, no, np.unravel_index(int(score.argmax()), score.shape)
        elif top < best[0] - 40 / min(1., rough ** 2) or no > best[1] + 12:
            break
        moved = [cv2.warpAffine(score[k], np.float32([[1, 0, step * np.cos(angle[k])], [0, 1, step * np.sin(angle[k])]]), d.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=-1e3) for k in range(ways)]
        way = np.empty(score.shape, np.int8)
        for k in range(ways):                                                          # 向きごとに、左へ曲がる・まっすぐ・右へ曲がる、のどれから来るのが一番良いか
            up = moved[(k + 1) % ways] - TURN
            way[k] = moved[k] > up
            np.maximum(up, moved[k], out=up)
            right = moved[k - 1] - TURN
            np.copyto(way[k], 2, where=right > up)
            np.maximum(up, right, out=up)
            np.copyto(way[k], FRESH, where=up <= 0)                                    # 前からつなぐより、ここから始める方が良い
            np.add(gain[k], np.maximum(up, 0, out=up), out=score[k])
        from_.append(way)
    k, yy, xx = best[2]
    yy, xx, road = float(yy), float(xx), []
    road.append((yy, xx))
    for no in range(best[1] - 1, -1, -1):
        c = from_[no][k, int(np.clip(round(yy), 0, d.shape[0] - 1)), int(np.clip(round(xx), 0, d.shape[1] - 1))]
        if c == FRESH:
            break
        k = (k - turns[c]) % ways
        yy, xx = yy - step * np.sin(angle[k]), xx - step * np.cos(angle[k])
        road.append((yy, xx))
    road = _even(np.float64(road)) if len(road) > 3 else p
    gap = np.sqrt(((p[:, None] - road[None]) ** 2).sum(-1)).min(1)
    return road if len(road) >= .5 * len(p) and (gap < 5).mean() > .5 else p           # 別の線へ乗り移っていたら、元の道に戻す


class _Line:
    """線 m の、幅と長さを測る道具：線に沿った道 p と、道を横切る細い窓"""

    def __init__(self, D, m, noise: Noise, use, blur, p, box):
        (self.s, self.vague), self.noise = blur, noise
        self.d, self.on, self.ok = np.where(use[box], D[box], 0).astype(float), m[box], use[box]
        self.thick = thick = self.on.sum() / max(1., len(p))
        self.p = _even(p)
        self.poly = ndimage.spline_filter(self.d, order=3)
        T = thick / 2 + 3.5 * self.s + 2
        self.t = t = np.arange(-T, T + .01, .5)                                             # 横切る向きの場所
        self.more = int(np.ceil(4 * self.s + 6))                                            # 両端の外を、どこまで見るか
        self.window = np.exp(-(t / (thick / 2 + 1.5 * self.s)) ** 2 / 2)
        self.back = 1 + (self.s ** 2 + thick * thick / 12) / (1.5 * self.s + thick / 2) ** 2      # 窓を掛けた重心は、真ん中へ縮む。その分を戻す
        self.sig = float(median(noise.sigma[box][self.on]))

    def cross(self, p, k):
        """道 p の各点での (横切る向き, 点と点の間, 横切りの値)。k：3 なら差の値、1 なら見えているか"""
        n = np.gradient(p, axis=0)
        long = np.hypot(*n.T)
        n = np.stack([-n[:, 1], n[:, 0]], 1) / np.maximum(long, 1e-9)[:, None]
        at = [p[:, j, None] + n[:, j, None] * self.t for j in (0, 1)]
        return n, long, ndimage.map_coordinates(self.poly if k == 3 else self.ok.astype(float), at, order=k, prefilter=False, mode="constant")

    def settle(self) -> bool:
        """道を、線の真ん中へ寄せて、両端の外まで延ばす。線が見えなければ False"""
        s, t, window = self.s, self.t, self.window
        p, link = _even(_smooth(self.p, 4.)), float(self.noise.link.sum())
        rough_run = self.sig * np.sqrt(link * (window ** 2).sum() * .5) / .5                        # 横切り 1 本の合計の、雑音
        rough_mid = self.sig * np.sqrt(link * ((window * t) ** 2).sum() * .5) / .5 * self.back      # 重心 × 合計 の、雑音
        full = float(median((self.cross(p, 3)[2] * window).sum(1)))
        if full <= 0:
            return False
        if rough_run > EASY * full:                                                        # はっきりした線は、背骨がもう道の上にある。全体から選び直すのは、弱い線だけ
            p = _road(np.where(self.ok, self.d, 0), self.on, p, window, t, full, max(rough_run / full, .15))
        self.shake = 0.
        for _ in range(6):                                                                 # 横切りの重心と「線は急に曲がらない」を両方満たす道へ、寄せる
            n, _, P = self.cross(p, 3)
            off = np.clip((P * window * t).sum(1) / full * self.back, -3, 3)
            off = np.where(self.cross(p, 1)[2].min(1) > .99, off, 0)
            slack = max(rough_mid / full, .05)
            bend = np.zeros(len(p))
            bend[1:-1] = ((p[2:] - 2 * p[1:-1] + p[:-2]) * n[1:-1]).sum(1)
            W = np.diff(np.eye(len(p)), 2, axis=0) / BENDS
            inv = np.linalg.inv(np.eye(len(p)) / slack ** 2 + W.T @ W)
            u = inv @ (off / slack ** 2 - W.T @ (bend[1:-1] / BENDS))
            self.shake = float(np.sqrt(median(np.diag(inv))))                              # それでも残る、道のぶれ
            p = _even(p + n * np.clip(u, -1.5, 1.5)[:, None])
            if np.abs(u).max() < .02:
                break
        a, b = (q / np.hypot(*q) for q in (p[0] - p[min(6, len(p) - 1)], p[-1] - p[-min(7, len(p))]))
        k = np.arange(1, self.more + 1)[:, None]
        self.p = p = np.concatenate([(p[0] + a * k)[::-1], p, p[-1] + b * k])
        self.n, self.long, self.P = self.cross(p, 3)
        self.sees = self.cross(p, 1)[2] > .99
        mid, away = np.arange(len(p)), self.more + 2 * s
        self.mid = (mid > away + 1) & (mid < len(p) - away - 2) & self.sees.all(1)          # 端の丸みの入らない所
        return self.mid.sum() >= 6

    def _whiten(self):
        """横切りの平均の、つながった雑音を外す行列（同じ形の横切りの平均を、つながった雑音で見る）"""
        t, n = self.t, self.n[len(self.p) // 2]
        u = np.float64([-n[1], n[0]])
        lag = lambda a: ndimage.map_coordinates(self.noise.link, [LAG + a[0], LAG + a[1]], order=1, prefilter=False, mode="constant")               # noqa: E731
        sums = lambda tau: sum(lag((np.atleast_1d(tau) * n[0] + q * u[0], np.atleast_1d(tau) * n[1] + q * u[1])) for q in np.arange(-LAG, LAG + 1))      # noqa: E731
        cov = np.maximum(sums((t[:, None] - t[None]).ravel()).reshape(len(t), len(t)), 0) * self.sig * self.sig / self.mid.sum()
        cov += (MODEL * float(self.P[self.mid].mean(0).max())) ** 2 * np.exp(-(t[:, None] - t[None]) ** 2 / 2 / (.7 * self.s) ** 2)
        w, U = np.linalg.eigh(cov + np.eye(len(t)) * .05 * cov[0, 0])                         # くせのある雑音では、つながりの表が、ありえない表（負の分散）になる事がある
        return (U / np.sqrt(np.maximum(w, .01 * w.max()))).T

    def width(self) -> dict | None:
        """横切りの平均に「ぼけた帯」を当てはめた、幅と濃さ"""
        s, t, L, prof = self.s, self.t, self._whiten(), self.P[self.mid].mean(0)

        def band(q):
            g = np.hypot(q[3], self.shake)
            return q[0] * (ndtr((t - q[1] + np.exp(q[2]) / 2) / g) - ndtr((t - q[1] - np.exp(q[2]) / 2) / g)) + q[4]
        high = float(prof.max())
        if high <= 0:
            return None
        best = None
        for w0 in (.6 * s, 2 * s, max(self.thick, 3 * s)):
            first = [high * (1 + s / w0), 0., np.log(w0), s, 0.]
            got = _solve(lambda v: L @ band(v), first, L @ prof, {3: (s, self.vague), 2: (np.log(2 * s), 2.5)}, 1.)
            if best is None or got[2] @ got[2] < best[2] @ best[2]:
                best = got
        q, J, e = best
        C = np.linalg.pinv(J.T @ J) * max(1., float((e[:len(t)] ** 2).mean()))
        width, wsd = float(np.exp(q[2])), float(np.exp(q[2]) * np.sqrt(C[2, 2]))
        out = {"amount": float(q[0] * np.exp(q[2]))}                                        # 幅 × 濃さ（こちらは、細くても確か）
        if wsd > CLEAR_LINE * width:
            vals = np.linspace(.05, max(6 * s, 3 * width), 60)                              # 当てはまりが、いちばん良い所から 4（2 標準偏差）悪くなるまで
            cost = []
            for v in vals:
                r = _solve(lambda z: L @ band([z[0], z[1], np.log(v), z[2], z[3]]), [out["amount"] / v, q[1], q[3], q[4]], L @ prof, {2: (s, self.vague)}, 1., 8)
                cost.append(float(r[2] @ r[2]))
            fine = vals[np.array(cost) < min(cost) + 4]
            out["width_most"] = round(float(fine.max()), 3)
        else:
            out["width"] = [width, wsd]
            out["high"] = float(q[0])
        self.core, self.level = np.abs(t - q[1]) < max(width, self.thick / 2) / 2 + 1.2 * s, q[4]
        return out

    def length(self) -> list | None:
        """横切りの合計が、半分に落ちる所から所までの (長さ, 誤差)。端が見えなければ None"""
        s, more, core = self.s, self.more, self.core
        if not core.any():
            return None
        run = np.where(self.sees[:, core].all(1), (self.P[:, core] - self.level).mean(1), np.nan)
        l = np.concatenate([[0], np.cumsum(.5 * (self.long[1:] + self.long[:-1]))])
        seen = np.isfinite(run)
        if not seen[:3].all() or not seen[-3:].all() or seen.mean() < .95:
            return None
        link = self.noise.link
        calm = np.concatenate([run[:max(4, more // 2)], run[-max(4, more // 2):]])
        dev = max(float(np.nanstd(calm)), .3 * self.sig * np.sqrt(link.sum() / max(1, core.sum() / 2)))
        ends = lambda q: q[0] * (ndtr((l - q[1]) / s) - ndtr((l - q[2]) / s))                  # noqa: E731
        q, J, e = _solve(lambda v: ends(v)[seen], [float(np.nanmedian(run[self.mid])), l[more], l[-more - 1]], run[seen], {}, dev)
        loud = max(1., float((e ** 2).mean())) * max(1., float(link[LAG].sum()))
        if q[0] <= 0 or q[2] - q[1] < 2 * s or q[1] < 0 or q[2] > l[-1]:
            return None
        marks, wide = [], 0.
        for k, sign in ((1, 1), (2, -1)):                                                  # 端は「ここまで続く」の確からしさで重みを付けた平均。弱い線では、幅が広く出る
            far = np.arange(0., l[-1], .25)
            far = far[np.abs(far - q[k]) < l[-1] / 2]
            cost = [((run[seen] - q[0] * ndtr(sign * (l[seen] - v) / s)) ** 2)[np.abs(l[seen] - q[k]) < l[-1] / 2].sum() / dev ** 2 / loud for v in far]
            w = np.exp(-(np.array(cost) - min(cost)) / 2)
            w /= w.sum()
            marks.append(float(w @ far))
            wide += float(w @ (far - marks[-1]) ** 2)
        if marks[1] - marks[0] < 2 * s:
            return None
        far, sd = marks[1] - marks[0], float(np.sqrt(wide + (.004 * (marks[1] - marks[0])) ** 2))
        on = self.on
        y, x = (np.clip(np.rint(self.p[:, k]).astype(int), 0, on.shape[k] - 1) for k in (0, 1))
        on_way = np.nonzero(cv2.dilate(on.astype(np.uint8), np.ones((3, 3), np.uint8))[y, x])[0]
        rim = cv2.convexHull(np.stack(np.nonzero(on), 1).astype(np.int32))[:, 0].astype(float)
        shown = max(float(l[on_way[-1]] - l[on_way[0]]) if len(on_way) else 0., float(np.sqrt(((rim[:, None] - rim[None]) ** 2).sum(-1).max())))
        if shown > far + 2 * sd + 4 * s:                                                   # 濃さにむらがあり、濃い一部だけに当てはまっている。見えている端から端までを言い、誤差を広く取る
            far, sd = shown, float(np.hypot(sd, min((shown - far) / 2, .15 * shown)))
        return [far, sd]


def line(D, m, noise: Noise, use, blur) -> dict | None:
    """差 D（正の向き）の、線 m の幅と長さ。線と呼べる形でなければ None"""
    box = _room(m, int(np.ceil(6 * blur[0] + 16)), m.shape)
    p = _spine(m[box], np.where(use[box], D[box], 0).astype(float))
    if p is None:
        return None
    one = _Line(D, m, noise, use, blur, p, box)
    if len(one.p) < max(12, 3.5 * one.thick) or not one.settle():
        return None
    out = one.width()
    if out is not None:
        long = one.length()
        out.update({"length": long} if long else {"why": "端が見えない"})
    return out


# ── 動き・成長 ─────────────────────────────────

NOT_BOTH = "前か今の、どちらかにしか無い"


def _bodies(a, b, on, ok, s) -> dict:
    """違う所 on を含む物の、前と今の形（まわりの地との差が、半分より大きい所）。囲めない時・地のむらに埋もれる時は {"why": …}"""
    y, x = np.nonzero(on)
    region = np.zeros(on.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(np.int32(np.stack([x, y], 1))), 1)
    region = region > 0
    fine = [cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.) for v in (a, b)]
    for _ in range(4):
        zone = grow(region, 2.5 * s + .5)
        ring = ok & ~zone & grow(zone, 4)
        if ring.sum() < 20 or zone[0].any() or zone[-1].any() or zone[:, 0].any() or zone[:, -1].any() or (zone & ~ok).any():
            return {"why": "物の形を、丸ごと囲めない"}
        ground = _fill_in((a + b) / 2, ring)
        soft = [v - ground for v in fine]
        most = np.where(np.abs(soft[0]) > np.abs(soft[1]), soft[0], soft[1])[on | (ndimage.binary_erosion(region, iterations=2))]
        sign = 1. if np.sum(most) > 0 else -1.
        high = float(np.quantile(most * sign, .8))
        rough = float(np.std(((a + b) / 2 - ground)[ring]))
        if high < 3 * rough:                                              # 地のむらに埋もれて、物の輪郭が決まらない
            return {"why": "物が、地のむらに埋もれている"}
        shapes = []
        for v in soft:
            lab, _ = ndimage.label((v * sign > .5 * high) & ok)
            hit = np.bincount(lab[grow(on, 1)], minlength=lab.max() + 1)
            hit[0] = 0
            shapes.append(np.isin(lab, np.flatnonzero(hit >= max(3, .3 * hit.max()))) & (lab > 0))
        now = region | shapes[0] | shapes[1]
        if (now == region).all():
            break
        region = now
    if min(q.sum() for q in shapes) < 6:
        return {"why": NOT_BOTH}
    return {"shapes": shapes, "zone": zone, "ground": ground, "fine": fine, "sign": sign, "high": high, "rough": rough}


def _step(v, q, ok, s, sign) -> tuple[float, float] | None:
    """(物 q の縁のすぐ内と外の段差, その ±)。中身全体で測ると、下の地のむらが混ざる。測れる縁が無ければ None"""
    k = max(1.5, 1.6 * s)
    near_in, near_out = ndimage.distance_transform_edt(q), ndimage.distance_transform_edt(~q)
    inner, outer = q & (near_in > k - 1) & (near_in <= k + .5), ~q & (near_out > k) & (near_out <= k + 1.5) & ok
    inner = inner if inner.sum() >= 4 else q & (near_in >= .8 * near_in.max())
    if outer.sum() < 8:
        return None
    full = cv2.GaussianBlur(q.astype(float), (0, 0), s)
    lift = float(full[inner].mean() - full[outer].mean())                            # ぼけで縮んだ段差
    yy, xx = np.nonzero(q)
    way = np.arctan2(*(np.mgrid[:q.shape[0], :q.shape[1]] - np.float64([yy.mean(), xx.mean()])[:, None, None]))
    part = np.int32((way + np.pi) / (2 * np.pi) * 8) % 8                              # 8 方向に分けて、段差のばらつきを見る
    steps = [(v[inner & (part == n)].mean() - v[outer & (part == n)].mean()) * sign / lift for n in range(8) if (inner & (part == n)).any() and (outer & (part == n)).any()]
    return float(np.mean(steps)), float(np.std(steps)) / np.sqrt(max(1, len(steps) - 1))


def _moved(got, sd, wide, s, core) -> dict:
    """動き：前の物だけを取り出し、ずらして今の物に重ねる。合わなければ {"why": …}"""
    shapes, zone = got["shapes"], got["zone"]
    cut = [(v - got["ground"]) * cv2.GaussianBlur(grow(q, 2.2 * s + .5).astype(np.float32), (0, 0), .7) for v, q in zip(got["fine"], shapes)]
    look = ndimage.spline_filter(cut[0], order=3)
    yy, xx = np.mgrid[:zone.shape[0], :zone.shape[1]].astype(float)
    mid = [np.float64([(xx * c * q).sum() / (c * q).sum(), (yy * c * q).sum() / (c * q).sum()]) for c, q in zip(cut, shapes)]
    shifted = lambda q: q[2] * ndimage.map_coordinates(look, [mid[0][1] + (yy - mid[0][1] - q[1]) / q[3], mid[0][0] + (xx - mid[0][0] - q[0]) / q[3]], order=3, prefilter=False)      # noqa: E731
    p, J, e = _solve(shifted, [*(mid[1] - mid[0]), 1., float(np.sqrt(shapes[1].sum() / shapes[0].sum()))], cut[1], {2: (1., .1)}, sd, 15)
    n = zone.size
    e = e[:n].reshape(zone.shape)
    if float(np.sqrt((e[zone] ** 2).mean())) * sd > .2 * core:      # 重ねても合わない。別の物どうしか、一部しか見えていない
        return {"why": "前と今の形が合わず、動きとも成長とも言えない"}
    J, back = J[:n].reshape(*zone.shape, -1), np.linalg.pinv(J.T @ J)
    C = back @ noise_through(J, wide) @ back
    left = np.abs(e)[zone].mean() * sd                                                # 合わせた後に残る分（地のむら・形の違い）
    want = .8 * sd * np.sqrt(max(wide[LAG, LAG], 1e-3))
    err = np.sqrt(np.maximum(np.diag(C)[:2], 0)) * max(1., left / want)
    far = min(float(np.hypot(*p[:2])), float(np.sqrt(shapes[0].sum())) / 2)                 # 動くほど、下の地が変わる。その分だけ、物の形が違って見える
    err = np.hypot(err, .8 * got["rough"] / core * far)
    return {"move": [float(v) for v in p[:2]], "move_error": [float(v) for v in err]}


def _grown(got, sd, wide, s, core, spread) -> dict:
    """面積の変化：前と今の輪郭を、同じ高さで切って比べる。地の起伏は前にも今にも同じだけ入るので、打ち消し合う"""
    fold, level, areas = 4, got["ground"] + got["sign"] * core / 2, []
    for v, q in zip(got["fine"], got["shapes"]):
        up = cv2.resize(((v - level) * got["sign"]).astype(np.float32), None, fx=fold, fy=fold, interpolation=cv2.INTER_CUBIC) > 0
        up &= cv2.resize(grow(q, 2).astype(np.uint8), None, fx=fold, fy=fold, interpolation=cv2.INTER_NEAREST) > 0
        lab, _ = ndimage.label(up)
        areas.append(float((lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])).sum()) / fold ** 2)
    around = np.sqrt(4 * np.pi * np.mean(areas))                                  # 周の長さ
    wobble = float(sd * np.sqrt(max(wide.sum(), 1e-3)) / core * np.hypot(s, 1.) * 2.5)        # 縁 1 px ぶんの位置の、雑音によるぶれ
    change = areas[1] - areas[0]
    shift = (got["rough"] / core + spread) * 2.5 * np.hypot(s, 1.) / 2                    # 切る高さのあいまいさで動く縁の位置。前と今の周の差にだけ効く
    return {"area_change": [change, float(np.sqrt(2 * around * wobble ** 2 + (shift * change / max(np.sqrt(areas[0] / np.pi), 1.)) ** 2 + (.02 * change) ** 2))],
            "area_before": [areas[0], float(np.hypot(shift * around, .1 * around))]}


def whole(A, B, m, noise: Noise, use, blur) -> dict:
    """前にも今にもある物：m（違う所。両側に分かれていてよい）を含む物を、前と今の絵で丸ごと囲み、動いた量と、面積の変化。
    どちらかの絵に物が見えなければ {"why": …}"""
    s, _ = blur
    for away in (int(np.ceil(6 * s + 12 + .6 * np.sqrt(m.sum()))), 60):                    # 囲めなければ、一度だけ広く取り直す
        big = _room(m, away, m.shape)
        a, b, ok = A[big], B[big], use[big]
        got = _bodies(a, b, m[big], ok, s)
        if got.get("why") != "物の形を、丸ごと囲めない":
            break
    if "why" in got:
        return got
    # 本物の物なら、縁がぼけの分だけで落ちる。背景のゆるいむらは、縁がなだらか
    steps = [_step(v, q, ok, s, got["sign"]) for v, q in zip((a, b), got["shapes"])]
    if None in steps or min(v for v, _ in steps) < .5 * got["high"]:
        return {"why": NOT_BOTH}
    core, spread = float(np.mean([v for v, _ in steps])), float(np.hypot(*(e for _, e in steps))) / np.sqrt(2)
    sd, wide = np.sqrt(noise.sigma[big].mean() ** 2), _soften(noise.link)
    out = _moved(got, sd, wide, s, core)
    if "why" not in out and min(ndimage.distance_transform_edt(q).max() for q in got["shapes"]) > 1.6 * s:
        out.update(_grown(got, sd, wide, s, core, spread / core))
    return out


def apart(A, R, old, new, noise: Noise, use, blur) -> dict | None:
    """離れて動いた物（元の所と来た所が重ならない）：差の絵だけで、元の形（逆向きの差）をずらして、来た所に重ねる。地のむらは入らない"""
    s, _ = blur
    zones = []
    for m in (old, new):
        box = _room(m, int(np.ceil(4 * s + 8)), m.shape)
        z = grow(m[box], 2.2 * s + .5)
        if (z & ~use[box]).any():
            return None
        zones.append((box, z))
    whole_old, whole_new = (np.zeros(old.shape, bool) for _ in range(2))
    whole_old[zones[0][0]], whole_new[zones[1][0]] = zones[0][1], zones[1][1]
    gap = ndimage.distance_transform_edt(~old)[new].min()
    if (whole_old & whole_new).any() or gap < 4.4 * s + 1 + .2 * np.sqrt(max(old.sum(), new.sum())):      # すれすれの時は、向き合う縁どうしが混ざっている
        return None
    # 二つの真ん中に、前の絵で物があるなら、離れた二つではなく、重なったまま動いた一つの物の両端が見えている
    ends = [np.float64([q.mean() for q in np.nonzero(m)]) for m in (old, new)]
    around = [(box, use[box] & ~z & ~(whole_old | whole_new)[box]) for box, z in zones]
    if min(r.sum() for _, r in around) < 12:
        return None
    calm = cv2.GaussianBlur(A.astype(np.float32), (0, 0), 1.5)
    ground = np.mean([median(calm[box][r]) for box, r in around])
    y, x = np.int32(np.rint(np.mean(ends, 0)))
    if abs(calm[y, x] - ground) > .4 * abs(median(R[old])):
        return None
    soft = cv2.GaussianBlur(R.astype(np.float32), (0, 0), 1.)
    cut = []
    for (box, z), sign in zip(zones, (-1, 1)):
        ring = use[box] & ~z & ~(whole_old | whole_new)[box]
        if ring.sum() < 12:
            return None
        cut.append(sign * (soft[box] - float(median(soft[box][ring]))) * cv2.GaussianBlur(z.astype(np.float32), (0, 0), .7))
    if min(c.sum() for c in cut) <= 0:
        return None
    mids = []
    for c, (box, z) in zip(cut, zones):
        yy, xx = np.nonzero(z)
        w = np.maximum(c[z], 0)
        mids.append(np.float64([(xx * w).sum() / w.sum(), (yy * w).sum() / w.sum()]))
    look = ndimage.spline_filter(cut[0], order=3)
    yy, xx = np.mgrid[:cut[1].shape[0], :cut[1].shape[1]].astype(float)
    draw = lambda q: q[2] * ndimage.map_coordinates(look, [yy - q[1], xx - q[0]], order=3, prefilter=False)      # noqa: E731
    box = zones[1][0]
    sd = float(noise.sigma[box].mean())
    p, J, e = _solve(draw, [*(mids[1] - mids[0]), 1.], cut[1], {2: (1., .1)}, sd, 15)
    J = J[:cut[1].size].reshape(*cut[1].shape, -1)
    back = np.linalg.pinv(J.T.reshape(3, -1) @ J.T.reshape(3, -1).T)
    C = 2 * back @ noise_through(J, _soften(noise.link)) @ back                           # 2：元の形の方にも、同じだけ雑音がある
    rest = np.abs(e[:cut[1].size].reshape(cut[1].shape))[zones[1][1]].mean() / (.8 * np.sqrt(2 * max(_soften(noise.link)[LAG, LAG], 1e-3)))
    if rest > 2:                                                                    # 形が合わない。物の一部だけが見えている（元の所と来た所が重なっていた）
        return None
    (y0, x0), (y1, x1) = ((b[0].start, b[1].start) for b, _ in zones)
    return {"move": [float(p[0] + x1 - x0), float(p[1] + y1 - y0)], "move_error": [float(np.sqrt(max(C[k, k], 0)) * max(1., rest)) for k in (0, 1)]}


def _soften(link):
    """1 px のならしを、両方の絵に掛けた後の、雑音のつながり"""
    g = np.exp(-(np.arange(-LAG, LAG + 1) ** 2) / 4.)
    g = np.outer(g, g)
    return cv2.filter2D(link, cv2.CV_64F, g / g.sum(), borderType=cv2.BORDER_CONSTANT)


def _fill_in(v, ring):
    """物の下の地：まわりから、なだらかに（二次の面）"""
    y, x = np.mgrid[:v.shape[0], :v.shape[1]].astype(float)
    y, x = (y - y.mean()) / v.shape[0], (x - x.mean()) / v.shape[1]
    T = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    k = np.linalg.solve(T[ring].T @ T[ring] + 1e-6 * ring.sum() * np.eye(6), T[ring].T @ v[ring])
    return T @ k


# ── 答えに付ける ─────────────────────────────────

def _say(v, e, n=3):
    return [round(float(v), n), round(float(max(e, 10. ** -n)), n)]


class Sizes:
    """compare の答えの一つずつに "size" を足す。B：調べる絵、R：明るさとずれを合わせた後の差（どれも 高さ×幅×色）"""

    def __init__(self, first, B, R, sig, use, numbers, spacing, place_error=0., through=False, loose=False):
        """first：明るさは合わせ、なだらかなずれは直していない基準。直すと、動いた物を少し追いかけてしまうので、物の動きと形はこちらで測る。loose：基準が別の物どうしの平均で、同じ物の前の姿ではない"""
        self.A, self.B, self.R, self.sig, self.use, self.numbers = first, B, R, sig, use, numbers
        self.px = float(np.sqrt(spacing[0] * spacing[1])) if spacing else None
        self.square = bool(spacing) and abs(spacing[0] / spacing[1] - 1) < .005             # 縦横の間隔が違う絵では、長さは向きによって変わるので、mm では面積だけを言う
        self.place_error, self.kit, self.through, self.loose = place_error, {}, through, loose
        self.calm = use & (cv2.dilate((numbers > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        self.able = self.calm.sum() >= 400

    def tools(self, way):
        """色のある絵は、変わった向きの 1 色に直す"""
        key = tuple(np.round(way, 3))
        if key not in self.kit:
            a, b, r = ((v @ way).astype(float) for v in (self.A, self.B, self.R))
            z = np.sqrt(((self.sig * way) ** 2).sum(-1))
            q = np.where(self.use, r / z, 0)
            k = max(.3, 1.4826 * float(median(np.abs(q[self.calm]))))
            sd = float(median(z[self.calm])) * k
            self.kit[key] = a, b, r, Noise(z * k, link_of(q / k, self.calm)), [blur_of(v, self.use, sd) for v in (a, b)]
        return self.kit[key]

    def put(self, rows) -> None:
        for n, c in enumerate(sorted(rows, key=lambda c: -c["strength"]) if self.able else []):
            if n >= MANY:
                c["size"] = {"why": "違う所が多いので、強い順に測り、ここは測っていない"}
                continue
            try:
                got = self._one(c)
                if not np.isfinite(np.concatenate([np.ravel(np.float64(q)) for k, v in got.items() if k != "why" for q in (v if isinstance(v, (list, tuple)) else [v])] or [[0.]])).all():
                    got = {"why": "ノイズのくせが強く、誤差を言えないので、大きさも言わない"}
            except Exception as e:                                                       # 測る部品がどう転んでも、見つけた違いは必ず残す。理由は答えに書く
                got = {"why": phrase("測れなかった（{0}：{1}）", type(e).__name__, e)}
            if self.px:
                for k, n in (("area", 2), ("area_change", 2), ("area_before", 2), ("diameter", 1), ("width", 1), ("length", 1)):
                    if k in got and (n == 2 or self.square):
                        got[k + ("_mm2" if n == 2 else "_mm")] = _say(got[k][0] * self.px ** n, got[k][1] * self.px ** n, 4)
                if "move" in got and self.square:
                    got["move_mm"] = [[round(v * self.px, 4) for v in got["move"][0]], round(got["move"][1] * self.px, 4)]
                if "width_most" in got and self.square:
                    got["width_most_mm"] = round(got["width_most"] * self.px, 4)
            c["size"] = got

    def _one(self, c) -> dict:
        d = np.atleast_1d(np.float64(c["difference"]))
        if not np.linalg.norm(d):
            return {"why": "差が弱い"}
        if not (self.numbers == c["no"]).any():
            return {"why": "ほかの違いに、すっかり重なっている"}
        if c.get("px", 0) > BROAD * self.numbers.size:
            return {"why": "画像の半分より広いので、大きさは測らない"}
        way = d / np.linalg.norm(d)                                                   # 差は、いつも正の向きに見る
        a, b, r, noise, blurs = self.tools(way)
        mates = [q for q in (c["no"], c.get("to"), c.get("came_from")) if q]
        pair = (c["no"], c["to"]) if "to" in c else (c["came_from"], c["no"]) if "came_from" in c else None
        got = apart(a, r, *(self.numbers == k for k in pair), noise, self.use, blurs[1]) if pair else None
        got = got or ({} if self.loose else whole(a, b, np.isin(self.numbers, mates), noise, self.use, blurs[1]))
        if "move" in got:
            out = {"move": [[round(v, 3) for v in got["move"]], round(float(np.hypot(np.hypot(*got["move_error"]) / np.sqrt(2), self.place_error)), 3)]}
            return {**out, **{k: _say(*got[k]) for k in ("area_change", "area_before") if k in got}}
        m = self.numbers == c["no"]
        blur = blurs[0 if c["kind"] == "消えた" else 1]
        r = b - a if c["kind"] == "消えた" else r
        one = line(r, m, noise, self.use, blur) or lump(r, m, noise, self.use, blur, self.numbers > 0, self.through)
        return {k: _say(*v) if k in ("area", "diameter", "width", "length") else v for k, v in one.items() if k in ("area", "diameter", "width", "length", "width_most", "why", "most")}


def tell(size: dict | None) -> list:
    """"size" を、人が読む [見出し, 文] の並びに。± は 2 倍にして「ほぼこの中」の幅で書く"""
    out, size = [], size or {}
    n = lambda v, e: f"{v:.{max(0, min(4, 1 - int(np.floor(np.log10(max(2 * e, 1e-4))))))}f}"                                  # noqa: E731　誤差の 2 桁目まで

    def one(name, key, unit, mm, sign=""):
        if key not in size:
            return
        v, e = size[key]
        text = phrase("{0}{1} ± {2} {3}", sign if v > 0 else '', n(v, e), n(2 * e, e), unit)
        if key + mm in size:
            w, f = size[key + mm]
            text += phrase("（{0}{1} ± {2} {3}）", sign if w > 0 else '', n(w, f), n(2 * f, f), 'mm²' if mm == '_mm2' else 'mm')
        out.append([name, text])
    if "move" in size:
        (x, y), e = size["move"]
        far = float(np.hypot(x, y))
        text = phrase("{0} ± {1} px", n(far, e), n(2 * e, e))
        if "move_mm" in size:
            text += phrase("（{0} ± {1} mm）", n(float(np.hypot(*size['move_mm'][0])), size['move_mm'][1]), n(2 * size['move_mm'][1], size['move_mm'][1]))
        out.append(["動いた量", text if far > 2 * e else phrase("誤差の中（{0} px より小さい）", n(2 * e, e))])
    if "area_change" in size and abs(size["area_change"][0]) <= 2 * size["area_change"][1]:
        out.append(["面積の変化", phrase("誤差の中（{0} px² より小さい）", n(2 * size['area_change'][1], size['area_change'][1]))])
    else:
        one("面積の変化", "area_change", "px²", "_mm2", "+")
    one("前の面積", "area_before", "px²", "_mm2")
    one("面積", "area", "px²", "_mm2")
    one("直径（同じ面積の円）", "diameter", "px", "_mm")
    one("長さ", "length", "px", "_mm")
    one("幅", "width", "px", "_mm")
    if "width_most" in size:
        out.append(["幅", phrase("{0:.1f} px", size['width_most']) + (phrase("（{0:.3g} mm）", size['width_most_mm']) if "width_most_mm" in size else "") + " 以下（細いか弱いため、これ以上は言えない）"])
    if "most" in size:
        out.append(["面積", phrase("{0:.0f} px² 以下（画像のぼけと同じくらい小さく、これ以上は言えない）", size['most'])])
    return out
