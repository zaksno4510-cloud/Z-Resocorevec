"""面くらべ：なめらかな一つの面だけが写った絵から、まわりと違う筋・点・しみを見つける。前の絵も、良品の写真も要らない。

  地      ゆるい明るさの移り変わり（照明・面の丸み）を、なだらかな網で当てはめる。外れた所（傷）には引かれない
  比べる   地を「前の絵」とみなして、ふつうの比較（compare）に渡す。だから、名前・大きさ・理由・図は、比較と同じ物が出る
  見分ける  面にもとからある模様（ざらつき・気泡）だけで、この強さが 1 枚に何回出るかを、升目ごとの一番強い所の並びから見積もり、確か・候補・ふだんの模様に分ける

一枚の中だけを見るので、もとからある一つだけの模様や印刷も「まわりと違う所」になる。それが傷かどうかは、人が見る。
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL, rarity as RA, windows as WI
from .base import CompareError, Rules, prepare
from .compare import compare as pair
from .kit import curl, knots
from .places import spots
from .read import Picture

NODES = 5                    # 地の網：絵の長い辺を、いくつに分けるか
LOOK = 160                   # px：地は、長い辺をこの大きさに縮めて当てはめる
TILE = 40                    # px：面の模様の強さを見る、升目
EVEN = 3.                    # ざらつきの強さが、場所によってこの倍より違う絵は、一つの面とは言わない（塗装・金属・樹脂・コンクリートは 1.5 まで、部品の並ぶ絵や鋳物は 5 から上）
KINDS = 10                   # 窓 37 個の、別々に数える分
SURE, MAYBE = .05, 2.        # 面の模様だけで、この強さが 1 枚に何回出るか。これより少なければ「確か」・「候補」。多ければ、ふだんの模様（灰）
SAME, FELLOWS = 1.3, 4       # 強さがこの倍までなら、同じくらいとみなす。同じくらいの所がほかにこれだけあれば、もとからある物（気泡など）かもしれないので候補に
CLEAR = 2.                   # 面の模様だけで 1 枚に 1 回出る強さの、この倍を超えたら、似た所がいくつあっても「確か」
GRAIN = 128                  # px：面の模様の、周波数ごとの強さを見る升目
CLIP = 6.                    # ざらつきの何倍かで、飛び抜けた所をここまでに抑えてから、模様を見る
NEAR, MOST = 6, 12           # px：もう見つけた所から、これより離れた所だけを足す。足す数の上限


def ground(v, miss) -> np.ndarray:
    """ゆるい明るさの移り変わり（高さ, 幅, 色）"""
    h, w, C = v.shape
    k = min(1., LOOK / max(h, w))
    H, W = max(8, int(round(h * k))), max(8, int(round(w * k)))
    far = max(H, W) / NODES
    ok = cv2.resize(np.float32(~miss), (W, H), interpolation=cv2.INTER_AREA)
    X, Y = knots(np.arange(W), far, W), knots(np.arange(H), far, H)
    T, use = (Y[:, None, :, None] * X[None, :, None, :]).reshape(H * W, -1), ok.ravel() > .5
    ny, nx = Y.shape[1], X.shape[1]
    D = curl(ny, nx)
    soft, A, out = .3 * D.T @ D + 1e-6 * np.eye(ny * nx), T[use], np.empty_like(v)
    full = [knots((np.arange(n) + .5) * m / n - .5, far, m) for n, m in ((h, H), (w, W))]                    # 元の大きさで網を計算し直す（縮めた絵を引き伸ばすと、段が付く）
    for c in range(C):
        b = (cv2.resize(np.where(miss, 0, v[..., c]).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) / np.maximum(ok, 1e-6)).ravel()[use].astype(np.float64)
        weigh = np.ones(len(b))
        for _ in range(20):
            co = np.linalg.solve((A * weigh[:, None]).T @ A + soft, (A * weigh[:, None]).T @ b)
            e = b - A @ co
            s = 4 * (1.4826 * float(np.median(np.abs(e))) + 1e-9)
            weigh, was = np.where(np.abs(e) < s, (1 - (e / s) ** 2) ** 2, 0), weigh
            if np.abs(weigh - was).max() < .02:
                break
        out[..., c] = full[0] @ co.reshape(ny, nx) @ full[1].T
    return out


def compare(p: Picture, rules: Rules | None = None) -> dict:
    """なめらかな面の絵 p の中の、まわりと違う所。答えの形は、比較（compare.compare）と同じ。違う所の plain は、面の模様との見くらべ"""
    v, miss = prepare(p)
    v = np.where(miss[..., None], 0, v).astype(np.float32)
    g = ground(v, miss) if (~miss).sum() >= 400 else v
    if _uneven(v - g, ~miss, .3 * p.step) > EVEN:
        raise CompareError("なめらかな一つの面ではありません")
    ref = Picture(np.float32(g if p.stored.ndim == 3 else g[..., 0]), unit=p.unit, spacing=p.spacing, missing=miss if miss.any() else None, colours=p.colours, inverted=p.inverted, name="まわりから作った、なだらかな地", ratio=p.ratio)
    rules = replace(rules or Rules(), tilt=False, bend=False, turned=False, light="keep", focus=False, waver=False, loose=False)
    got = pair(ref, p, rules, laid=AL.Laid(np.float64([[1, 0, 0], [0, 1, 0]]), "そのまま", .1, 1.), sift=lambda rows, maybe, d, use, K: sift(rows, maybe, v - g, use))
    if got.pop("place_matters", None):
        got["why"] = "なめらかな一つの面ではありません"
    return got


def _uneven(R, use, least) -> float:
    """面のざらつきの強さが、絵の場所でどれだけ違うか（強い方から 1 割の升目 ÷ 弱い方から 1 割の升目）。筋や点は、升目の真ん中の値には効かない。least：これより小さいざらつきは、値の丸めと区別できない"""
    rough = np.array([[np.hypot(1.4826 * np.median(np.abs(R[t][use[t]]), 0), least + 1e-9)] for t in _tiles(use)])
    return float(np.max(np.quantile(rough, .9, 0) / np.quantile(rough, .1, 0))) if len(rough) else 1.


def sift(rows, maybe, R, use) -> tuple[list, list, list]:
    """見つけた所を、(確か, 候補, ふだんの模様) に分ける。比較では弱くて出なかった所も、面の模様の強さで割ってから見て、足す。R は地との差"""
    face = Face(R, use)
    out, many = ([], [], []), [(r, any(r is s for s in rows)) for r in rows + maybe]
    many += [(r, True) for r in face.more([r["where"] for r, _ in many], R)]
    for r, _ in many:
        times, chance = face.told(r["where"])
        r["more"] = {"plain": {"times": round(times, 2), "chance": float(f"{max(chance, RA.FLOOR):.2g}")}, "said": {"plain": chance <= SURE}}
    spot = spots([(x, y, x + w, y + h) for x, y, w, h in (cv2.boundingRect(np.uint8(r["where"])) for r, _ in many)], NEAR)
    for (r, sure), k in zip(many, spot):
        q = r["more"]["plain"]
        q["alike"] = len({j for (s, _), j in zip(many, spot) if j != k and s["more"]["plain"]["times"] >= q["times"] / SAME})
        firm = q["chance"] <= SURE and (q["alike"] < FELLOWS or q["times"] >= CLEAR)
        out[0 if sure and firm else 1 if sure or q["chance"] <= MAYBE else 2].append(r)                      # 比較でははっきり違う所は、ふだんの模様と見分けられなくても、灰色にはせず候補に残す
    return out


class Face:
    """面の模様。大きさの段（周波数）ごとに、その面のふだんの強さで割った差を、窓で見る。ざらつきの大きな波に埋もれた薄い差も、ふだんと違えば浮き上がる"""

    def __init__(self, R, use):
        self.use, (h, w, C) = use, R.shape
        self.Z, pad, seen = _white(R, use), GRAIN // 4, np.float32(use)
        F = np.zeros((len(WINDOWS), h, w), np.float32)
        for c in range(C):
            Z = self.Z[..., c]
            P = _spectrum(Z, use, h + 2 * pad, w + 2 * pad)
            D = np.real(np.fft.ifft2(np.fft.fft2(cv2.copyMakeBorder(Z, pad, pad, pad, pad, cv2.BORDER_REFLECT)) / P)).astype(np.float32)[pad:-pad, pad:-pad] * seen
            for n, many in enumerate(WINDOWS):
                for k in many:
                    q = WI.apply(D, k) / np.sqrt(np.maximum(WI.apply(seen, k ** 2), .3))              # 絵の端では、窓の中の画素が少ない分だけ、割り増す
                    F[n] += (q / max(1.4826 * float(np.median(np.abs(q[use]))), 1e-9)) ** 2
        self.F = np.where(use, np.sqrt(F), 0)
        self.line = [_usual(q, use) for q in self.F]          # 窓ごとの、面の模様の強さの並び：(真ん中, 広がり, 升目の数)

    def odds(self, n, x):
        """窓 n の答え x が、面の模様だけで 1 枚に何回出るか"""
        return KINDS * RA.often(x, *self.line[n])

    def told(self, where) -> tuple[float, float]:
        """場所 where の強さ：(面の模様だけで 1 枚に 1 回出る強さの、何倍か, 面の模様だけで、この強さが 1 枚に何回出るか)"""
        x, y, w, h = cv2.boundingRect(np.uint8(where))
        box = np.s_[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
        wide = cv2.dilate(np.uint8(where[box]), np.ones((5, 5), np.uint8)) > 0
        top = [float(q[box][wide].max()) for q in self.F]
        return float(max(x / (mid + far * np.log(KINDS * many)) for x, (mid, far, many) in zip(top, self.line))), float(min(self.odds(n, x) for n, x in enumerate(top)))

    def more(self, seen, R) -> list:
        """まだ見つかっていない所で、面の模様だけでは出にくい強さの所"""
        gone = cv2.dilate(np.uint8(np.any(seen, 0)), np.ones((2 * NEAR + 1,) * 2, np.uint8)) > 0 if seen else np.zeros(self.use.shape, bool)
        face = Face(np.where(gone[..., None], np.median(R[self.use], 0), R), self.use) if seen else self               # 強い傷のまわりは、広い窓でまた強く見える。除いてから見る
        out, free = [], self.use & ~gone
        odds = np.min([face.odds(n, q) for n, q in enumerate(face.F)], 0)
        while len(out) < MOST:
            odds[~free] = np.inf
            y, x = np.unravel_index(int(odds.argmin()), odds.shape)
            if odds[y, x] > MAYBE:
                break
            n = int(np.argmin([face.odds(n, q[y, x]) for n, q in enumerate(face.F)]))
            where, far = face._area(y, x, n), NEAR + int(2 * _wide(WINDOWS[n][0]))
            free &= cv2.dilate(np.uint8(where), np.ones((2 * far + 1,) * 2, np.uint8)) == 0
            free[max(0, y - far):y + far + 1, max(0, x - far):x + far + 1] = False
            out.append({"where": where, "strength": round(float(face.F[n][y, x]), 2), "diff": np.median(R[where], 0), "at": (int(y), int(x))})
        return out

    def _area(self, y, x, n) -> np.ndarray:
        """山のまわりの、差が山の半分より強くつながっている所"""
        r, wide = WINDOWS[n][0].shape[0] // 2, _wide(WINDOWS[n][0])
        box = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        q = cv2.GaussianBlur(self.Z, (0, 0), max(.7, .4 * wide)).reshape(self.Z.shape)[box]
        q = np.where(self.use[box], np.sqrt((q ** 2).sum(-1)), 0)
        cy, cx = y - box[0].start, x - box[1].start
        Y, X = np.ogrid[:q.shape[0], :q.shape[1]]
        close = np.hypot(Y - cy, X - cx) <= max(2., 1.2 * wide)
        lab, _ = ndimage.label(q > .5 * float(np.where(close, q, 0).max()), np.ones((3, 3)))
        out = np.zeros(self.use.shape, bool)
        out[box] = np.isin(lab, np.unique(lab[close & (lab > 0)]))
        out[y, x] = True
        return out


def _wide(k) -> float:
    """窓 k の、半分より強い所の広さを丸に直した半径"""
    return float(np.sqrt((np.abs(k) > np.abs(k).max() / 2).sum() / np.pi))


def _dents() -> list:
    """へこみ・ふくらみの窓：片側が明るく、反対側が暗い（右向きと下向きの組）"""
    out = []
    for s in (4., 7., 11.):
        r = int(3 * s)
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        out.append([np.float32(q / np.sqrt((q ** 2).sum())) for q in (np.exp(-(x * x + y * y) / 2 / s ** 2) * v for v in (x, y))])
    return out


WINDOWS = [[k] for k in WI.KERNELS] + _dents()


def _white(Z, use) -> np.ndarray:
    """色どうしのつながりを外し、ふだんの所のばらつきを 1 にそろえた差。飛び抜けた所は、模様の見積もりを引っぱらないように抑える"""
    q = Z[use][:: max(1, int(use.sum()) // 200000)]
    mid = np.median(q, 0)
    s = 1.4826 * np.median(np.abs(q - mid), 0) + 1e-9
    q = (q - mid) / s
    q = q[(np.abs(q) < 4).all(1)]
    far, turn = np.linalg.eigh(np.atleast_2d(np.cov(q.T)) + 1e-3 * np.eye(Z.shape[-1]))
    return np.where(use[..., None], np.clip((Z - mid) / s, -CLIP, CLIP) @ (turn / np.sqrt(far)) @ turn.T, 0).astype(np.float32)


def _spectrum(z, use, h, w) -> np.ndarray:
    """面の模様の、周波数ごとの強さ（高さ h・幅 w の絵の周波数で）。升目ごとの真ん中の値なので、少しの傷には引かれない"""
    T = min(GRAIN, *z.shape)
    win = np.outer(*(np.hanning(T + 1)[:-1],) * 2)
    win /= np.sqrt((win ** 2).sum())
    step = max(1, T // 4)
    P = [np.abs(np.fft.fft2(z[y:y + T, x:x + T] * win)) ** 2 for y in range(0, z.shape[0] - T + 1, step) for x in range(0, z.shape[1] - T + 1, step) if use[y:y + T, x:x + T].mean() > .8]
    if not P:
        return np.ones((h, w))
    q = np.pad(np.fft.fftshift(np.median(P, 0) / np.log(2)), ((0, 1), (0, 1)), "wrap")
    x, y = (np.float32(np.fft.fftfreq(n) * T + T // 2) for n in (w, h))
    q = cv2.remap(np.float32(np.log(q + 1e-6)), np.tile(x, (h, 1)), np.tile(y[:, None], (1, w)), cv2.INTER_LINEAR)
    return np.exp(np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(q), (0, 0), 1.)))


def _tiles(use) -> list:
    """半分より多くが見えている升目"""
    (h, w), many = use.shape, []
    ny, nx = max(1, h // TILE), max(1, w // TILE)
    for i in range(ny):
        many += [np.s_[i * h // ny:(i + 1) * h // ny, j * w // nx:(j + 1) * w // nx] for j in range(nx)]
    return [t for t in many if use[t].mean() > .5]


def _usual(F, use) -> tuple:
    """窓の答え F の、面の模様の強さの並び：(真ん中, 広がり, 升目の数)"""
    top = [float(F[t].max()) for t in _tiles(use)]
    return *RA.crest(top), max(len(top), 1)
