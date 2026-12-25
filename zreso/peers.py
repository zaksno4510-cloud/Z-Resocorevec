"""仲間くらべ：一枚の絵の中に同じ形の物が並んでいれば、ほかの仲間を「良品」とみなして、仲間と違う所を見つける。前の絵も、良品の写真も要らない。

  写し取る  一つひとつの物の場所に、ほかの仲間を写し取った手本を作り、ふつうの比較（compare）に渡す。だから、名前・大きさ・理由・図は、比較と同じ物が出る
  見分ける  見つけた所と同じ場所を、仲間の全部で測り、「仲間のばらつきだけで、これだけの違いが 1 枚に何回出るか」で、確か・候補・ふだんの違いに分ける
  まるごと  物の大きさ・濃さと、並びの中での場所（無い・外れている）も、仲間と比べる

仲間の外（台や、並んでいない物）は「比べていない所」になる。仲間が全部同じように悪い時は、分からない。
"""
from __future__ import annotations

import warnings
from dataclasses import replace

import cv2
import numpy as np
from scipy import ndimage, special, stats

from . import align as AL, cause as CA, family as FA, normal as N, order as OR, rarity as RA
from .base import CompareError, Rules, digits, prepare
from .compare import compare as pair
from .places import levels, spots
from .read import Picture

MOST = 12                    # 一つの場所に写し取る、仲間の数の上限（近い物から）
GAP = 12                     # px：物だけを並べた絵の、物と物の間。places.JOIN より広く
SHAKE = .2                   # px：仲間どうしの、縁の場所の違い。この範囲の縁のずれは、違いと言わない
SURE, MAYBE = 1e-5, .5       # 仲間のばらつきだけで、この違いが 1 枚に何回出るか。これより少なければ「確か」・「候補」。多ければ、ふだんの違い（灰）
SAME, SHARE = 1.3, .1        # 違いの強さがこの倍までなら、同じくらいとみなす。同じくらい違う仲間が、この割合より多ければ、「一つだけ違う」とは言わず候補に
ALONE = .05                  # 物ごとの一番強い違いの並びから見て、これだけ飛び抜けた物が 1 枚に何回出るか。つやのある物・向きで見え方の変わる物は、どの仲間も違うので、これより多ければ候補に
NEAR = 10                    # px：これより近い所は、一か所と数える
WHOLE = 1e-3, .05            # 物まるごとの違い（大きさ・濃さ）を、確か・候補と言う線
LEAST = .02, .03             # 物まるごとの違いは、大きさ・濃さがこの割合より小さければ、言わない
SIZES = .6, .7, .8, .9, 1., 1.12, 1.25, 1.4                  # 手本と合いにくい物で、初めに試す大きさ
EVEN = 1.12                  # 並びの場所にある、仲間と形の合わない物の大きさが、この倍までなら、大きさの違いとは言わない
AWAY = 6., .04               # 並びから外れたと言う線：ふだんのずれの何倍・間隔の何割
PLACES, LIKE = 1500, 200     # 仲間のばらつきを見積もる時に試す、物の上のほかの場所の数と、そのうち縁の強さが近い順に使う数


def compare(p: Picture, rules: Rules | None = None) -> dict:
    """絵 p の中で、並んだ仲間と違う所。答えの形は、比較（compare.compare）と同じ。違う所の peer は物の番号、peers は仲間との見くらべ"""
    f = FA.find(p)
    if f is None:
        raise CompareError("同じ形の物が、4 個以上並んでいません")
    v, miss = prepare(p)
    pile = Pile(np.where(miss[..., None], np.nan, v).astype(np.float32), f)
    book, cut, cells = _book(p, np.nan_to_num(v), miss, f)
    rules = replace(rules or Rules(), tilt=False, bend=False, turned=False, light="keep", focus=False, waver=False, habit=False, loose=False)
    got = pair(book, cut, rules, laid=AL.Laid(np.float64([[1, 0, 0], [0, 1, 0]]), "そのまま", SHAKE, 1.), sift=lambda rows, maybe, d, use, K: pile.sift(rows, maybe, cells, K))
    line = OR.find(f.at, miss.shape, .6 * f.r)
    got["peers"] = {"many": len(f.at), "turned": f.free, "order": line and line.how, "pitch_px": line and round(line.pitch, 1)}
    if "marks" not in got["_"]:
        return got
    got = _home(got, cells, np.nan_to_num(v))
    _whole(got, pile, p)
    _placed(got, pile, p, line)
    _number(got)
    got["verdict"] = "違う所がある" if got["changes"] else "違いは見つからない"
    return got


# ---- 写し取る

def _owner(f, h, w) -> np.ndarray:
    """画素 → どの物の受け持ちか（1 から。0 は、だれの物でもない所）。となりと重なる所は、近い方"""
    owner, near, r = np.zeros((h, w), np.int32), np.full((h, w), np.inf, np.float32), f.r
    for i, (x, y) in enumerate(f.at):
        box = np.s_[max(0, int(y) - r - 1):min(h, int(y) + r + 3), max(0, int(x) - r - 1):min(w, int(x) + r + 3)]
        dx, dy = _from(f, i, box)
        on = cv2.remap(np.uint8(f.mask), dx + r, dy + r, cv2.INTER_NEAREST) > 0
        on &= (f.marks[box] == 0) | (f.marks[box] == i + 1)
        far = np.hypot(dx, dy)
        go = on & (far < near[box])
        owner[box], near[box] = np.where(go, i + 1, owner[box]), np.where(go, far, near[box])
    return owner


def _from(f, i, box) -> tuple[np.ndarray, np.ndarray]:
    """絵の中の四角 box の画素が、物 i をまっすぐにした向きで、真ん中からどこか"""
    Y, X = np.mgrid[box].astype(np.float32)
    dx, dy = X - np.float32(f.at[i, 0]), Y - np.float32(f.at[i, 1])
    c, s = np.float32(np.cos(f.turn[i])), np.float32(np.sin(f.turn[i]))
    return c * dx + s * dy, -s * dx + c * dy


def _cells(owner, n) -> tuple[list, tuple]:
    """物のまわりだけを切り出して並べる：[(物, 元の絵の中の四角, 並べた絵の中の四角)], 並べた絵の大きさ"""
    boxes = [(i, b) for i, b in enumerate(ndimage.find_objects(owner, n)) if b is not None]
    tall, wide = (max(b[k].stop - b[k].start for _, b in boxes) + GAP for k in (0, 1))
    cols = max(1, int(np.ceil(np.sqrt(len(boxes) * tall / wide))))
    out = []
    for k, (i, b) in enumerate(boxes):
        y, x = GAP // 2 + k // cols * tall, GAP // 2 + k % cols * wide
        out.append((i, b, np.s_[y:y + b[0].stop - b[0].start, x:x + b[1].stop - b[1].start]))
    return out, (-(-len(boxes) // cols) * tall, cols * wide)


def _book(p, v, miss, f) -> tuple[Picture, Picture, list]:
    """(仲間から作った良品の台帳, 物だけを並べた今の絵, 切り貼りの場所)。どの物の場所にも、近くの仲間を写し取る"""
    n, (h, w, C) = len(f.at), v.shape
    owner = _owner(f, h, w)
    cells, (H, W) = _cells(owner, n)
    S, off, now = np.full((min(MOST, n - 1), H, W, C), np.nan, np.float32), np.ones((H, W), bool), np.zeros((H, W, *p.stored.shape[2:]), p.stored.dtype)
    other = np.float32((f.marks > 0) | miss)
    for i, a, b in cells:
        mine, here = owner[a] == i + 1, _from(f, i, a)
        now[b], off[b], lit = p.stored[a], ~mine | miss[a], f.light(i, *here)
        for k, j in enumerate(np.argsort(np.hypot(*(f.at - f.at[i]).T), kind="stable")[1:len(S) + 1]):
            c, s = np.float32(np.cos(f.turn[j])), np.float32(np.sin(f.turn[j]))
            x, y = np.float32(f.at[j, 0]) + c * here[0] - s * here[1], np.float32(f.at[j, 1]) + s * here[0] + c * here[1]
            q = cv2.remap(np.float32(v), x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).reshape(*mine.shape, C)
            box = np.s_[max(0, int(y.min()) - 1):int(y.max()) + 3, max(0, int(x.min()) - 1):int(x.max()) + 3]
            stray = np.where((f.marks[box] == j + 1) & ~miss[box], 0, other[box])
            out = (x < 0) | (y < 0) | (x > w - 1) | (y > h - 1) | (cv2.remap(stray, x - box[1].start, y - box[0].start, cv2.INTER_LINEAR) > .01)              # 絵の外・となりの物が写り込む所
            S[k][b] = np.where((~mine | out)[..., None], np.nan, q * lit / f.light(j, *here))
    return _ledger(p, S, off), replace(p, stored=now, missing=off, notes=[], spread=None, goods=None, edges=None, whole=None, full=None), cells


def _ledger(p, S, off) -> Picture:
    """写し取った仲間から、良品の台帳の形（平均・ばらつき）を作る"""
    aim, spread, count, _ = N._sum_up(S, [np.zeros_like(S[0])] * len(S))
    if len(S) < 5:                                            # 少ない時は、平均でなく真ん中の値（一つだけ違う仲間に引かれない）
        aim = FA.middle(S)
    off = off | (np.isfinite(S[..., 0]).sum(0) < max(2, len(S) // 2))
    aim, spread = (np.where(off[..., None], 0, q).astype(np.float32) for q in (aim, spread))
    return Picture(aim if p.stored.ndim == 3 else aim[..., 0], unit=p.unit, spacing=p.spacing, missing=off, colours=p.colours, inverted=p.inverted, name="仲間から作った手本", spread=spread, count=len(S), ratio=p.ratio)


# ---- 見分ける

class Pile:
    """まっすぐにして、明るさをそろえた仲間を重ねた物"""

    def __init__(self, v, f):
        self.v, self.f, self.n = v, f, len(f.at)
        S = np.stack([FA.patch(v, f.at[i], f.turn[i], f.r) / f.light(i, *FA.square(f.r)) for i in range(self.n)])
        self.ok, self.goal = np.isfinite(S).all(-1), FA.middle(S)
        self.off = np.nan_to_num(S - self.goal)
        self.steep = sum(cv2.Sobel(self.goal[..., c], cv2.CV_32F, *o, scale=1 / 8) ** 2 for c in range(S.shape[-1]) for o in ((1, 0), (0, 1)))          # 縁の強さ
        self.fit: dict = {}                                   # 大きさを変えて合わせ直した物：{物: (真ん中, 向き, その大きさの手本との差)}
        self.size = self._sizes()

    def _sizes(self) -> np.ndarray:
        """一つずつの、手本の何倍の大きさか。手本と合いにくい物は、場所と向きも合わせ直す"""
        w = self.f.mask
        size = np.array([_scale(q + self.goal, self.goal, w)[0] for q in self.off])
        left = np.abs(self.off[:, w])
        left = np.minimum(left, 5 * np.median(left)).mean((1, 2))
        for i in np.flatnonzero((np.abs(np.log(size / np.median(size))) > .5 * LEAST[0]) | (left > 2 * np.median(left))):
            was = _scale(self.off[i] + self.goal, self.goal, w, 0)[1]
            off, s, *fit = self._resize(i)
            if off < .5 * was:                                # その大きさの手本に替えると、ずっとよく合う。ほかの理由（つや・向き・汚れ）で合わない物は、大きさのせいにしない
                size[i], self.fit[int(i)] = s, fit
        return size

    def _resize(self, i) -> tuple:
        """大きさが違うと、真ん中も向きもずれて重なっている。大きさを変えた手本の一つずつに、場所と向きを合わせ直して、一番合う物を選ぶ"""
        f, w = self.f, self.f.mask
        x, y = FA.square(f.r)
        bare, disc, edge = self.v / np.float32(f.gain[i]), (np.hypot(x, y) <= f.r)[..., None], w & ~f.core
        out = np.median(self.goal[edge], 0) if edge.any() else 0.
        rays, best = lambda q: FA.rays(np.where(disc, q - out, 0), f.r), (np.inf,)                                     # noqa: E731
        for s in SIZES:
            big, at, turn = zoom(self.goal, s), f.at[i], f.turn[i]
            if f.free:
                turn = -FA.spin(rays(big), rays(FA.patch(bare, at, 0., f.r)))[0]
            for _ in range(2):
                at, turn = FA.settle(bare, at, turn, big, w, f.r, f.free)
                q = FA.patch(bare, at, turn, f.r)
                q = np.nan_to_num(q / (1 + FA.curve(x, y, f.r) @ FA.shading(q, big, w, f.r)) if f.shade.any() else q)                     # 明るさの傾きも、その大きさの手本に合わせて決め直す
                s, off = _scale(q, self.goal, w)
                big = zoom(self.goal, s)
            if off < best[0]:
                best = off, s, at, turn, q - big
        return best

    def straight(self, on, cell, at, turn) -> np.ndarray:
        """並べた絵の中の場所 on を、真ん中 at・向き turn の物をまっすぐにした向きに写す"""
        x, y = FA.spots(at, turn, self.f.r)
        _, a, b = cell
        return cv2.remap(np.uint8(on), x - a[1].start + b[1].start, y - a[0].start + b[0].start, cv2.INTER_NEAREST) > 0

    def odds(self, on, i) -> tuple[float, float] | None:
        """場所 on で、物 i が仲間からどれだけ離れているか：(仲間のばらつきの何倍か, 仲間のばらつきだけで、この違いが 1 枚に何回出るか)。測れなければ None

        仲間が少ないと、その場所のばらつきは当てにならない。物の上のほかの場所を、同じ形・同じ広さで測ったばらつきと、頼れる分だけ混ぜる"""
        others, size = np.arange(self.n) != i, int(on.sum())
        have = (self.ok & on).sum((1, 2))
        good = have >= .7 * size
        if not good[i] or (good & others).sum() < 3:
            return None
        mean = np.stack([q[on & k].sum(0) / max(m, 1) for q, k, m in zip(self.off, self.ok, have)])
        way = mean[i] - np.median(mean[good & others], 0)
        way = way / (np.linalg.norm(way) + 1e-12)
        d = mean @ way
        rest = d[good & others]
        var, free = (float(q[0]) for q in _spread(rest[:, None]))
        ys, xs = np.nonzero(on)
        w = np.float32(on[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        go = lambda q: cv2.filter2D(np.float32(q), -1, w, borderType=cv2.BORDER_CONSTANT)                              # noqa: E731
        at = self._like(on, size, go)
        if at.sum() >= 8:
            have = np.stack([go(k)[at] for k in self.ok[others]])
            G = np.stack([go((q @ way) * k)[at] for q, k in zip(self.off[others], self.ok[others])]) / np.maximum(have, 1e-6)
            V, D = _spread(np.where(have < .7 * size, np.nan, G))
            use = (D >= 2) & (V > 0)
            if use.sum() >= 8:
                s0, d0 = _prior(V[use], float(np.median(D[use])))
                var, free = ((d0 * s0 + free * var) / (d0 + free) if np.isfinite(d0) else s0), d0 + free
        z = float(d[i] - rest.mean()) / np.sqrt(max(var, 1e-18) * (1 + 1 / len(rest)))
        return abs(z), float(2 * stats.t.sf(abs(z), min(free, 1e6)) * self.n * max(1., self.f.mask.sum() / size))

    def _like(self, on, size, go) -> np.ndarray:
        """物の上のほかの場所のうち、on と縁の強さが近い所（on と同じ形の窓の、真ん中）。縁の上と平らな所では、ばらつきが違う"""
        mask, steep = self.f.mask, self.steep
        at = go(mask) >= .9 * size
        step = max(1, int(np.sqrt(size) / 2), int(np.ceil(np.sqrt(at.sum() / PLACES))))
        thin = np.zeros_like(at)
        thin[step // 2::step, step // 2::step] = True
        at &= thin
        if at.sum() > 2 * LIKE:
            least = 1e-3 * float(steep[mask].mean()) + 1e-12
            far = np.where(at, np.abs(np.log(go(steep) / size + least) - np.log(float(steep[on].mean()) + least)), np.inf)
            at = far <= np.partition(far[at], LIKE)[LIKE]
        return at

    def sift(self, rows, maybe, cells, K) -> tuple[list, list, list]:
        """見つけた所を、(確か, 候補, ふだんの違い) に分ける。どれも消さない：ふだんの違いは、灰色の理由つきで残る。物の大きさの違いで説明できる分だけは、「ここだけ小さい」の中にまとめる"""
        many, wrong = [], self.sized()
        for r in rows + maybe:
            cell = max(cells, key=lambda c: int(r["where"][c[2]].sum()))
            i, a, b = cell
            on = self.straight(r["where"], cell, self.f.at[i], self.f.turn[i])
            if not on.any():                                  # 1 画素だけの所は、置き直すと消える事がある
                x, y = FA.spots(self.f.at[i], self.f.turn[i], self.f.r)
                on = np.hypot(x - (r["at"][1] - b[1].start + a[1].start), y - (r["at"][0] - b[0].start + a[0].start)) < 1
            if i in wrong and self._told_by_size(r["where"], cell, on):
                continue
            ys, xs = np.nonzero(r["where"])
            r["more"] = {"peer": i + 1, "peers": self.odds(on, i) if on.any() else None}
            many.append((r, (xs.min() - b[1].start + a[1].start, ys.min() - b[0].start + a[0].start, xs.max() - b[1].start + a[1].start, ys.max() - b[0].start + a[0].start), any(r is q for q in rows)))
        spot, out, top = spots([box for _, box, _ in many], NEAR), ([], [], []), np.full(self.n, K)
        for r, _, _ in many:
            top[r["more"]["peer"] - 1] = max(top[r["more"]["peer"] - 1], r["strength"])
        for (r, _, sure), k in zip(many, spot):
            z, chance = r["more"].pop("peers") or (None, None)
            also = len({j for (q, _, _), j in zip(many, spot) if j != k and q["strength"] >= r["strength"] / SAME})
            r["more"]["peers"] = {"times": z and round(float(z), 1), "chance": chance if chance is None else float(f"{max(chance, RA.FLOOR):.2g}"), "alike": also}
            r["more"]["said"] = {"peers": None if chance is None else chance <= SURE}
            alone = RA.often(r["strength"], *RA.crest(np.delete(top, r["more"]["peer"] - 1)), self.n) <= ALONE and also <= max(1, SHARE * self.n)
            out[2 if chance is not None and chance > MAYBE else 0 if sure and alone and (chance is None or chance <= SURE) else 1].append(r)
        return out

    def _told_by_size(self, where, cell, on) -> bool:
        """この違いは、その大きさの手本と比べ直すと、半分より小さくなるか"""
        at, turn, left = self.fit[cell[0]]
        again = self.straight(where, cell, at, turn)
        return bool(on.any() and again.any() and np.abs(left[again]).mean() < .5 * np.abs(self.off[cell[0]][on]).mean())

    # ---- まるごと

    def sized(self) -> dict:
        """大きさが仲間と違う物：{物: (たまたま出る見こみ, 仲間の何倍の大きさか, ほかの仲間の一番小さい物と大きい物, 仲間で一番外れた物の何倍外れているか)}"""
        out = {}
        for i in range(self.n):
            rest = np.log(np.delete(self.size, i))
            chance, far = _one(rest, np.log(self.size[i]))
            if i in self.fit and chance * self.n <= WHOLE[1] and abs(far) > LEAST[0]:
                usual = rest - np.median(rest)
                out[i] = chance * self.n, float(np.exp(far)), [round(float(np.exp(q)), 3) for q in (usual.min(), usual.max())], abs(far) / max(np.abs(usual).max(), .5 * LEAST[0])
        return out

    def toned(self) -> dict:
        """全体の濃さ・色が仲間と違う物：{物: (たまたま出る見こみ, 色ごとに仲間の何倍の明るさか, 仲間で一番外れた物の何倍外れているか)}"""
        look = np.abs(np.median(self.goal[self.f.core], 0))
        tone, out = self.f.shade[:, 0] * (look / max(float(look.max()), 1e-9)), {}                       # 暗い色の、わずかな違いを大げさに言わない
        for i in range(self.n):
            rest = np.delete(tone, i, 0)
            way = tone[i] - np.median(rest, 0)
            if np.linalg.norm(way) > LEAST[1]:
                u = way / np.linalg.norm(way)
                chance, far = _one(rest @ u, float(tone[i] @ u))
                chance *= self.n * tone.shape[1]
                if chance <= WHOLE[1] and abs(far) > LEAST[1]:
                    out[i] = chance, [round(float(q), 3) for q in 1 + self.f.shade[i, 0] - np.median(np.delete(self.f.shade[:, 0], i, 0), 0)], abs(far) / max(np.abs(rest @ u - np.median(rest @ u)).max(), .5 * LEAST[1])
        return out


def _spread(D) -> tuple[np.ndarray, np.ndarray]:
    """場所ごとの (分散, 頼れる数)。D は (仲間, 場所)、NaN は測れない所。6 つ以上ある時は、一番外れた一つを除く（もう一つの傷かもしれない）"""
    D = np.array(D, np.float64)
    many = np.isfinite(D).sum(0)
    cut = many >= 6
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        far = np.nan_to_num(np.abs(D - np.nanmedian(D, 0)), nan=-1.)
        D[far.argmax(0)[cut], np.flatnonzero(cut)] = np.nan
        var = np.nanvar(D, 0, ddof=1)
    return np.where(cut, var * (1 + 4.5 / np.maximum(many, 1) ** .93), var), many - cut - 1             # 除いた分だけ小さく出るのを戻す（正規分布で数えて当てはめた式）


def _prior(V, d) -> tuple[float, float]:
    """場所ごとの分散 V（頼れる数 d）の、もとになっている分散と、そのそろい方（頼れる数。そろっているほど大きい）"""
    e = np.log(V) - special.digamma(d / 2) + np.log(d / 2)
    wide = float(np.var(e, ddof=1)) - float(special.polygamma(1, d / 2))
    if wide <= 1e-3:
        return float(np.exp(e.mean())), np.inf
    x = .5 + 1 / wide                                         # 三重ガンマ関数の逆（ニュートン法）
    for _ in range(50):
        tri = special.polygamma(1, x)
        step = tri * (1 - tri / wide) / special.polygamma(2, x)
        x += step
        if abs(step) < 1e-8 * x:
            break
    d0 = 2 * float(x)
    return float(np.exp(e.mean() + special.digamma(d0 / 2) - np.log(d0 / 2))), d0


def _one(rest, d) -> tuple[float, float]:
    """ほかの仲間 rest のばらつきで、d がたまたま出る割合と、真ん中からの離れ"""
    var, free = (float(q[0]) for q in _spread(np.asarray(rest)[:, None]))
    far = float(d - np.median(rest))
    return float(2 * stats.t.sf(abs(far) / np.sqrt(max(var, 1e-12) * (1 + 1 / len(rest))), max(free, 1))), far


def zoom(goal, s) -> np.ndarray:
    """真ん中を動かさずに、s 倍に引き伸ばす"""
    r = goal.shape[0] // 2
    at = np.arange(-r, r + 1, dtype=np.float32) / np.float32(s) + r
    return cv2.remap(goal, *np.meshgrid(at, at), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(goal.shape)


def _scale(q, goal, w, rounds=5) -> tuple[float, float]:
    """q は goal の何倍の大きさか：(倍, 合わなさ)。rounds が 0 なら、同じ大きさの時の合わなさだけ"""
    most = (.1 * float(np.abs(goal[w] - np.median(goal[w], 0)).max()) + 1e-9) ** 2
    off = lambda s: float(np.minimum((zoom(goal, s) - q)[w] ** 2, most).mean())                                        # noqa: E731
    mid, step, e = 0., .08, [off(1.)]
    for _ in range(rounds):                                   # 対数の目盛りで、幅を狭めながら
        at = mid + step * np.arange(-5, 6)
        e = [off(np.exp(t)) for t in at]
        mid, step = float(at[int(np.argmin(e))]), step / 4
    return float(np.exp(mid)), min(e)


# ---- 答えにする

def _home(got, cells, v) -> dict:
    """物だけを並べた絵の答えを、元の絵の場所に直す。物の外は、比べていない所（手本の絵には、今の絵をそのまま置く）"""
    inner, h, w = got["_"]["see"].shape, *v.shape[:2]
    home = {i: (a[1].start - b[1].start, a[0].start - b[0].start) for i, a, b in cells}
    for r in got["changes"] + got["maybe"]:
        dx, dy = home[r["peer"] - 1]
        r["at"], r["box"] = [round(r["at"][0] + dx, 1), round(r["at"][1] + dy, 1)], [r["box"][0] + dx, r["box"][1] + dy, *r["box"][2:]]
    rest, out = {"ref": v, "before": v, "why": CA.UNSEEN}, {}
    for key, q in got["_"].items():
        if isinstance(q, np.ndarray) and q.shape[:2] == inner:
            out[key] = np.zeros((h, w, *q.shape[2:]), q.dtype)
            out[key][:] = rest.get(key, 0)
            for _, a, b in cells:
                out[key][a] = np.where(got["_"]["see"][b].reshape(got["_"]["see"][b].shape + (1,) * (q.ndim - 2)), q[b], out[key][a])
        else:
            out[key] = q
    out["base"] = (h, w)
    return {**got, "_": out, "size": [w, h], "seen": round(float(out["see"].mean()), 4)}


def _add(got, pile, p, sure, kind, where, times, **more) -> None:
    """物まるごとの違いを、違う所の列に足す。where はその物の場所、times は、仲間で一番外れた物の何倍外れているか"""
    if not where.any():
        return
    marks, why, v = got["_"]["marks"], got["_"]["why"], np.nan_to_num(pile.v)
    no = max([int(marks.max())] + [r["no"] for r in got["changes"] + got["maybe"]]) + 1
    ys, xs = np.nonzero(where)
    free = where & (marks == 0)
    marks[free], why[free] = no, 0
    d = np.median((v - got["_"]["ref"])[where], 0)
    row = {"no": no, "kind": kind, "at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], "px": int(where.sum()),
           "strength": round(float(got["threshold"] * min(max(times, 1.), 99.)), 2), "difference": digits(d[0]) if len(d) == 1 else [digits(q) for q in d], **levels(where, got["_"]["ref"], v),
           **({"mm2": round(int(where.sum()) * p.spacing[0] * p.spacing[1], 4)} if p.spacing else {}), "views": {"noise": True, "peers": True} if sure else {"noise": True, "peers": False}, "cause": {}, **more}
    row["trust"] = CA.trust(row["views"], sure)
    got["changes" if sure else "maybe"].append(row)


def _number(got) -> None:
    """強い順に番号を付け直す。確かな所が先"""
    rows = [*sorted(got["changes"], key=lambda r: -r["strength"]), *sorted(got["maybe"], key=lambda r: -r["strength"])]
    new = np.zeros(max([int(got["_"]["marks"].max())] + [r["no"] for r in rows]) + 1, got["_"]["marks"].dtype)
    new[[r["no"] for r in rows]] = np.arange(1, len(rows) + 1)
    got["_"]["marks"] = new[got["_"]["marks"]]
    got["_"]["numbers"] = np.where(got["_"]["marks"] <= len(got["changes"]), got["_"]["marks"], 0)
    for r in rows:
        r.update({k: int(new[r[k]]) for k in ("no", "to", "came_from") if k in r})
    got["changes"], got["maybe"] = rows[:len(got["changes"])], rows[len(got["changes"]):]


def _whole(got, pile, p) -> None:
    """大きさ・濃さが、まるごと仲間と違う物"""
    sized, marks = pile.sized(), pile.f.marks
    for i, (chance, size, usual, times) in sized.items():
        _show(got, pile, *pile.fit[i][:2], marks == i + 1)
        _add(got, pile, p, chance <= WHOLE[0], "ここだけ小さい" if size < 1 else "ここだけ大きい", marks == i + 1, times, peer=i + 1, size_times=round(size, 3), usual_times=usual)
    for i, (chance, tone, times) in pile.toned().items():
        if i not in sized:
            _add(got, pile, p, chance <= WHOLE[0], "ここだけ、全体の濃さが違う", marks == i + 1, times, peer=i + 1, tone_times=tone)


def _placed(got, pile, p, line) -> None:
    """並びの中で物の無い所・並びから外れた物・形の合わない物"""
    f, marks, new = pile.f, pile.f.marks, []
    shape, lost = marks.shape, dict(enumerate(f.rest))
    name = lambda s: "ここだけ大きい" if s > EVEN else "ここだけ小さい" if s < 1 / EVEN else "ここだけ、様子が違う"                        # noqa: E731
    for x, y in line.gone if line else ():
        near = min(lost, key=lambda k: np.hypot(lost[k][0] - x, lost[k][1] - y), default=None)
        if near is not None and np.hypot(lost[near][0] - x, lost[near][1] - y) < .35 * line.pitch:           # 無い所に、形の合わない物がある
            x, y, s = lost.pop(near)
            new.append((name(s), _disc(f, x, y, s, shape), 6., {"size_times": round(s, 2)}))
        else:
            on = FA.back(f.core, (x, y), 0., shape)
            _show(got, pile, (x, y))
            new.append(("並びの中で、ここだけ無い", on, 6., {}))
    if len(lost) <= max(1, SHARE * len(f.at)):                # 並びの場所でない所の、大きさだけが違う仲間。いくつもある時は、別の種類の物
        for x, y, s in lost.values():
            _add(got, pile, p, False, name(s), _disc(f, x, y, s, shape), 1., size_times=round(s, 2))
    if line:
        off = np.hypot(*(f.at - line.want).T)
        least = max(AWAY[0] * line.usual, AWAY[1] * line.pitch)
        new += [("並びから外れている", marks == i + 1, off[i] / least, {"peer": int(i) + 1, "off_px": round(float(off[i]), 2), "usual_px": round(line.usual, 2)}) for i in np.flatnonzero(off > least)]
    for kind, where, times, more in new:                      # たくさん出る時は、並びの読み違いかもしれない
        _add(got, pile, p, len(new) <= max(2, SHARE * len(f.at)), kind, where, times, **more)


def _disc(f, x, y, s, shape) -> np.ndarray:
    """仲間の s 倍の大きさの物が、そこにあった時に覆う所"""
    return FA.back(zoom(np.float32(f.core), s) > .5, (x, y), 0., shape)


def _show(got, pile, at, turn=0., mine=None) -> None:
    """手本の絵に、仲間の真ん中の絵を置く（物の無い所・大きさの違う物の所に、あるはずの物を見せるため）。mine：置き直す物の所。明るさは、すぐとなりの仲間に合わせる"""
    f, (ref, see) = pile.f, (got["_"][k] for k in ("ref", "see"))
    far, (h, w), (x, y) = np.hypot(*(f.at - at).T), see.shape, at
    near = int(np.argmin(np.where(far < f.r / 2, np.inf, far)))
    box = np.s_[max(0, int(y) - f.r - 1):min(h, int(y) + f.r + 3), max(0, int(x) - f.r - 1):min(w, int(x) + f.r + 3)]
    Y, X = np.mgrid[box].astype(np.float32)
    c, s = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    dx, dy = c * (X - np.float32(x)) + s * (Y - np.float32(y)), -s * (X - np.float32(x)) + c * (Y - np.float32(y))
    on = (cv2.remap(np.uint8(f.mask), dx + f.r, dy + f.r, cv2.INTER_NEAREST) > 0) & (~see[box] | (False if mine is None else mine[box]))
    ref[box] = np.where(on[..., None], cv2.remap(pile.goal, dx + f.r, dy + f.r, cv2.INTER_LINEAR).reshape(*on.shape, -1) * f.light(near, dx, dy), ref[box])
