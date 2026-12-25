"""取り出し：いちばん確かな所から一つずつ取り出し、その分を差し引いて、次を探す。線は、たどってつなぐ。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import noise as NO, places as PC, windows as WI
from .kit import grow
from .work import each, median

TRACE = 3.                               # 線をたどる時、雑音の何倍までを「続いている」とみなすか
LINES = .01                              # 傷の無い絵 1 枚あたり、偶然の線を何回まで許すか
MOST = 300                               # 一つずつ取り出す数の上限
SLIP = .76                               # 縁の違いの、これだけ以上が、その範囲のずれとさざ波で説明できれば、直し残り
WEAK, ABOVE, SPECK, SOFT = .1, 3., 4, (1., 2.5)      # 弱い差：差が大きい方から何割か・雑音の何倍より上か・何 px 以上か
ENOUGH = 60000                           # 画素：ばらつきを測るのに使う数


class Seeker:
    """Z 差（雑音の何倍か。使わない所は 0）・rough 縁の重ね残りの見込み・calm 探す所・habits 引いた、雑音のくせ"""

    def __init__(self, Z, rough, calm, habits):
        self.Z, self.C, self.calm, self.habits = Z, Z.shape[-1], calm, habits
        C = self.C
        self.F = each(lambda k: np.dstack([WI.apply(Z[..., c], k) for c in range(C)]) if C > 1 else WI.apply(Z[..., 0], k)[..., None], WI.KERNELS)
        soft = [cv2.GaussianBlur(rough, (0, 0), s) for s in (*WI.ROUND, 2., 3.)]
        self.soft = [soft[n] if n < len(WI.ROUND) else soft[len(WI.ROUND) + (n - len(WI.ROUND)) // WI.WAYS] for n in range(len(WI.KERNELS))]
        # くせを引く時に隠した所（強い傷）は、くせを埋めただけで、雑音は静かになっていない。そこの物差しには、引かない時の雑音を使う
        self.raw = [max(v.noise(k) * t for v, t in habits) for k in WI.KERNELS] if habits else None
        hidden = np.max([v.hidden for v, _ in habits], 0).astype(np.float32) if habits else None
        self.bare = [np.clip(WI.apply(hidden, k * k), 0, 1) for k in WI.KERNELS] if habits else None
        self.clean = calm.copy()                              # まだ何も取り出していない所。雑音は、ここだけで測り直す
        self.measure()

    def measure(self):
        """unit 窓ごとの雑音・down 画素ごとの物差し。強い傷のすそが雑音に混ざると弱い傷が隠れるので、取り出すたびに測り直す"""
        at = np.flatnonzero(self.clean)
        at = at[np.random.default_rng(0).integers(0, len(at), ENOUGH)] if len(at) > ENOUGH else at      # 数万画素あれば足りる。等間隔だと、布や格子の目と重なる

        def one(n):
            inside = self.F[n].reshape(-1, self.C)[at]
            m = max(NO.mad(inside), .3)
            m *= float(np.clip(np.quantile(np.abs(inside), .99) / m / 2.576, 1, 1.4))       # 雑音のすそが重い絵では、その分きびしく
            here = np.sqrt(m * m + self.bare[n] * max(0., self.raw[n] ** 2 - m * m)) if self.habits else m
            return m, np.hypot(here, NO.over(inside, self.soft[n].ravel()[at], m, float(WI.KERNELS[n].sum())) * self.soft[n])
        self.unit, self.down = (list(v) for v in zip(*each(one, range(len(WI.KERNELS)))))

    def score(self, n, box=np.s_[:, :]):
        return np.sqrt(np.einsum("ijk,ijk->ij", self.F[n][box], self.F[n][box])) / self.down[n][box]

    def _all(self, off) -> np.ndarray:
        """どの窓かで一番高い所の、高さの地図。見ない所 off は 0"""
        best = np.max([self.score(n) for n in range(len(WI.KERNELS))], 0)
        best[off] = 0
        return best

    def _peak(self, n, y, x) -> np.ndarray:
        """山の差の大きさ（雑音の何倍か）。窓の重みで割って直す"""
        return self.F[n][y, x] / WI.KERNELS[n].sum()

    def _summit(self, y, x, line, use, taken) -> tuple:
        """(窓の番号, 山の場所 y, x, 山の高さ)。物が一回り太る・やせると差は輪になり、広い窓の山は「何も変わっていない真ん中」に立つ。
        窓の中に、細かい窓でも確かで、倍より濃い所があるなら、そちらが本当の山"""
        n = int(np.argmax([float(self.score(n, np.s_[y:y + 1, x:x + 1])[0, 0]) for n in range(len(WI.KERNELS))]))
        peak = self._peak(n, y, x)
        for j in range(n if n < len(WI.ROUND) else 0):
            near = _around(y, x, int(np.ceil(2 * WI.ROUND[n])))
            v = np.where((self.score(j, near) > line) & use[near] & ~taken[near], self.F[j][near] @ peak, 0) / WI.KERNELS[j].sum()
            if v.max() > 2 * float(peak @ peak):
                y, x = _top(v, near)
                return j, y, x, self._peak(j, y, x)
        return n, y, x, peak

    def _shape(self, n, y, x, peak, use, taken) -> tuple:
        """広がり：山の半分より強く、つながっている所。窓のぼけを減らすため、細かい窓で足りる強さなら細かい窓で見る。→ (広がり, 山の何倍か（画素ごと）, 山の場所 y, x)"""
        fine = next((j for j in range(len(WI.ROUND)) if np.linalg.norm(peak) / 2 * WI.KERNELS[j].sum() > 2.5 * self.unit[j]), None)
        fine = n if fine is None or (n < len(WI.ROUND) and fine > n) else fine
        shape = (self.F[fine] @ peak) / WI.KERNELS[fine].sum()
        if fine < n and shape[y, x] <= .5 * float(peak @ peak):
            # 小さな差が散らばっていたり、細長い窓の端に強い点がかかったりすると、山は「何も無い所」に立つ。窓の中で一番濃い所へ移す
            near = _around(y, x, WI.KERNELS[n].shape[0] // 2)
            v = np.where(use[near] & ~taken[near], shape[near], -np.inf)
            if v.max() > .5 * float(peak @ peak):
                y, x = _top(v, near)
                peak = self._peak(fine, y, x)                 # 広がりも、そこの濃さで決める。薄く広い山のまま決めると、強い所が、まわりの薄い所と一つにまとめられる
                shape = (self.F[fine] @ peak) / WI.KERNELS[fine].sum()
        lab, _ = ndimage.label((shape > .5 * float(peak @ peak)) & use, np.ones((3, 3)))
        where = lab == lab[y, x] if lab[y, x] else np.zeros(use.shape, bool)
        where[y, x] = True
        return where, shape / float(peak @ peak), y, x

    def _take(self, box, area, best, taken) -> None:
        """見つけた分（囲み box の中の area）を、全部の窓から差し引き、まわりの高さ best を直す"""
        (h, w), reach, (ys, xs) = taken.shape, max(k.shape[0] for k in WI.KERNELS) // 2, box
        Y0, Y1, X0, X1 = max(0, ys.start - reach), min(h, ys.stop + reach), max(0, xs.start - reach), min(w, xs.stop + reach)
        cut, wide = np.zeros((Y1 - Y0, X1 - X0, self.C), np.float32), np.s_[Y0:Y1, X0:X1]
        cut[ys.start - Y0:ys.stop - Y0, xs.start - X0:xs.stop - X0] = self.Z[box] * area[..., None]
        self.Z[box] *= ~area[..., None]
        now = np.zeros(cut.shape[:2], np.float32)
        for j, k in enumerate(WI.KERNELS):
            for c in range(self.C):
                self.F[j][Y0:Y1, X0:X1, c] -= WI.apply(cut[..., c], k)
            now = np.maximum(now, self.score(j, wide))
        taken[box] |= area
        now[taken[wide] | ~self.calm[wide]] = 0               # 取り出した所は、二度数えない
        best[wide] = now

    def run(self, R, use, K, weak, least, least_px) -> tuple[list, list, int, bool, np.ndarray]:
        """(確か, 候補, 小さ過ぎて数えなかった数, 途中で止めたか, 取り出した所の強さ)。先に「確か」（高さ K）を全部、その後で「候補」（weak）まで下げる"""
        best, taken = self._all(~self.calm), np.zeros(use.shape, bool)
        rows, maybe, small, fresh, line = [], [], 0, True, K
        picked = np.zeros(use.shape, np.float32)              # 一度でも取り出した所の強さ（線の何倍か）。後の決まりで外れても、黙って消さない
        while len(rows) + len(maybe) + small < MOST:
            y, x = (int(v) for v in np.unravel_index(int(best.argmax()), best.shape))
            top = float(best[y, x])
            if top <= line:
                if fresh and line == K and weak < K:
                    line = weak
                    continue
                if fresh:
                    break
                self.clean = self.calm & ~taken
                if self.clean.sum() < 400:
                    break
                self.measure()
                best, fresh = self._all(~self.calm | taken), True
                continue
            fresh = False
            n, y, x, peak = self._summit(y, x, line, use, taken)
            where, share, y, x = self._shape(n, y, x, peak, use, taken)
            away = max(1, int(np.ceil(1.5 * (WI.ROUND[n] if n < len(WI.ROUND) else 1.))))
            ys, xs = np.nonzero(where)
            box = np.s_[max(0, ys.min() - away):min(use.shape[0], ys.max() + away + 1), max(0, xs.min() - away):min(use.shape[1], xs.max() + away + 1)]
            area, strong = grow(where[box], away), share[box]         # まわりを片付ける時、強い差を黙って消さない。同じ向きなら、この傷に入れる。逆向きなら、残して別に取り出す
            where[box] |= area & (strong > .5) & use[box]
            area &= (strong > -.5) | where[box]
            diff = np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0)
            picked[where] = np.maximum(picked[where], top / K)
            if (least is None or float(np.abs(diff).max()) >= least) and where.sum() >= least_px:
                (rows if line == K else maybe).append({"where": where, "strength": round(top, 2), "diff": diff, "at": (y, x)})
            else:
                small += 1
            self._take(box, area, best, taken)
        picked = np.where(best > line, np.maximum(picked, best / K), picked)                                 # 多過ぎて止めた時の、残り
        return rows, maybe, small, float(best.max()) > line, picked


def _around(y, x, r) -> tuple:
    """(y, x) のまわり r px の囲み"""
    return np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]


def _top(v, box) -> tuple[int, int]:
    """囲みの中で一番高い所の、絵の中の場所"""
    dy, dx = np.unravel_index(int(v.argmax()), v.shape)
    return box[0].start + int(dy), box[1].start + int(dx)


def faint(R, z, use) -> np.ndarray:
    """印も理由も付かないまま黙って落ちる差を無くすための、最後の見方：見える所の中で、差が大きい方から WEAK の割合に入り、雑音より大きい所。
    傷とは言わない。R：順を付ける差（別の物・別の人との比較では、その場所の、ふだんの違いの何倍か）・z：雑音の何倍か。値は絵ごとに決まるので、明るさや階調が違う絵でも、付く広さが変わり過ぎない"""
    out = np.zeros(use.shape, bool)
    if not use.any():
        return out
    for s in SOFT:                                            # 小さい物と、少し広い物
        wide = lambda v: np.dstack([cv2.GaussianBlur(np.where(use, v[..., c], 0).astype(np.float32), (0, 0), s) for c in range(R.shape[-1])])      # noqa: B023, E731
        size, clear = np.sqrt((wide(R) ** 2).mean(-1)), np.abs(wide(z)).max(-1) * 2 * np.sqrt(np.pi) * s > ABOVE
        lab, n = ndimage.label(use & clear & (size > np.quantile(size[use], 1 - WEAK)), np.ones((3, 3)))
        out |= np.isin(lab, np.flatnonzero(np.bincount(lab.ravel(), minlength=n + 1) >= SPECK * s * s)) & (lab > 0)
    return out


def slip(m, Z, slope, slack, worn, use) -> bool:
    """この違いは、縁が slack px までずれた分と、重ねる時のさざ波（worn まで）だけで説明できるか。まわりごと切り出して見る

    物が太った・やせた時は、両側の縁が反対へ動くので、一つのずれでは説明できず、違いとして残る。さざ波は、ならすと消える。本当の変化は、ならしても残る"""
    x, y, w, h = PC.box(m)
    s = np.s_[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
    at = (cv2.dilate(m[s].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & use[s]
    e, G = Z[s][at].ravel(), np.stack([g[s][at].ravel() for g in slope], 1)
    H = G.T @ G + 1e-6 * np.eye(2) * max(float((G ** 2).sum()), 1e-9)
    d = np.linalg.solve(H, G.T @ e)
    far = float(np.quantile(slack[s][at], .9))
    if np.hypot(*d) > far:
        d = d * far / np.hypot(*d)
    rest = Z[s] - sum(g[s] * q for g, q in zip(slope, d))
    wave = rest - cv2.GaussianBlur(rest, (0, 0), 1.).reshape(rest.shape)
    calm = rest - np.clip(wave, -worn[s], worn[s])
    # 長い線の上に小さな傷が乗っていると、全体では線の分に埋もれる。いちばん残った所のまわりだけでも、同じ事を確かめる
    top = cv2.GaussianBlur(calm, (0, 0), 1.4).reshape(rest.shape)
    y, x = np.unravel_index(int(np.where(m[s], np.linalg.norm(top, axis=-1), 0).argmax()), at.shape)
    Y, X = np.mgrid[:at.shape[0], :at.shape[1]]
    for near in (at, at & (np.hypot(Y - y, X - x) <= 6)):
        n = near.sum() * rest.shape[-1]
        was = max(float((Z[s][near] ** 2).sum()) - n, 1e-9)
        now = min(float((rest[near] ** 2).sum()) - n, float((calm[near] ** 2).sum()) - .1 * n)
        if now > (1 - SLIP) * was:
            return False
    return True


def trace(z, R, use, soft, unit, down, rows, K, heavy) -> list:
    """線をたどる：短い線の窓 16 方向のどれかで「続いている」と見える所をつなぐ。

    * もう見つけた切れ端が同じ線の上にあれば、一つにまとめる（rows の "line" に同じ番号を書く）
    * 一か所ずつは弱くて言えなくても、長く続いていれば、線として見つける。戻り値は、その新しい線"""
    first = len(WI.ROUND)
    F = np.stack([WI.apply(z, WI.KERNELS[first + k]) / down[first + k] for k in range(WI.WAYS)])
    fine = WI.apply(z, WI.KERNELS[0])
    out, no = [], 0
    for sign in (1, -1):
        L = np.where(use, (F * sign).max(0), 0)
        lab, n = ndimage.label(L > TRACE, np.ones((3, 3)))
        if not n:
            continue
        mass = ndimage.sum(L - TRACE, lab, np.arange(1, n + 1))
        spots = ndimage.find_objects(lab)
        mine: dict = {}
        for r in rows:
            if np.sign(r["diff"][0]) == sign and not _round(r["where"]):
                ids = np.unique(lab[r["where"]])
                for k in ids[ids > 0]:
                    mine.setdefault(int(k), []).append(r)
        touched: dict = {}                                    # 触れている違いの、差の大きさ
        for r in rows:
            for q in np.unique(lab[r["where"]]):
                touched[int(q)] = max(touched.get(int(q), 0.), float(np.abs(r["diff"]).max()))
        for k in range(1, n + 1):
            group = mine.get(k, [])
            if not group and mass[k - 1] < heavy:
                continue
            s = spots[k - 1]
            m = lab[s] == k
            f = fine[s] * sign
            seen = np.any([r["where"][s] for r in group], 0) & m if group else m
            level = .5 * float(median(f[seen])) if group else .5 * float(np.quantile(f[m], .85))
            ridge = m & (f > max(level, 1.5 * unit[0]))        # 線の窓は太くぼけるので、幅は細かい窓で決める
            if not group and (ridge.sum() < 8 or _round(m)):
                continue
            if not group and k in touched:                     # もう言った物のすそなら、二度言わない。弱い物が触れているだけなら、強い線を捨てない
                if touched[k] >= .5 * float(np.abs(np.median(R[s][ridge], 0)).max()):
                    continue
                ridge = ridge & ~np.any([r["where"][s] for r in rows], 0)
                if ridge.sum() < 8:
                    continue
            where = np.zeros(z.shape, bool)
            where[s] = ridge
            no += 1
            if group:
                for r in group:
                    r["line"] = r.get("line", (sign, no))
                for r in rows:                                 # 切れ端の間を埋める。ほかの違いの場所は取らない
                    where &= ~r["where"]
                group[0]["where"] = group[0]["where"] | where
            else:
                y, x = np.unravel_index(int(np.where(where, L, 0).argmax()), z.shape)
                out.append({"where": where, "strength": round(float(K * mass[k - 1] / heavy), 2), "diff": np.median(R[where], 0), "at": (y, x), "line": (sign, no)})
    return out


def _round(m) -> bool:
    """丸い・かたまりの物か（線の切れ端でない）"""
    y, x = np.nonzero(m)
    if len(y) < 12:
        return False
    a, b = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([y, x]))), 0) + 1 / 12)
    return b < 2 * a
