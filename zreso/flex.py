"""立体の、なだらかなずれ（呼吸・体の置き方）を見つけて、前の立体を今の形に合わせる。考え方は平面の bend と同じ。

  節         立体の中に、よこ 16 画素ほどの間で節を置き、節ごとのずれを求める。節の間は、まっすぐつなぐ
  手がかり    縁や血管のように、値が変わっている所だけが、ずれを教える。のっぺりした所は、まわりの節からなだらかにつながる
  変わった所  新しくできた物・大きくなった物は、合わないのが当たり前なので、重みを下げる。ずれとして直してしまわない
  伸び縮み    となりの節とのずれの差には、ありそうな大きさ（STRETCH）と上限（LIMIT）がある。上限を超える動きは、ずれとは呼ばない
  体積        伸び縮みした所では、同じ物でも体積が変わって見える。前の体積を数える時のために、場所ごとの倍（swell）も出す

直せない物：胸の壁にそって肺がすべるような、境で食い違う動き。なだらかな動きだけを直す。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg
from .work import median

KNOT = 16.               # 画素（よこ）：節の間
SPLIT = 24               # 一番長い辺を、これより細かくは分けない
BLURS = 6., 3., 1.5, 1.  # 画素（よこ）：ぼかし方の順。大きく動いた所は、うんとぼかした立体から合わせる
STRETCH = .08            # となりの節との、ありそうな伸び縮み（1 標準偏差）。呼吸では 1 割ほど
LIMIT = .2               # これを超える伸び縮みは「なだらか」と言わない
FINE = .02               # 値の幅の 2 %：節の間をまっすぐつなぐ粗い表し方なので、雑音がこれより小さくても、これより細かくは信じない
FLAT = .5                # 1 画素ならした雑音が作る傾きの 2 乗の、雑音の 2 乗に対する割合（三つの向きの合計）
BENT = .15               # 画素：これより小さいずれは、無いとみなす
POINTS = 300000          # 一段で使う点の数
TURNS = 8                # 一段で回す回数の上限


@dataclass
class Flex:
    gap: float               # mm：節の間
    knot: np.ndarray         # 画素：節の間（奥, たて, よこ）
    d: np.ndarray            # mm：節ごとのずれ（3, 奥, たて, よこ）

    def at(self, p) -> np.ndarray:
        """今の立体の場所 p（画素。3, …）での、前の立体へのずれ（mm）"""
        q = np.asarray(p, np.float64) / self.knot.reshape(3, *[1] * (np.ndim(p) - 1))
        return np.stack([ndimage.map_coordinates(v, q, order=1, mode="nearest") for v in self.d])

    def slope(self, p, gt) -> np.ndarray:
        """場所 p（画素。3,）での、ずれの傾き（mm あたり mm。3×3）"""
        half = self.gap / 2 / np.float64(gt)
        ends = np.asarray(p, np.float64)[:, None] + np.concatenate([np.diag(half), -np.diag(half)], 1)
        v = self.at(ends)
        return (v[:, :3] - v[:, 3:]) / self.gap


class _Net:
    """節の網：点がどの升に入るか、升ごとの足し算を、節どうしの式に組み立てる"""

    def __init__(self, n):
        self.n, self.count = n, int(np.prod(n))
        cells = np.stack(np.meshgrid(*(np.arange(k - 1) for k in n), indexing="ij")).reshape(3, -1)
        self.cells = cells.shape[1]
        self.corner = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1)
        self.at = np.stack([np.ravel_multi_index(cells + c[:, None], n) for c in self.corner.T], 1)     # (升, 8)
        key = (self.at[:, :, None] * self.count + self.at[:, None, :]).ravel()
        pairs, self.slot = np.unique(key, return_inverse=True)
        self.slot = self.slot.reshape(self.cells, 8, 8)
        self.col = pairs % self.count
        self.start = np.searchsorted(pairs, np.arange(self.count + 1) * self.count)
        edges = []
        number = np.arange(self.count).reshape(n)
        for k in range(3):
            a, b = (np.take(number, r, k).ravel() for r in (range(n[k] - 1), range(1, n[k])))
            m = len(a)
            edges.append(sparse.csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[:m, :m], np.r_[a, b])), shape=(m, self.count)))
        self.stiff = sparse.vstack(edges).tocsr()

    def place(self, q):
        """q：節を単位とした場所（3, 点）→（升の番号, 8 つの節の重み（8, 点））"""
        low = np.clip(np.floor(q), 0, np.array(self.n)[:, None] - 2).astype(np.int64)
        t = np.clip(q - low, 0, 1)
        return np.ravel_multi_index(low, np.array(self.n) - 1), np.stack([np.prod(np.where(c[:, None] == 1, t, 1 - t), 0) for c in self.corner.T])

    def gather(self, cell, phi, w, g, e):
        """Σ w·(傾き)(傾き)ᵀ と Σ w·傾き·差 を、節ごとに"""
        add = lambda v: np.bincount(cell, weights=v, minlength=self.cells)                                   # noqa: E731
        data = np.zeros((len(self.col), 3, 3))
        both = [(i, j, w * g[i] * g[j]) for i in range(3) for j in range(i, 3)]
        for p in range(8):
            for q in range(p, 8):
                f = phi[p] * phi[q]
                for i, j, v in both:
                    s = add(f * v)
                    for a, b in {(p, q), (q, p)}:
                        for x, y in {(i, j), (j, i)}:
                            data[:, x, y] += np.bincount(self.slot[:, a, b], weights=s, minlength=len(data))
        r = np.zeros((self.count, 3))
        for p in range(8):
            for i in range(3):
                r[:, i] += np.bincount(self.at[:, p], weights=add(phi[p] * w * g[i] * e), minlength=self.count)
        return sparse.bsr_matrix((data, self.col, self.start), shape=(3 * self.count,) * 2), r

    def step(self, H, r, d, gap):
        """½ sᵀHs − rᵀs ＋（d＋s の伸び縮みの重さ）が一番小さくなる一歩 s。重さは 2 乗、LIMIT を超えると 20 乗で効く。必ず下る分だけ進む"""
        ease, n = 1 / (STRETCH * gap) ** 2, self.count
        far = lambda v: np.sqrt(((self.stiff @ v) ** 2).sum(1)) / gap / LIMIT                                # noqa: E731
        cost = lambda s: .5 * float((s * (H @ s.ravel()).reshape(n, 3)).sum()) - float((r * s).sum()) + .5 * ease * (LIMIT * gap) ** 2 * float((far(d + s) ** 2 + far(d + s) ** 20 / 10).sum())      # noqa: E731
        s = np.zeros((n, 3))
        now, own = cost(s), H.diagonal()
        for _ in range(12):
            v = d + s
            S = ease * (self.stiff.T @ self.stiff.multiply((1 + np.minimum(far(v), 4) ** 18)[:, None])).tocsr()
            whole = LinearOperator((3 * n,) * 2, matvec=lambda x: H @ x + (S @ x.reshape(n, 3)).ravel() + 1e-3 * x, dtype=float)
            most = 1 / (own + np.repeat(S.diagonal(), 3) + 1e-3)
            way, _ = cg(whole, (r - (H @ s.ravel()).reshape(n, 3) - S @ v).ravel(), rtol=1e-3, maxiter=300, M=LinearOperator((3 * n,) * 2, matvec=lambda x: most * x, dtype=float))
            way, t = way.reshape(n, 3), 1.
            while t > 1e-3 and cost(s + t * way) > now:
                t /= 2
            if t <= 1e-3:
                break
            s, was = s + t * way, now
            now = cost(s)
            if np.abs(t * way).max() < 1e-3 * gap or was - now < 1e-4 * (abs(now) + 1):
                break
        return s


def _sample(v, x):
    return ndimage.map_coordinates(v, x, order=1, mode="nearest").astype(np.float64)


def _unlike(e, s):
    """差 e の、ありそうになさ（外れは頭打ち）"""
    return float(np.log1p((e / s) ** 2 / 9).mean() * 9 / 2)


def bend(ref, test, off_ref, off_test, M, plus, gr, gt) -> tuple[Flex | None, dict]:
    """全体を重ねた後（x_ref = M x_test + plus、画素）に残る、なだらかなずれ。雑音で説明できる分しか合わなければ None。明るさは、合わせてから渡す"""
    gr, gt = np.float64(gr), np.float64(gt)
    flat, long = float(np.mean(gt[1:])), (np.float64(test.shape) - 1) * gt
    gap = max(KNOT * flat, float(long.max()) / SPLIT)
    net = _Net(tuple(int(k) for k in np.maximum(2, np.ceil(long / gap - 1e-6).astype(int) + 1)))
    out = Flex(gap, gap / gt, np.zeros((3, *net.n)))
    rng, d = np.random.default_rng(0), np.zeros((net.count, 3))
    for level, blur in enumerate(BLURS):
        soft = blur * flat                                                                                    # mm
        a, b = (ndimage.gaussian_filter(v, soft / g) for v, g in ((ref, gr), (test, gt)))
        sr, st = (np.maximum(1, (soft / 1.5 / g).astype(int)) for g in (gr, gt))                              # ぼかした分だけ、粗い升目で足りる
        a, b = a[:: sr[0], :: sr[1], :: sr[2]], b[:: st[0], :: st[1], :: st[2]]
        if min(a.shape) < 3 or min(b.shape) < 3:
            continue
        G = [np.gradient(a, g * s, axis=k).astype(np.float32) for k, (g, s) in enumerate(zip(gr, sr))]
        steep = ndimage.gaussian_filter(sum(v * v for v in G), np.minimum(2., np.maximum(.7, 2 * flat / gr / sr)))
        hole = off_ref[:: sr[0], :: sr[1], :: sr[2]].astype(np.float32) if off_ref.any() else None
        sharp = np.sqrt(sum(np.gradient(b, g * s, axis=k) ** 2 for k, (g, s) in enumerate(zip(gt, st)))).ravel()
        good = np.flatnonzero(~off_test[:: st[0], :: st[1], :: st[2]])
        if len(good) > POINTS:                                                                                # 値の変わっている所を多めに
            top = sharp[good] >= np.quantile(sharp[good], .8)
            sets = [(good[top], POINTS * 3 // 4), (good[~top], POINTS // 4)]
        else:
            sets = [(good, len(good))]
        picks = [(v if len(v) <= n else rng.choice(v, n, replace=False), len(v)) for v, n in sets]
        pick = np.concatenate([v for v, _ in picks])
        alone = float(np.prod(np.maximum(1, np.sqrt(4 * np.pi * ((soft / gt) ** 2 + (0, .27, .27))))) / np.prod(st))      # つながった雑音の、粗い升目の何点で独立な 1 個か
        share = np.concatenate([np.full(len(v), min(1., n / len(v) / alone)) for v, n in picks])
        p = np.stack(np.unravel_index(pick, b.shape)).astype(np.float64) * st[:, None]
        T = b.ravel()[pick].astype(np.float64)
        fine = FINE * float(np.subtract(*np.quantile(T, (.995, .005)))) + 1e-9
        cell, phi = net.place(p / out.knot[:, None])
        base = (M @ p + plus[:, None])
        edge = np.float64(ref.shape)[:, None] - 2
        for turn in range(TURNS):
            x = base + (phi[None] * d[net.at[cell].T].transpose(2, 0, 1)).sum(1) / gr[:, None]
            ok = ((x >= 1) & (x <= edge)).all(0)
            y = x[:, ok] / sr[:, None]
            if hole is not None:
                free = _sample(hole, y) < .01
                ok[ok] = free
                y = y[:, free]
            if ok.sum() < 1000:
                return None, {}
            W, g = _sample(a, y), np.stack([_sample(v, y) for v in G])
            e0, g2 = T[ok] - W, (g ** 2).sum(0)
            near, c = max(1., blur / 2) * flat * max(.1, .5 ** turn), float(median(e0))
            for _ in range(3):
                e = e0 - c
                s = 1.4826 * float(median(np.abs(e - median(e)))) + 1e-9
                wt = 1 / (1 + e * e / (9 * s * s + 9 * g2 * near ** 2)) ** 2
                c = float((wt * e0).sum() / (wt.sum() + 1e-30))
            clue = np.clip(1 - 2 * FLAT * (s / soft) ** 2 / np.maximum(_sample(steep, y), 1e-30), 0, 1)       # のっぺりした所の傾きは、雑音が作った物。手がかりに数えない
            H, r = net.gather(cell[ok], phi[:, ok], wt * clue * share[ok] / max(s, fine) ** 2, g, e0 - c)
            move = net.step(H, r, d, gap)
            d = d + move
            if np.abs(move).max() < .03 * flat or (level < len(BLURS) - 1 and np.abs(move).max() < .1 * soft):
                break
    out.d = d.T.reshape(3, *net.n)
    # 直した方が、はっきり良く合う時だけ使う
    x = np.stack([base, base + out.at(p) / gr[:, None]])
    ok = ((x >= 1) & (x <= edge[None])).all((0, 1))
    e0, e1 = (T[ok] - _sample(a, v[:, ok] / sr[:, None]) for v in x)
    e0, e1 = e0 - median(e0), e1 - median(e1)
    s = max(1.4826 * float(median(np.abs(e1))), 1e-9)
    better = float(((np.log1p((e0 / s) ** 2 / 9) - np.log1p((e1 / s) ** 2 / 9)) * 9 / 2 * share[ok]).sum())
    seen = out.at(p[:, ok])
    most = float(np.sqrt((seen ** 2).sum(0)).max())
    told = {"most_mm": round(most, 2), "middle_mm": round(float(median(np.sqrt((seen ** 2).sum(0)))), 2), "better": round(better, 1)}
    if most < BENT * flat or better < 3 * net.count:
        return None, told
    return out, told
