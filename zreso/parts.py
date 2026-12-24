"""部品の様子を、良品の同じ場所と比べる。一画素ずつの差では弱くしか出ない「部品が無い・曲がった・倒れた・崩れた」を、まとまりとして見る。

  眺め   小さな区画ごとに、良品のどれかに同じ眺めがあるか（1〜2 画素のずれは許す）
  段差   画素の段差の、強さ・細かさ・向きのそろい方。崩れた所・はんだの盛り上がり・こすれは、段差の向きがばらばらになる
  姿勢   無くなった部品の形を回し、ずらして、新しく現れた物に重ねる。近くの部品がもともと居る所には、来た事にできない

どちらの見方も、良品を一枚ずつ抜いて残りと比べた時の、その場所の一番大きい値で割る。1 を超えたら、良品どうしでは無かった違い。
"""
from __future__ import annotations

import cv2
import numpy as np

from .work import each

FEW = 5                                   # 良品がこれより少なければ、見ない
VIEW = 8                                  # 半分の細かさの画素：区画の幅（元の絵で 17 px）
LIGHT = .35                               # 明るさの違いは軽く、色あいの違いは重く見る（照り返しで動くのは、ほとんど明るさ）
TURN = np.float32([[LIGHT] * 3, [1.2247, 0, -1.2247], [-.7071, 1.4142, -.7071]]) / np.sqrt(3)
WIDE = 3., 6.                             # px：段差の性質をまとめる広さ
PRIOR = 4.                                # 場所ごとのばらつきに混ぜる、絵の全体のばらつき（良品の枚数として）
RIM = 4                                   # px：物の外との境から、これだけ内側を見る
GONE = 20.                                # 無くなった・現れたと言う色の遠さ
LEAST = 25                                # px：姿勢を測る、無くなった所の広さ
REACH, SWING = 30, 80                     # px・度：姿勢を探す広さ
MET = .7                                  # 重なりがこれより低ければ、「見当たらない」


def _soft(v, s):
    return cv2.GaussianBlur(np.float32(v), (0, 0), s)


def _box(v, n):
    return cv2.boxFilter(np.float32(v), -1, (n, n), borderType=cv2.BORDER_CONSTANT)


def _views(now, goods, see):
    """区画ごとの、一番似た良品との遠さ。良品の番では、自分を除いた残りと比べる：(今の絵, [良品…])"""
    h, w = see.shape
    half = lambda v: cv2.resize(np.float32(v), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)       # noqa: E731
    put = lambda v: half(np.float32(_soft(np.where(see[..., None], v, 0), .8) @ (TURN.T if v.shape[-1] == 3 else np.eye(v.shape[-1], dtype=np.float32))))           # noqa: E731
    on = half(see)
    n = np.maximum(_box(on, VIEW + 1), .15)
    all_ = [*map(put, goods), put(now)]                       # 最後が、今の絵

    def beside(i):
        """i 番と、それより前の全部との遠さ"""
        out = np.full((i, *on.shape), np.inf, np.float32)
        for j in range(i):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    d = all_[i] - np.roll(all_[j], (dy, dx), (0, 1))
                    np.minimum(out[j], _box(np.einsum("ijk,ijk->ij", d, d) * on, VIEW + 1) / n, out=out[j])
        return out
    best = np.full((len(all_), *on.shape), np.inf, np.float32)
    for i, far in enumerate(each(beside, range(len(all_)))):
        for j, d in enumerate(far):
            np.minimum(best[i], d, out=best[i])
            if i < len(goods):                                # 今の絵は、良品どうしの物差しに入れない
                np.minimum(best[j], d, out=best[j])
    grow = lambda v: cv2.resize(np.sqrt(np.maximum(v, 0)), (w, h), interpolation=cv2.INTER_LINEAR)                # noqa: E731
    return grow(best[-1]), [grow(v) for v in best[:-1]]


def _steps(v, see, wide):
    """段差の性質 5 つ。どれも対数か割合なので、明るさが少し違っても同じ値になる"""
    v = np.float32(v)
    g = np.dstack([v.mean(-1), v[..., 0] - v[..., 1], v[..., 2] - v[..., 1]]) if v.shape[-1] == 3 else v
    n = np.maximum(_soft(see, wide), .05)
    even = lambda q: _soft(q * see, wide) / n                                                             # noqa: E731
    deep = lambda q: q if q.ndim == 3 else q[..., None]                                                   # noqa: E731
    s = [deep(g), *(deep(_soft(g, k)) for k in (.7, 1.4, 2.8))]
    fine, middle, broad = (even(((a - b) ** 2).sum(-1)) for a, b in zip(s, s[1:]))
    gx, gy = (deep(cv2.Sobel(s[1], cv2.CV_32F, *o, scale=1 / 8)) for o in ((1, 0), (0, 1)))
    xx, yy, xy = (even((p * q).sum(-1)) for p, q in ((gx, gx), (gy, gy), (gx, gy)))
    steep = xx + yy
    one_way = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (steep + 4.)                                        # 1 向きがそろっている（まっすぐな縁）〜 0 ばらばら
    return np.stack([np.log(fine + 1), np.log(middle + 1), np.log(steep + 1), np.log(steep + 1) * (1 - one_way), np.log((fine + middle + 1) / (broad + 2))]).astype(np.float32)


def _rough(now, goods, see, core):
    """段差の性質が、良品の同じ場所からどれだけ離れているか：(今の絵, [良品…])"""
    see = np.float32(see)
    F = np.stack(each(lambda v: np.concatenate([_steps(np.where(see[..., None] > 0, v, 0), see, w) for w in WIDE]), [now, *goods]))
    x, F, k = F[0], F[1:], len(goods)
    mid = F.mean(0)
    apart = (F - mid) ** 2
    blur = lambda q: np.stack([_soft(v, 2.) for v in q])                                                  # noqa: E731
    total = blur(apart.sum(0))
    usual = np.median(total[:, core], 1)[:, None, None] / (k - 1)
    far = lambda f, m, v, n: np.sqrt(((f - m) ** 2 / ((v + PRIOR * usual) / (n + PRIOR) * (1 + 1 / n))).mean(0))       # noqa: E731
    return far(x, mid, total, k - 1), [far(F[i], (k * mid - F[i]) / (k - 1), np.maximum(total - blur(apart[i]) * k / (k - 1), 0), k - 1) for i in range(k)]


def _against(now, goods, core):
    """良品の一枚抜きで、その場所のまわりに出た一番大きい値の、何倍か：(今の絵, [良品を、残りの良品の一番大きい値で割った物…])"""
    G = np.stack(goods) * core
    near = np.stack([cv2.dilate(g, np.ones((9, 9), np.uint8)) for g in G])
    tops = lambda q: np.maximum(top := q.max(0), np.median(top[core]))                                    # noqa: E731
    return now * core / tops(near), [g / tops(np.delete(near, i, 0)) for i, g in enumerate(G)]


def look(now: np.ndarray, goods: np.ndarray, use: np.ndarray) -> dict | None:
    """now 今の絵（高さ, 幅, 色）・goods 良品（枚, 高さ, 幅, 色。同じ場所と明るさに置いた物）・use 比べた所
    → モードごとに {times 良品どうしの違いの何倍か, heights 良品の一枚抜きの、一枚ごとの一番高い値（高い順）}。

    二つは混ぜない。部品がわずかに傾くと段差だけが、色が変わると眺めだけが動くので、平均すると互いに弱め合う"""
    core = cv2.erode(np.uint8(use), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    if len(goods) < FEW or core.sum() < 400:
        return None
    out = {}
    for mode, got in (("眺め", _views(now, goods, use)), ("段差", _rough(now, goods, use, core))):
        times, kin = _against(*got, core)
        out[mode] = {"times": times, "heights": np.sort([float(k.max()) for k in kin])[::-1]}
    return out


# ---- あるべき物が無い・無いはずの物がある ----
SAME = 1.15                               # まわりの色からの遠さが、もう片方のこの倍より遠い側に、物が居る
PALETTE = 400                             # まわりの色の見本の数


def _nowhere(a, others, r=2):
    """a の画素が、others のどれの、すぐ近く（r px）にも無い度合い（一番近い色との遠さ）"""
    out = np.full(a.shape[:2], np.inf, np.float32)
    for b in others:
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d = a - np.roll(b, (dy, dx), (0, 1))
                np.minimum(out, np.einsum("ijk,ijk->ij", d, d), out=out)
    return np.sqrt(out)


def presence(now, goods, use) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(あるはずなのに無い画素, 無いはずなのにある画素, 物の色が変わった画素)。

    違う所を、そのまわりの変わっていない所（台・下地）の色と比べる。良品の側だけが下地と違えば「あるはずの物が無い」、
    今の絵の側だけが下地と違えば「無いはずの物がある」、両方が違えば「物はあるが、様子が違う」"""
    mean, soft = _soft(np.median(goods, 0), .7), _soft(now, .7)
    kin = [_soft(g, .7) for g in goods]
    lost, come = _nowhere(mean, [soft]), np.min(each(lambda g: _nowhere(soft, [g]), kin), 0)
    usual = np.max(each(lambda i: _nowhere(mean, [kin[i]]), range(len(kin))), 0)                           # 良品でも、これくらいは動く所
    lost = np.where(lost > usual + 6, lost, 0)
    hot = (np.maximum(lost, come) > GONE) & use
    wide = cv2.dilate(np.uint8(hot), np.ones((5, 5), np.uint8))
    n, lab, box, _ = cv2.connectedComponentsWithStats(wide)
    gone, extra, other = (np.zeros(use.shape, bool) for _ in range(3))
    for k in range(1, n):
        x, y, w, h, _ = box[k]
        cut = np.s_[max(0, y - 14):y + h + 14, max(0, x - 14):x + w + 14]
        m = (lab[cut] == k) & hot[cut]
        ring = (cv2.dilate(np.uint8(lab[cut] == k), np.ones((25, 25), np.uint8)) > 0) & (wide[cut] == 0) & use[cut]
        if m.sum() < 6 or ring.sum() < 40:
            other[cut] |= m
            continue
        book = mean[cut][ring]
        book = book[:: max(1, len(book) // PALETTE)]
        few = max(3, len(book) // 50)

        def off(v):
            d = np.sqrt(((v[:, None] - book[None]) ** 2).sum(-1))
            return np.partition(d, few, 1)[:, :few].mean(1)
        was, is_ = off(mean[cut][m]), off(soft[cut][m])
        a, b = np.zeros(m.shape, bool), np.zeros(m.shape, bool)
        a[m], b[m] = was > SAME * is_, is_ > SAME * was
        gone[cut] |= a
        extra[cut] |= b
        other[cut] |= m & ~a & ~b
    return gone, extra, other


def places(now, goods, use, seen: dict | None = None) -> list[dict]:
    """場所ごとの答え（強い順）：[{where 画素, times, what 無い・ある・動いた・様子が違う, (turn 度, move px)}]"""
    seen = seen or look(now, goods, use)
    if seen is None:
        return []
    core = cv2.erode(np.uint8(use), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    gone, extra, other = (cv2.morphologyEx(np.uint8(m), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0 for m in presence(now, goods, core))
    out = []
    for what, m in (("無い", gone), ("ある", extra), ("様子が違う", other)):
        n, lab, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(np.uint8(m), np.ones((3, 3), np.uint8)))
        for k in range(1, n):
            x, y, w, h, _ = box[k]
            cut = np.s_[y:y + h, x:x + w]
            on = (lab[cut] == k) & m[cut]
            if on.sum() < LEAST:
                continue
            where = np.zeros(use.shape, bool)
            where[cut] = on
            out.append({"what": what, "where": where, "times": {k: float(s["times"][where].max()) for k, s in seen.items()}, "px": int(on.sum())})
    return sorted(out, key=lambda r: -max(r["times"].values()))


def _pose(m, now) -> tuple[float, float, float, float]:
    """無くなった形 m を回し、ずらして、新しく現れた画素 now に重ねる：(重なる割合, 度, 右へ px, 下へ px)。

    now には、近くの部品がもともと居る所は入っていない。だから、隣の同じ形の部品を「動いて来た物」と取り違えない"""
    ys, xs = np.nonzero(m)
    mid = np.float64([xs.mean(), ys.mean()])
    P = np.float64([xs, ys]).T - mid
    far = REACH + int(np.abs(P).max()) + 4
    x0, y0 = (max(0, int(v) - far) for v in mid)
    win = np.pad(now[y0:int(mid[1]) + far, x0:int(mid[0]) + far], 1)
    if win.sum() < LEAST:
        return 0., 0., 0., 0.
    field = _soft(win, .7)

    def met(turn, dx, dy, Q):
        t = np.deg2rad(turn)
        q = Q @ np.float64([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + mid + [dx - x0 + 1, dy - y0 + 1]
        return float(cv2.remap(field, np.float32(q[:, :1]), np.float32(q[:, 1:]), cv2.INTER_LINEAR, borderValue=0).mean())
    worth = lambda t, dx, dy, Q: met(t, dx, dy, Q) - .002 * np.hypot(dx, dy) - .0005 * abs(t)             # 同じくらい合うなら、動きの小さい方  # noqa: E731
    some = P[:: max(1, len(P) // 100)]
    grid = [(worth(t, dx, dy, some), t, dx, dy) for t in range(-SWING, SWING + 1, 5) for dx in range(-REACH, REACH + 1, 3) for dy in range(-REACH, REACH + 1, 3)]
    best = (-9., (0., 0., 0.))
    for _, *start in sorted(grid, reverse=True)[:4]:
        p, step = np.float64(start), np.float64([2.5, 1.5, 1.5])
        v = worth(*p, P)
        while step[1] > .1:
            for j in range(3):
                for way in (1, -1):
                    q = p.copy()
                    q[j] += way * step[j]
                    if (u := worth(*q, P)) > v:
                        p, v = q, u
                        break
            step *= .7
        best = max(best, (v, tuple(p)))
    return met(*best[1], P), *best[1]


def _landed(m, turn, dx, dy) -> np.ndarray:
    """m を、その姿勢に置いた所"""
    ys, xs = np.nonzero(m)
    c = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D(c, -turn, 1.)
    M[:, 2] += dx, dy
    return cv2.warpAffine(np.uint8(m), M, m.shape[::-1], flags=cv2.INTER_LINEAR) > 0


def tell(now: np.ndarray, goods: np.ndarray, use: np.ndarray) -> list[dict]:
    """部品ごとの答え（はっきりした順）：what
      動いた        あるべき所から無くなり、近くに同じ形で現れた（turn 度・move px）
      無い          あるべき物が無い
      ある          無いはずの物がある
      様子が違う    物はあるが、色や形が違う（崩れ・焦げなど）
    sure は、良品を一枚ずつ抜いた時の一番高い値を、どちらかの見方で超えたか。良品の真ん中の高さより低い物は、言わない"""
    seen = look(now, goods, use)
    if seen is None:
        return []
    rows, line = places(now, goods, use, seen), {k: (s["heights"][0], float(np.median(s["heights"]))) for k, s in seen.items()}
    new = np.any([np.zeros(use.shape, bool), *(r["where"] for r in rows if r["what"] != "無い")], 0)
    lost = sorted((r for r in rows if r["what"] == "無い" and any(r["times"][k] >= line[k][1] for k in line)), key=lambda r: -r["px"])
    for r, got in zip(lost, each(lambda r: _pose(r["where"], new), lost)):
        if got[0] < MET or abs(got[1]) < 2 and np.hypot(*got[2:]) < 1.5:
            continue
        spot = cv2.dilate(np.uint8(_landed(r["where"], *got[1:])), np.ones((5, 5), np.uint8)) > 0
        mates = [q for q in rows if q["what"] in ("ある", "様子が違う") and (q["where"] & spot).sum() > .5 * min(q["px"], r["px"])]
        if not mates:
            continue
        r.update(what="動いた", turn=round(got[1], 1), move=[round(got[2], 1), round(got[3], 1)], was=r["where"], where=np.any([r["where"], *(q["where"] for q in mates)], 0),
                 times={k: max(q["times"][k] for q in (r, *mates)) for k in line})
        rows = [q for q in rows if not any(q is p for p in mates)]
    for r in rows:
        r["px"] = int(r["where"].sum())
        r["sure"] = any(r["times"][k] >= line[k][0] for k in line)
        r["seen_by"] = [k for k in line if r["times"][k] >= line[k][1]]
        r["rank"] = max(r["times"][k] / line[k][0] for k in line)
    return sorted((r for r in rows if r["seen_by"]), key=lambda r: -r["rank"])
