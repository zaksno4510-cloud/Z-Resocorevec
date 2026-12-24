"""部品の様子を、良品の同じ場所と比べる。一画素ずつの差では弱くしか出ない「あるべき物が無い・無いはずの物がある・崩れた」を、まとまりとして見る。

  view     小さな区画ごとに、良品のどれかに同じ眺めがあるか（1〜2 画素のずれは許す）
  texture  画素の段差の、強さ・細かさ・向きのそろい方。崩れた所・はんだの盛り上がり・こすれは、段差の向きがばらばらになる
  split    良品で一つだった画素の群の中に、新しい境目ができたか（群の割れ）
  outline  あった境目が、消えたり動いたりしたか（群の形）

どの見方も、良品を一枚ずつ抜いて残りと比べた時の、その場所の一番大きい値で割る。

見方どうしは混ぜない。それぞれが自分の線を持ち、どれか一つで見えれば知らせる。一つの点数にまとめると、
単独なら正しく見えていた物が、ほかの見方に打ち消されて消えた（基板 80 枚：混ぜると .96 → .88）。
"""
from __future__ import annotations

import cv2
import numpy as np

from .groups import _space
from .work import each

FEW = 5                                   # 良品がこれより少なければ、見ない
VIEW = 8                                  # 半分の細かさの画素：区画の幅（元の絵で 17 px）
LIGHT = .35                               # 明るさの違いは軽く、色あいの違いは重く見る（照り返しで動くのは、ほとんど明るさ）
TURN = np.float32([[LIGHT] * 3, [1.2247, 0, -1.2247], [-.7071, 1.4142, -.7071]]) / np.sqrt(3)
WIDE = 3., 6.                             # px：段差の性質をまとめる広さ
PRIOR = 4.                                # 場所ごとのばらつきに混ぜる、絵の全体のばらつき（良品の枚数として）
RIM = 4                                   # px：物の外との境から、これだけ内側を見る
STEP = 2.                                 # 境目と数える、色の段の差（CIELAB の ΔE）
LOW = .3                                  # 新しい境目・消えた境目の強さは、これより下を区別しない（ΔE をまわりとならした値）
GONE = 20.                                # 無くなった・現れたと言う色の遠さ
LEAST = 25                                # px：これより狭い所は、部品の答えにしない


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


def _border(v, see):
    """(境目の線だけに細らせた、段の強さ, 段の強さ)"""
    s = _soft(_space(np.where(see[..., None], v, 0)), 1.)
    s = s if s.ndim == 3 else s[..., None]
    gx, gy = (cv2.Sobel(s, cv2.CV_32F, *o, scale=1 / 8).reshape(s.shape) for o in ((1, 0), (0, 1)))
    xx, yy, xy = (gx ** 2).sum(-1), (gy ** 2).sum(-1), (gx * gy).sum(-1)
    g = np.sqrt((xx + yy + np.sqrt((xx - yy) ** 2 + 4 * xy * xy)) / 2)
    way = .5 * np.arctan2(2 * xy, xx - yy)
    y, x = np.mgrid[:g.shape[0], :g.shape[1]].astype(np.float32)
    beside = lambda k: cv2.remap(g, np.float32(x + k * np.cos(way)), np.float32(y + k * np.sin(way)), cv2.INTER_LINEAR)       # noqa: E731
    return g * ((g >= beside(1)) & (g >= beside(-1))) * cv2.erode(np.uint8(see), _disc(3)), g


def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def _broken(now, goods, see, core):
    """群が割れた（良品のどれにも無い所の新しい境目）・形が変わった（良品の全部にある境目が消えた）：良品の一枚抜きの何倍か：(今の絵, [良品…])"""
    n = np.maximum(_soft(see, 3.), .1)
    lines, steps = (np.stack(q) for q in zip(*each(lambda v: _border(v, see), [now, *goods])))
    wide, tight = (np.stack([cv2.dilate(q, _disc(k)) for q in steps]) for k in (2, 1))

    def seen(i, others):
        new = np.maximum(lines[i] - wide[others].max(0) - STEP, 0)
        gone = np.maximum(tight[others].min(0) - wide[i] - STEP, 0) * (np.median(lines[others], 0) > 0)
        return np.stack([_soft(np.minimum(q, 30), 3.) / n for q in (new, gone)]) * core
    k = np.arange(1, len(goods) + 1)
    own = np.stack([seen(i, np.delete(k, i - 1)) for i in k])
    near = np.stack([[cv2.dilate(q, np.ones((9, 9), np.uint8)) for q in two] for two in own])
    floor = np.maximum(np.median(own.max((2, 3)), 0), LOW)[:, None, None]
    times = lambda q, rest: q / ((rest.max(0) + floor) / 2)                                               # noqa: E731
    return times(seen(0, k), near), [times(own[i], np.delete(near, i, 0)) for i in range(len(goods))]


def look(now: np.ndarray, goods: np.ndarray, use: np.ndarray) -> dict | None:
    """now 今の絵（高さ, 幅, 色）・goods 良品（枚, 高さ, 幅, 色。同じ場所と明るさに置いた物）・use 比べた所
    → モードごとに {times 良品どうしの違いの何倍か, heights 良品の一枚抜きの、一枚ごとの一番高い値（高い順）}。

    二つは混ぜない。部品がわずかに傾くと段差だけが、色が変わると眺めだけが動くので、平均すると互いに弱め合う"""
    core = cv2.erode(np.uint8(use), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    if len(goods) < FEW or core.sum() < 400:
        return None
    out = {}
    for mode, got in (("view", _views(now, goods, use)), ("texture", _rough(now, goods, use, core))):
        times, kin = _against(*got, core)
        out[mode] = {"times": times, "heights": np.sort([float(k.max()) for k in kin])[::-1]}
    if now.shape[-1] == 3:
        mine, kin = _broken(now, goods, use, core)
        for j, mode in enumerate(("split", "outline")):
            out[mode] = {"times": mine[j], "heights": np.sort([float(k[j].max()) for k in kin])[::-1]}
    return out


# ---- あるべき物が無い・無いはずの物がある ----
SAME = 1.15                               # まわりの色からの遠さが、もう片方のこの倍より遠い側に、物が居る
HALF = .8                                 # 名前の付かない所の広がり：線の高さの、この割合より高い画素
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
    for what, m in (("missing", gone), ("unexpected", extra), ("altered", other)):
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


def _unnamed(seen, line, rows, use) -> list[dict]:
    """どれかの見方では良品に無い違いなのに、色の遠さが足りず、どの部品の答えにも入らなかった所。黙って落とさず、「様子が違う」候補として残す"""
    told = np.any([np.zeros(use.shape, bool), *(r["where"] for r in rows)], 0)
    told = cv2.dilate(np.uint8(told), np.ones((9, 9), np.uint8)) > 0
    loud = np.max([s["times"] / line[k][0] for k, s in seen.items()], 0)
    n, lab, box, _ = cv2.connectedComponentsWithStats(np.uint8(loud >= HALF))
    out = []
    for k in range(1, n):
        x, y, w, h, px = box[k]
        cut = np.s_[y:y + h, x:x + w]
        on = lab[cut] == k
        if px < LEAST or loud[cut][on].max() < 1 or told[cut][on].any():
            continue
        where = np.zeros(use.shape, bool)
        where[cut] = on
        out.append({"what": "altered", "where": where, "times": {m: float(s["times"][where].max()) for m, s in seen.items()}, "px": int(px), "vague": True})
    return out


def whole(seen: dict) -> dict:
    """絵全体で、良品からどれだけ外れているか。times：一番外れた所が、ふつうの良品（一枚抜いて残りと比べた時の、真ん中の一枚）の何倍か。
    goods_most：良品どうしでも、一番外れた一枚はここまで行く。by：見方ごと。

    times は眺めと段差の強い方だけ。割れ・形まで入れて強い方を取ると、見分けは悪くなった（場所の答えには使う）"""
    base = {k: max(.5, float(np.median(s["heights"]))) for k, s in seen.items()}
    by = {k: round(float(s["times"].max()) / base[k], 3) for k, s in seen.items()}
    return {"times": max(by["view"], by["texture"]), "goods_most": round(max(float(seen[k]["heights"][0]) / base[k] for k in ("view", "texture")), 3), "by": by}


def tell(now: np.ndarray, goods: np.ndarray, use: np.ndarray, seen: dict | None = None) -> list[dict]:
    """部品ごとの答え（はっきりした順）：what
      missing       あるべき物が無い（曲がった・外れた物は、元の所に missing、行った先に unexpected と出る）
      unexpected    無いはずの物がある
      altered       物はあるが、色や形が違う（崩れ・焦げなど）
    sure は、良品を一枚ずつ抜いた時の一番高い値を、どちらかの見方で超えたか。良品の真ん中の高さより低い物は、言わない"""
    seen = seen or look(now, goods, use)
    if seen is None:
        return []
    line = {k: (max(1., float(s["heights"][0])), max(.5, float(np.median(s["heights"])))) for k, s in seen.items()}
    rows = places(now, goods, use, seen)
    rows += _unnamed(seen, line, rows, use)
    for r in rows:
        r["px"] = int(r["where"].sum())
        r["sure"] = not r.get("vague") and any(r["times"][k] >= line[k][0] for k in line)
        r["seen_by"] = [k for k in line if r["times"][k] >= line[k][1]]
        r["line"] = {k: line[k][0] for k in line}
        r["rank"] = max(r["times"][k] / line[k][0] for k in line)
    return sorted((r for r in rows if r["seen_by"]), key=lambda r: -r["rank"])
