"""良品との比べ：違いを、良品どうしのふだんの違いと見くらべる。範囲の中の物も、消さずに理由を付けて残す。"""
from __future__ import annotations


import cv2
import numpy as np
from scipy import ndimage

from . import habit as HB, palette as PL, rarity as RA, shapes as SH, windows as WI
from .say import phrase
from .work import median

# 良品どうしの違いの、いちばん大きい物の何倍までを「良品の範囲」、何倍からを「確か」と言うか（その間は候補）。良品が少ないほど、いちばん大きい物も小さく出るので、倍を上げる。
# 8 枚での 1.25 と 2 は、本物の基板写真（VisA、調整用の 32 枚）で決めた。ほかの枚数は、ふつうの散らばりなら同じ割合で偶然に越える倍（16 枚から先は、本物のすその重さを見て下げない）
GOODS = (2, 3, 4, 5, 6, 8, 12, 16), (3.16, 2.13, 1.73, 1.54, 1.4, 1.25, 1.08, 1.), (8.55, 4.37, 3.22, 2.65, 2.33, 2., 1.66, 1.5)
WANDER, FAR = 2, 8       # px：良品どうしで、部品の置き場所が動く分と、別の物どうし（人と人）で動く分
SHARED = .7                  # 良品のその所の違いが、傷らしい所の違いのこの割合より大きければ「似た違いがある」と数える
ODD = 1.5                                # 良品どうしの一番大きい違いの何倍を越えたら、くせとして引かないか
CLEAR = 5.5                              # その時の、雑音に対する強さの下限


def odd(z, goods, use) -> np.ndarray:
    """広く見て、良品どうしの違いの一番大きい所を、はっきり越えた所。くせ（しま・むら）は良品にも同じだけ出るので、越えた分は、くせではなく変化。
    z・goods：どちらも、雑音の何倍か"""
    out, far = np.zeros(use.shape, bool), np.ones((2 * WANDER + 1,) * 2, np.uint8)
    for s in HB.SIZES[1:]:
        wide = lambda v: np.abs(HB._blob(np.where(use, v, 0).astype(np.float32), s))                                 # noqa: E731
        most = cv2.dilate(np.max([wide(g) for g in goods], 0), far)
        out |= wide(z) > np.maximum(ODD * most, CLEAR)
    return out & use


def lines(goods) -> tuple[float, float]:
    """良品の枚数に応じた二つの線（良品どうしの一番大きい違いの何倍か）：(これより下は、良品の範囲の中, これより上は、確か)"""
    return tuple(float(np.interp(len(goods), GOODS[0], v)) for v in GOODS[1:])


def dull(sig, use, unit, down, K, goods, firm) -> np.ndarray:
    """見えにくさ：その場所で見つかる一番弱い傷（丸くて直径 8 px ほど）が、ふつうの所の何倍の強さか。雑音の多い所・縁の上・良品どうしでも違う所で大きい"""
    n = 2
    s = np.sqrt((sig ** 2).mean(-1))
    out = s / max(float(median(s[use])), 1e-30) * down[n] / unit[n]
    if goods is not None:
        far = np.ones((2 * WANDER + 1,) * 2, np.uint8)
        for g in goods:
            g = np.where(use[..., None], g / sig, 0).astype(np.float32)
            q = np.sqrt(sum(WI.apply(g[..., c], WI.KERNELS[n]) ** 2 for c in range(g.shape[-1])))
            out = np.maximum(out, s / max(float(median(s[use])), 1e-30) * firm * cv2.dilate(q, far) / (K * unit[n]))
    return np.where(use, np.maximum(out, 1), 0).astype(np.float32)


def brink(box, use) -> bool:
    """見えない所のすぐそばで、珍しさを測れない所か"""
    x, y, w, h = box
    far = RA.BRINK
    return not use[max(0, y - far):y + h + far, max(0, x - far):x + w + far].all()


def shapes(ref, goods, fit, now, use, laid, rules, base) -> list:
    """正常（良品）の範囲から外れた形。人と人では丸い影だけ、同じ設計の物と帯では線も"""
    n = len(goods)
    people = ref.loose and not laid.strip
    rate = {} if ref.loose or laid.strip else {"sure": rules.false_per_picture, "maybe": rules.maybe_per_picture}          # 一つずつ違う物では、偶然の数をここまで減らすと何も見えない。shapes の決まりのまま
    got = SH.beyond(now[..., 0], fit[..., 0] + goods[..., 0] * ((n - 1) / n), ~use, ("丸",) if people else ("丸", "線"), along=laid.strip, **rate)      # goods は、平均に自分が入っている分だけ大きくしてある。元の濃さに戻す
    if got is None:
        base["notes"].append(phrase("{0}の画像が {1} 枚しか無いので、丸い影{2}が、正常の範囲から外れているかは見ていない（{3} 枚から。8 枚以上がおすすめ）", '正常な人' if people else '良品', n, '' if people else 'や細い線', SH.FEW))
        return []
    base["shapes"] = {k: v for k, v in got[1].items() if not k.startswith("_")}
    return got[0]


def mix(rows, maybe, shapes, R, K, strip) -> tuple[list, list]:
    """形の強さで見つけた物を、差で見つけた物（確か, 候補）の列に混ぜる。同じ所にある物は、一つにする。
    strip：帯。帯にそった場所には意味が無いので、差だけで見つけた物は、縁のうねりを長くつないだだけの事がある。形でも確かな時だけ「確か」と言う"""
    grow = lambda s: cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0                            # noqa: E731
    if strip:
        backed = np.any([grow(s) for s in shapes if s["strength"] >= 1], 0) if any(s["strength"] >= 1 for s in shapes) else np.zeros(R.shape[:2], bool)
        rows, maybe = [r for r in rows if (backed & r["where"]).any()], maybe + [r for r in rows if not (backed & r["where"]).any()]
    for s in shapes:
        near, form = grow(s), {"kind": s["shape"], "side": s["side"]}
        same = [r for r in rows if (near & r["where"]).any()]
        for r in same:                                        # 差でも形でも見つかった：形の名前（一番強い物）だけを足す
            r.setdefault("form", form)
        if same:
            continue
        same = [r for r in maybe if (near & r["where"]).any()]
        if s["strength"] < 1 and same:
            continue
        where = _tight(s, R[..., 0])
        x, y = (int(round(v)) for v in s["at"])
        row = {"where": where, "strength": round(s["strength"] * K, 2), "rank": s["strength"], "diff": np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0), "at": (y, x), "near": s["times_people"], "form": form}
        if s["strength"] >= 1:
            maybe = [r for r in maybe if not any(r is q for q in same)]
            rows = rows + [row]
        else:
            maybe = maybe + [row]
    return rows, maybe


def rare(rows, maybe, found, R, goods, K) -> tuple[list, list]:
    """良品から引いた線で見つけた物（珍しい順）を、差で見つけた物（確か, 候補）の列に混ぜる。同じ所にある物は、一つにする"""
    for s in found:
        near, sure = cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0, s["times"] >= 1
        same, weak = ([r for r in q if (near & r["where"]).any()] for q in (rows, maybe))
        for r in same + weak:
            r["rate"] = min(r.get("rate", np.inf), s["rate"])
        if same or weak and not sure:
            continue
        where = np.any([s["where"], *(r["where"] for r in weak)], 0)
        row = {"where": where, "strength": round(max(s["times"] * K, *(r["strength"] for r in weak), 0.), 2), "rank": s["times"], "rate": s["rate"], "at": s["at"],
               "diff": np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0), "beyond": beyond(where, R, goods)}
        if sure:
            rows, maybe = rows + [row], [r for r in maybe if not any(r is q for q in weak)]
        else:
            maybe = maybe + [row]
    return rows, maybe


def tinted(rows, maybe, now, fit, goods, use, whole, K) -> tuple[list, list]:
    """良品のどの一枚にも無い色が乗った所（palette）を、見つけた物の列に足す。もう見つけた物に触れる所は、その事だけを書き足す。
    whole：くせを引く前の差。広く乗った色は、絵の「むら」として引かれている事がある"""
    base, sheets = np.median(fit + goods, 0), PL.look(now, fit + goods, use)
    for s in PL.find(sheets):
        near = cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        same = [r for r in rows + maybe if (near & r["where"]).any()]
        for r in same:
            r.setdefault("tint", _tint(s["times"], base, now, r["where"]))
        if not same:
            rows = rows + [{"where": s["where"], "strength": round(s["times"] / PL.LINE * K, 2), "rank": s["times"] / PL.LINE, "at": s["at"], "diff": np.median(whole[s["where"]], 0),
                            "beyond": beyond(s["where"], whole, goods), "tint": {**_tint(s["times"], base, now, s["where"]), "alone": True}}]           # alone：色の見方だけで見えた
    return rows, maybe


def parted(rows, maybe, found, R, goods, K) -> tuple[list, list]:
    """部品ごとの答え（parts）を、見つけた物の列に足す。一つの部品が変わったために出た切れ端は、その部品の一件にまとめる"""
    for s in found:
        near = cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        mine = [r for r in rows + maybe if r.get("part", {}).get("what") == s["what"] and (near & r["where"]).any() or "part" not in r and (near & r["where"]).sum() > .5 * r["where"].sum()]
        where = np.any([s["where"], *(r["where"] for r in mine)], 0)
        head = max(mine, key=lambda r: r["strength"], default={})
        row = {**head, "where": where, "strength": round(max(s["rank"] * K, head.get("strength", 0.)), 2), "rank": max(s["rank"], head.get("rank", 0.)), "at": tuple(int(v.mean()) for v in np.nonzero(where)),
               "diff": np.median(R[where], 0), "beyond": max(beyond(where, R, goods), *(r.get("beyond", 0.) for r in mine), 0.),
               "part": {"what": s["what"], "seen_by": list(dict.fromkeys([*head.get("part", {}).get("seen_by", []), *s["seen_by"]])), "pieces": len(mine)}}
        sure = s["sure"] or any(r is q for r in mine for q in rows)
        rows, maybe = ([r for r in q if not any(r is m for m in mine)] for q in (rows, maybe))
        rows, maybe = (rows + [row], maybe) if sure else (rows, maybe + [row])
    return rows, maybe


def closer(rows, maybe, found) -> tuple[list, list]:
    """近くで見た答え（closer）を、見つけた物に書き足す。候補のうち、近くで見ても良品の線を越えた物は、二つの見方がそろったので「確か」へ上げる"""
    for r, q in zip(rows + maybe, found):
        if q != {}:
            r["close"] = q or {"times": 0., "what": "same"}
    up = [r for r in maybe if r.get("close", {}).get("times", 0) >= 1]
    return rows + up, [r for r in maybe if not any(r is s for s in up)]


def _tint(times, base, now, on) -> dict:
    was, over = np.median(base[on], 0), np.median(now[on], 0)
    return {"times_goods": round(times, 1), **dict(zip(("base", "over"), PL.pair(was, over)))}


def _tight(s, R) -> np.ndarray:
    """形の強さの窓は、物より広い。良品の平均との差で、物そのものの広がりにしぼる"""
    w, h = s["box"][2:]
    part = np.s_[max(0, s["box"][1] - 6):s["box"][1] + h + 6, max(0, s["box"][0] - 6):s["box"][0] + w + 6]
    on, sign = s["where"][part], 1 if s["side"] == "高い" else -1
    around = cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    d = sign * cv2.GaussianBlur(R[part], (0, 0), .8)
    d = d - median(d[~around]) if (~around).sum() > 20 else d
    q = around & (d > .5 * np.quantile(d[on], .75))
    lab, _ = ndimage.label(q, np.ones((3, 3)))
    hit = np.unique(lab[on & q])
    q &= np.isin(lab, hit[hit > 0])
    out = np.zeros(R.shape, bool)
    out[part] = q if .15 * on.sum() < q.sum() < 2 * on.sum() else on
    return out


def beyond(m, R, goods, roam=WANDER, strip=None) -> float:
    """違う所 m の差が、良品どうしの違いの範囲から、どれだけ外れているか。1 なら、いちばん大きく外れた良品と同じ。良品の部品の置き場所も少しずれるので、まわり roam px の中で見る。
    strip：帯の向き（右, 下）。帯にそった向きには場所の意味が無いので、端から端までの中で見る"""
    ys, xs = np.nonzero(m)
    d = np.median(R[ys, xs], 0) if len(ys) > 4 else R[ys, xs].mean(0)
    way = np.float32(d / (np.linalg.norm(d) + 1e-30))
    if len(ys) > 2000:
        ys, xs = (v[:: len(ys) // 2000 + 1] for v in (ys, xs))
    here = float((R[ys, xs] @ way).mean())
    y0, y1, x0, x1 = max(0, ys.min() - roam), ys.max() + roam + 1, max(0, xs.min() - roam), xs.max() + roam + 1
    part = goods[:, y0:y1, x0:x1] @ way
    ys, xs, tall, wide = ys - y0, xs - x0, part.shape[1] - 1, part.shape[2] - 1
    at = lambda dy, dx: part[:, np.clip(ys + dy, 0, tall), np.clip(xs + dx, 0, wide)].mean(1)                              # noqa: E731
    mid = float(at(0, 0).mean())                              # 良品でも、いつも同じだけ違う所（正常な左右の差など）は、その分を引いて見る
    steps = np.linspace(-roam, roam, min(2 * roam, 8) + 1).astype(int)
    most = max(float(np.abs(at(dy, dx) - mid).max()) for dy in steps for dx in steps)
    if strip:
        ys, xs, part = ys + y0, xs + x0, goods @ way
        tall, wide = part.shape[1] - 1, part.shape[2] - 1
        size = abs(np.ptp(xs) * strip[0]) + abs(np.ptp(ys) * strip[1])
        for t in np.arange(-max(tall, wide), max(tall, wide) + 1, max(4., size / 3)):
            dy, dx = int(round(t * strip[1])), int(round(t * strip[0]))
            if ys.min() + dy >= 0 and ys.max() + dy <= tall and xs.min() + dx >= 0 and xs.max() + dx <= wide:
                most = max(most, *(float(np.abs(at(dy + int(round(q * strip[0])), dx - int(round(q * strip[1]))) - mid).max()) for q in (-WANDER, 0, WANDER)))
    return abs(here - mid) / (most + 1e-30)


def alike(m, R, goods, roam=WANDER) -> int:
    """良品のうち何枚に、同じ所（±roam px）で、同じ向きの、同じくらい（SHARED 倍以上）の違いがあるか"""
    ys, xs = np.nonzero(m)
    d = np.median(R[ys, xs], 0) if len(ys) > 4 else R[ys, xs].mean(0)
    way = np.float32(d / (np.linalg.norm(d) + 1e-30))
    k = len(ys) // 2000 + 1
    ys, xs = ys[::k], xs[::k]
    here, h, w = float((R[ys, xs] @ way).mean()), *R.shape[:2]
    steps = np.unique(np.linspace(-roam, roam, 5).astype(int))
    most = np.max([(goods[:, np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] @ way).mean(1) for dy in steps for dx in steps], 0)
    return int((most >= SHARED * here).sum())
