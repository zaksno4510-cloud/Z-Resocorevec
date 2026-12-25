"""場所：取り出した所をまとめ、変わり方の名前・値・動いた先を付ける。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import trait as TR, windows as WI
from .base import BROAD, digits
from .work import median

NEARBY = 4.                              # 大きさの何倍までの近さなら、同じ物が動いたとみなすか
JOIN = 10.                               # px：切れ端どうしのすき間が、長さの半分（ただしここまで）なら、一つの物
ALIKE = 4.                              # 差の大きさがこの倍より違う物は、近くても別の物
TELL = (3., 8., 20.)                     # px：見つけられる弱さを言う、丸い傷の直径
ROUND_ONE = "丸い影"      # 正常な人たちの範囲から外れた、丸い影（差ではなく、形の強さで見つけた物）の名前
PART = {"missing": "消えた", "unexpected": "増えた", "altered": "変わった"}                 # 部品ごとの答え → 変わり方の名前
OUTSIDE = "範囲の外"      # 別の物どうし（別の人たち・一本ずつ違う溶接）の台帳と比べた時の名前。前の絵ではないので、「増えた」「消えた」とは言えない


def shape_row(s, no, K, spacing) -> dict:
    size = {"kind": s["shape"], "side": s["side"], "diameter_px": s["diameter_px"], "times_people": s["times_people"]}
    mm = {}
    if spacing:
        size["diameter_mm"] = round(s["diameter_px"] * float(np.sqrt(spacing[0] * spacing[1])), 2)
        mm = {"mm2": round(s["px"] * spacing[0] * spacing[1], 4)}
    return {"no": no, "kind": ROUND_ONE, "at": s["at"], "box": s["box"], "px": s["px"], "strength": round(s["strength"] * K, 2), "difference": s["difference"], "was": s["was"], "now": s["now"], **mm, "shape": size}


def box(m) -> list:
    y, x = np.nonzero(m)
    return [int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1]


def limits(sig, use, unit, K, test, habits=()) -> list:
    """この絵で 9 割見つかるはずの、一番弱い差（値の単位で）。丸い傷・真ん中の雑音の所で。"""
    s = float(median(np.sqrt((sig[use] ** 2).mean(-1))))
    out = []
    for d in TELL:
        r = int(np.ceil(d)) + 1
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        disc = np.clip(d / 2 + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
        gain = 0.
        for k, u in zip(WI.KERNELS, unit):
            big = max(k.shape[0], disc.shape[0])
            pad = lambda v: np.pad(v, (big - v.shape[0]) // 2)                       # noqa: E731
            gain = max(gain, (min(h.seen(k, disc) for h in habits) if habits else float((pad(k) * pad(disc)).sum())) / u)
        if not gain > 0:                                      # 値が大き過ぎる・小さ過ぎて、計算に乗らない
            continue
        row = {"diameter_px": d, "least_difference": float(f"{(K + 1.28) / gain * s:.3g}")}
        if test.spacing:
            row["diameter_mm"] = round(d * float(np.mean(test.spacing)), 3)
        out.append(row)
    return out


def name_of(m, A, B, see, busy) -> str:
    """変わり方の名前。まわりの値と見比べて決める（物が何かは、見ていない）。"""
    x, y, w, h = box(m)
    big = np.s_[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
    inside = m[big].astype(np.uint8)
    ring = (cv2.dilate(inside, np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(inside, np.ones((5, 5), np.uint8)) > 0) & see[big] & (busy[big] == 0)
    if ring.sum() < 8:
        return "変わった"
    d = np.median(B[m], 0) - np.median(A[m], 0)
    s = float(d @ d) + 1e-30
    a, b = ((cv2.GaussianBlur(v[big], (0, 0), .8).reshape(*inside.shape, -1) @ d) / s for v in (A, B))      # 差の大きさを 1 とした目盛り
    on = inside > 0
    old, new = float(median(a[on])), float(median(b[on]))
    if new - old > .5:                                        # まわりの片側が前の値、反対側が今の値なら、境が動いた（物が太った・やせた・ずれた）
        like_old, like_new = (float((np.abs(b[ring] - v) < .3).mean()) for v in (old, new))
        if min(like_old, like_new) > .35:
            return "形が変わった"
    was, now = old - float(median(a[ring])), new - float(median(b[ring]))
    return "増えた" if abs(was) < .35 and now > .65 else "消えた" if abs(now) < .35 and was < -.65 else "変わった"


def _joined(rows) -> list:
    """同じ向きの差で、強さも近く、すき間が小さい物は一つとみなす（薄いひびは、途切れて見つかる）。戻り値は、まとまりの番号

    強さが大きく違う物はつながない。つなぐと、はっきりした傷が、まわりの薄く広い差の中に紛れる"""
    edge, long = [], []
    for r in rows:
        x, y, w, h = box(r["where"])                         # 囲みは一度だけ出す（違いが多い本物の絵では、組ごとに出し直すと、ここが一番重くなる）
        long.append(max(w, h))
        m = np.pad(r["where"][y:y + h, x:x + w], 1)
        y, x = (v + o - 1 for v, o in zip(np.nonzero(m & ~ndimage.binary_erosion(m)), (y, x)))
        step = max(1, len(y) // 200)
        edge.append(np.stack([y, x], 1)[::step])
    own, loud = list(range(len(rows))), [float(np.linalg.norm(r["diff"])) for r in rows]

    def top(k):
        while own[k] != k:
            k = own[k]
        return k
    for i in range(len(rows)):
        for j in range(i):
            if "part" in rows[i] or "part" in rows[j]:       # 部品ごとの答えは、もうまとまっている
                continue
            gap = max(2., min(JOIN, .5 * max(long[i], long[j])))
            if rows[i].get("line", 0) and rows[i].get("line", 0) == rows[j].get("line", 1):
                own[top(i)] = top(j)
                continue
            if float(rows[i]["diff"] @ rows[j]["diff"]) > 0 and max(loud[i], loud[j]) < ALIKE * min(loud[i], loud[j]) and np.abs(edge[i].mean(0) - edge[j].mean(0)).max() < 600 \
                    and np.sqrt(((edge[i][:, None] - edge[j][None]) ** 2).sum(-1).min()) <= gap:
                own[top(i)] = top(j)
    return [top(k) for k in range(len(rows))]


def levels(m, A, B) -> dict:
    """その場所の、過去の値（今の位置に重ねただけで、明るさは合わせていない）と今の値"""
    one = lambda v: [digits(q) for q in np.median(v[m], 0)]                                # noqa: E731
    was, now = one(A), one(B)
    return {"was": was[0] if len(was) == 1 else was, "now": now[0] if len(now) == 1 else now}


SLID = .7                                # px：まわりよりこれだけ多く動いていれば、「元の位置からずれている」と言う
STILL = .15                              # 一番動いた所の、この割合より動いていない境目は、「動いていない」
NOISE = .25                              # px：ずれの見積もりの、ふだんの誤差
BETWEEN = .2                             # 部品のずれには段があり、動いた所はどこも同じ量。呼吸は、中心から外へなだらかに減る。中間の量だけ動いた境目が、しっかり動いた境目の何割まで（部品 0、呼吸 .64〜15）
MOST_STILL = .6                          # 境目の何割が動いていなければ、「一か所だけ」と言うか。レンズのゆがみは、真ん中の 5 割弱が動かない


def slid(eased, bend, A, sig, use, numbers, K, error) -> list:
    """なだらかなずれを直す段が、直してしまった、一か所だけのずれ：[(答えの行, 場所)]。

    呼吸やレンズのゆがみなら、絵の広い範囲がいっしょに動く。境目のほとんどが動いていないのに、一か所だけが動いていれば、
    それは部品が元の位置からずれた跡。直して「違いは無い」と言うと、折れ・曲がり・外れを隠す"""
    gx, gy = (cv2.Sobel(cv2.GaussianBlur(np.float32(A), (0, 0), .8), cv2.CV_32F, *o, scale=1 / 8).reshape(A.shape) for o in ((1, 0), (0, 1)))
    slope = np.hypot(gx, gy)
    clear = (slope / sig).max(-1)
    edge = use & (clear > max(3., .3 * float(np.percentile(clear[use], 99))))              # はっきりした境目だけ。ざらつきの所のずれは、まわりから延ばした見当に過ぎない
    if edge.sum() < 60 or not eased.any():
        return []
    away = bend - np.median(bend[edge], 0)
    far = np.hypot(*away.transpose(2, 0, 1))
    c = slope.argmax(-1)[..., None]                           # 境目を横切る向きの動き。線にそった動きは、見えないので決まらない
    across = np.abs(sum(away[..., k] * np.take_along_axis(g, c, -1)[..., 0] for k, g in enumerate((gx, gy)))) / (slope.max(-1) + 1e-9)
    top = float(far[eased].max())
    if top < SLID or (across[edge] <= max(STILL * top, NOISE)).mean() < MOST_STILL:
        return []
    part = far[edge] / top
    if ((part > .25) & (part < .7)).sum() > BETWEEN * (part >= .7).sum():
        return []
    lab, n = ndimage.label(far > .4 * top)                    # いっしょに動いた広がりごとに、一件（板の右の縁と左の縁を、別々に言わない）
    lab[~eased] = 0
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 12 or (cv2.dilate(np.uint8(m), np.ones((7, 7), np.uint8)) * numbers).any():
            continue
        move = [round(-float(v), 2) for v in np.median(bend[m], 0)]
        size = float(np.hypot(*move))
        if size < SLID:
            continue
        ys, xs = np.nonzero(m)
        out.append(({"kind": "形が変わった", "at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": box(m), "px": int(m.sum()),
                     "strength": round(K * size / max(SLID, 4 * min(error, 1.)), 2), "difference": 0., "move": move, "trait": {"what": "shift", "move_px": round(size, 2)}}, m))
    return out


def eased(mask, bend) -> list:
    """ずれを直したら合った所のまとまり（大きい順）。move は、そこが動いた量（px、今の絵で右・下へ）"""
    if bend is None or not mask.any():
        return []
    lab, n = ndimage.label(cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)))
    lab[~mask] = 0
    out = []
    for k in np.argsort(-np.bincount(lab.ravel(), minlength=n + 1)[1:]) + 1:
        m = lab == k
        if m.sum() < 5:
            break
        out.append({"box": box(m), "px": int(m.sum()), "move": [round(-float(v), 2) for v in np.median(bend[m], 0)]})
        if len(out) >= 100:
            break
    return out


def places(rows, A, first, B, R, sig, see, test, numbers, loose=False) -> list:
    """取り出した所を、くっついた物どうしまとめ、種類と大きさを付ける。loose：別の物どうしの台帳と比べた時"""
    h, w = see.shape
    lay = np.zeros((h, w), np.uint8)
    for r in rows:
        lay[r["where"]] = 1
    group: dict = {}
    for k, r in zip(_joined(rows), rows):
        group.setdefault(k, []).append(r)
    out = []
    for g in sorted(group.values(), key=lambda g: -max(r.get("rank", r["strength"]) for r in g)):
        m = np.any([r["where"] for r in g], 0)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        no = len(out) + 1
        numbers[m & (numbers == 0) if m.sum() > BROAD * m.size else m] = no                  # 画像の半分より広い変化で、その中の小さい（先に見つけた、もっと強い）物を塗りつぶさない
        lead = max(g, key=lambda r: r.get("rank", r["strength"]))
        d = lead["diff"]
        kind = OUTSIDE if loose else PART[g[0]["part"]["what"]] if "part" in g[0] else name_of(m, first, B, see, lay)
        cy, cx = float(ys.mean()), float(xs.mean())
        row = {"no": no, "kind": kind, "at": [round(cx, 1), round(cy, 1)], "box": [x0, y0, x1 - x0, y1 - y0], "px": int(m.sum()), "strength": lead["strength"],
               "difference": digits(d[0]) if len(d) == 1 else [digits(v) for v in d]}
        if any("beyond" in r for r in g):
            row["times_goods"] = round(max(r["beyond"] for r in g if "beyond" in r), 1)
        if any(r.get("near") for r in g):
            row["times_near"] = round(max(r.get("near") or 0 for r in g), 1)
        if any("rate" in r for r in g):
            row["rarity"] = float(f"{min(r['rate'] for r in g if 'rate' in r):.2g}")
        if any("form" in r for r in g):
            row["form"] = max((r for r in g if "form" in r), key=lambda r: r.get("rank", r["strength"]))["form"]
        if any("tint" in r for r in g):
            row["tint"] = {**max((r["tint"] for r in g if "tint" in r), key=lambda q: q["times_goods"]), "alone": all(r.get("tint", {}).get("alone", False) for r in g)}
        if "part" in g[0]:
            row["part"] = g[0]["part"]
        row.update(lead.get("more", {}))
        if near := [r["close"] for r in g if "close" in r]:
            row["close"] = max(near, key=lambda q: q["times"])
        line = TR.of(m, first, B, d, loose)
        if line:
            row["trait"] = line
        row.update(levels(m, A, B))
        if test.spacing:
            row["mm2"] = round(int(m.sum()) * test.spacing[0] * test.spacing[1], 4)
        out.append(row)
    return out


def moved(rows, A, B, numbers) -> list:
    """逆向きの差が、同じ広さ・同じ強さで、すぐ近くに一組だけあれば、動いた。遠い物どうしはつながない（消えた物を「動いた」と言う方が危ない）。"""
    def wide(r):                                              # 画素より細かく測れていれば、そちらで比べる
        q = r.get("size", {})
        return q["area"][0] if "area" in q else q["width"][0] * q["length"][0] if "width" in q and "length" in q else r["px"]
    def lump(p, q):                                           # 面積で比べられる時や、隣り合う三日月どうしの時は、囲みの形までは求めない
        near = np.hypot(*np.subtract(p["at"], q["at"])) < 1.2 * max(*p["box"][2:], *q["box"][2:])
        return all("area" in r.get("size", {}) for r in (p, q)) or near and all({"area", "length"} & set(r.get("size", {})) for r in (p, q))
    size = lambda r: np.float64([wide(r), *np.atleast_1d(r["difference"])])                  # noqa: E731
    may = [r for r in rows if "part" not in r and (r["kind"] in ("消えた", "増えた", "形が変わった") or {"area", "width"} & set(r.get("size", {})))]
    fits: dict = {}
    for i, p in enumerate(may):
        for q in may[:i]:
            u, v = size(p), size(q)
            if p.get("peer") == q.get("peer") and max(u[0], v[0]) < 1.4 * min(u[0], v[0]) and np.linalg.norm(u[1:] + v[1:]) < .25 * np.linalg.norm(v[1:]) \
                    and (lump(p, q) or all(abs(x - y) <= max(2, .25 * max(x, y)) for x, y in zip(p["box"][2:], q["box"][2:]))) \
                    and np.hypot(*np.subtract(p["at"], q["at"])) < NEARBY * max(*p["box"][2:], *q["box"][2:]):
                fits.setdefault(p["no"], []).append(q)
                fits.setdefault(q["no"], []).append(p)
    for p in may:
        if len(fits.get(p["no"], [])) != 1 or len(fits[fits[p["no"]][0]["no"]]) != 1 or fits[p["no"]][0]["no"] < p["no"]:
            continue
        q = fits[p["no"]][0]
        both = np.isin(numbers, (p["no"], q["no"])).astype(np.uint8)
        hull = cv2.fillConvexPoly(np.zeros_like(both), cv2.convexHull(cv2.findNonZero(both)), 1)                     # 少しだけ動いた物は、二つの三日月の間に、物の中身がある。まわりは、二つを包んだ外側だけで見る
        around = (cv2.dilate(hull, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(hull, np.ones((7, 7), np.uint8)) == 0) & (numbers == 0)
        if around.sum() < 8:
            continue
        ground = np.median(B[around], 0)                      # 今の絵で、まわりと同じになった方が、元の所
        left = [float(np.linalg.norm(np.median(B[numbers == r["no"]], 0) - ground)) for r in (p, q)]
        old, new = (p, q) if left[0] < left[1] else (q, p)
        step = [round(new["at"][k] - old["at"][k], 1) for k in (0, 1)]
        old.update(kind="動いた（元の所）", to=new["no"], move=step, trait={"what": "shift"})
        new.update(kind="動いた（来た所）", came_from=old["no"], move=step, trait={"what": "shift"})
    return rows


def spots(boxes, near) -> list[int]:
    """すぐとなりどうしの所（細かく切れて見つかった一本のひび・二つの物にまたがる欠けなど）を、一か所と数えるための番号。boxes は (左, 上, 右, 下)、near px まで離れていてよい"""
    out = list(range(len(boxes)))
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            if a[0] - near <= b[2] and b[0] - near <= a[2] and a[1] - near <= b[3] and b[1] - near <= a[3]:
                old, new = out[i], out[j]
                out = [new if q == old else q for q in out]
    return out
