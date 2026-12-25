"""色の見本帳：その場所の下地に、良品では見た事のない色が乗っていないかを見る。

金属の照り返しやはんだの光り方は、良品でも一枚ずつ大きく変わる。差の大きさを、その場所のばらつきで割ると、部品が無くなっても、さびが付いても、
光り方の揺れに紛れる。そこで、差ではなく色そのものを見る：良品のその場所（まわり REACH px）に出てくる色を全部集めて見本帳とし、今の色が、そのどれからも
どれだけ遠いかを測る。照り返しは見本帳にあるので近く、さびの赤茶・焦げの黒・下地が見えた色は遠い。遠さの物差しは、良品を一枚抜いて、残りの良品の見本帳で測った遠さの一番大きい値。

「さび」のような名前は言わない。下地の色と、乗った色だけを言う。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL
from . import strand as ST
from .base import CompareError
from .kit import grow, soft
from .say import phrase
from .work import each, median

GRAY = .35                                # 明るさの違いは軽く、色あいの違いは重く見る（照り返しで動くのは、ほとんど明るさ）
FINE = .8                                 # px：一画素ずつの雑音をならす
WIDE = 4.                                 # px：この広さでまとめて見る
REACH = tuple((x, y) for x in (-2, 0, 2) for y in (-2, 0, 2)) + ((4, 0), (-4, 0), (0, 4), (0, -4))        # px：見本帳に入れる、まわりの場所
LINE = 2.                                 # 一枚抜いた良品の、一番大きい遠さの何倍から言うか
FEW = 5                                   # 良品がこれより少なければ、見本帳が足りない
LEAST = 5                                 # px
EVEN = .05                                # 明るさの違いがこの割合より小さければ、色あいだけの違い
TURN = np.float32([[GRAY, GRAY, GRAY], [1.2247, 0, -1.2247], [-.7071, 1.4142, -.7071]]) / np.sqrt(3)     # 赤・緑・青 → 明るさ・赤み・緑み


def _apart(a, b, dx, dy):
    """a と、(dx, dy) だけずらした b との、色の遠さ（二乗）"""
    q = np.empty_like(b)
    h, w = b.shape[:2]
    dy, dx = dy % h, dx % w
    q[dy:, dx:], q[:dy, dx:], q[dy:, :dx], q[:dy, :dx] = b[:h - dy, :w - dx], b[h - dy:, :w - dx], b[:h - dy, w - dx:], b[h - dy:, w - dx:]
    np.subtract(a, q, out=q)
    np.multiply(q, q, out=q)
    return q[..., 0] + q[..., 1] + q[..., 2]


def look(now: np.ndarray, goods: np.ndarray, use: np.ndarray) -> np.ndarray:
    """now 今の絵・goods 良品（どちらも、同じ場所と明るさに置いた物。枚, 高さ, 幅, 3 色）→ 遠さが、良品の一番大きい値の何倍か"""
    x, book = soft(now, FINE) @ TURN.T, [soft(g, FINE) @ TURN.T for g in goods]
    far, own = np.full(use.shape, np.inf, np.float32), np.full((len(book), *use.shape), np.inf, np.float32)

    def beside(i):
        """良品 i から見た、今の絵の遠さと、ほかの良品との遠さ。一枚ずつ抜いて、残りと比べる。i から j を見た遠さは、ずらす向きを逆にすれば、j から i を見た遠さ"""
        g, near, rest = book[i], np.full(use.shape, np.inf, np.float32), np.full((i + 1, *use.shape), np.inf, np.float32)
        for dx, dy in REACH:
            np.minimum(near, _apart(x, g, dx, dy), out=near)
            for j in range(i):
                d = _apart(book[j], g, dx, dy)
                np.minimum(rest[j], d, out=rest[j])
                np.minimum(rest[i], np.roll(d, (-dy, -dx), (0, 1)), out=rest[i])
        return near, rest
    for i, (near, rest) in enumerate(each(beside, range(len(book)))):
        np.minimum(far, near, out=far)
        np.minimum(own[:i + 1], rest, out=own[:i + 1])
    n = soft(use, WIDE) + 1e-3
    wide = lambda d: soft(np.where(use, np.sqrt(d), 0), WIDE) / n                                       # noqa: E731
    most = cv2.dilate(np.max([wide(d) for d in own], 0), np.ones((5, 5), np.uint8))
    return np.where(use, wide(far) / np.maximum(most, max(float(median(most[use])), 1e-6)), 0).astype(np.float32)


def find(times: np.ndarray) -> list[dict]:
    """見た事のない色が乗っている所（遠い順）"""
    lab, n = ndimage.label(times > LINE, np.ones((3, 3)))
    out = [{"where": lab == k, "times": float(times[lab == k].max()), "at": tuple(int(v) for v in np.unravel_index(int(np.where(lab == k, times, 0).argmax()), times.shape))} for k in range(1, n + 1)]
    return sorted((r for r in out if r["where"].sum() >= LEAST), key=lambda r: -r["times"])


def name(rgb) -> str:
    """色の呼び名（0〜255 の、赤・緑・青）"""
    r, g, b = (float(v) for v in rgb)
    top, low = max(r, g, b), min(r, g, b)
    if top < 45:
        return "黒"
    if top - low < max(14., .13 * top):
        return "白" if low > 205 else "明るい灰色" if low > 135 else "灰色" if low > 75 else "暗い灰色"
    hue = (60 * ((g - b) / (top - low)) if top == r else 60 * ((b - r) / (top - low)) + 120 if top == g else 60 * ((r - g) / (top - low)) + 240) % 360
    if hue < 48 or hue >= 340:
        return "赤" if (hue < 12 or hue >= 340) and top - low > .55 * top else "赤茶色" if hue < 24 or hue >= 340 else "茶色" if top < 190 else "だいだい色"
    return next(n for h, n in ((70, "黄色"), (165, "緑"), (200, "水色"), (260, "青"), (341, "紫")) if hue < h)


def pair(was, over) -> tuple[str, str]:
    """下地と、乗った色の呼び名。同じ呼び名になる時は、どちらへ違うかを足す"""
    a, b = name(was), name(over)
    if a == b:
        d = float(np.mean(over)) - float(np.mean(was))
        b = phrase("暗い方へ違う{0}", b) if d < -8 else phrase("明るい方へ違う{0}", b) if d > 8 else phrase("色あいの違う{0}", b)
    return a, b


# ---- 一枚だけで見る（皮膚・臓器など。人によって形が違い、同じ場所の良品が無い物）----
ALONE = 3.                                # 下地の色のばらつきの何倍から「乗っている」と言うか
DARK = 40                                 # 画面のふちにつながる、これより暗い所（レンズの外の黒いふちなど）は、見ない
MANY = 40000                              # 下地を合わせるのに使う画素の数


NEAR = .04                                # すぐ近くの下地：絵の幅の、この割合の広さの、真ん中の色
CLOSE = 2.5                               # その辺りの色のばらつきの何倍から言うか（目の奥の写真で、線の層を除いて、傷でない所に付く色が 9% になる高さ）
THIN, FAR, FAT = 6.5, .03, 1.7            # 線：幅の何倍より長い・絵の幅の何割より長い・線の幅の何倍より太ければ、途中のふくらみ
SAME = .4                                 # 重ねた後の、細かい模様の似かたがこれより低ければ、同じ場所とは言えない（2 px ずれると .95、5 px で .78、大きく外れると 0 前後）
HOLE = 40                                 # px
LAYERS = {1: "細長くつながる物", 2: "下地より明るい", 3: "下地より暗い", 4: "色あいだけ違う", 5: "線の途中のふくらみ"}


def _seen(a, away=4):
    """見る所。見ないのは、画面のふちにつながる黒だけ。中にある黒い点は、乗っている色として見せる"""
    dark, _ = ndimage.label(soft(a, 1.5).max(-1) <= DARK)
    rim = np.unique(np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]]))
    seen = ndimage.binary_erosion(~np.isin(dark, rim[rim > 0]), iterations=away, border_value=1)
    if seen.sum() < 400:
        raise CompareError("ほとんどの所が、暗くて見えません")
    return seen


def _spots(times, line, base, a) -> list[dict]:
    lab, _ = ndimage.label(times > line, np.ones((3, 3)))
    out = []
    for no, box in enumerate(ndimage.find_objects(lab), 1):
        on = lab[box] == no
        if on.sum() >= LEAST:
            was, over = np.median(base[box][on], 0), np.median(a[box][on], 0)
            out.append({"where": (box, on), "box": [box[1].start, box[0].start, on.shape[1], on.shape[0]], "px": int(on.sum()), "times": round(float(times[box][on].max()), 1),
                        **dict(zip(("base", "over"), pair(was, over))), "base_rgb": [int(v) for v in was], "over_rgb": [int(v) for v in over]})
    return sorted(out, key=lambda r: -r["px"])


def _colour(picture) -> np.ndarray:
    a = np.float32(picture)
    if a.ndim != 3 or a.shape[2] != 3:
        raise CompareError("色の写真（赤・緑・青）だけを見られます")
    return a


def alone(picture: np.ndarray) -> dict:
    """一枚の色の写真から、下地（ゆるく広がる、一番多い色）と、その上に乗った色の所を分ける。
    → times 下地の色のばらつきの何倍か・seen 見た所・base 下地の色（画素ごと）・spots 乗っている所（広い順）"""
    a = _colour(picture)
    h, w = a.shape[:2]
    seen, x = _seen(a), (np.log(soft(a, 1.5) + 8) @ TURN.T) * 100         # 対数：明るさの傾きが、足し算になる
    Y, X = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    T = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1).astype(np.float32)
    T0, x0 = T[seen], x[seen]
    step = max(1, len(x0) // MANY)
    t, y = T0[::step], x0[::step]
    H, e = np.histogramdd(y, bins=[np.arange(y[:, c].min() - 3, y[:, c].max() + 6, 3) for c in range(3)])
    k = np.unravel_index(ndimage.gaussian_filter(H, 1.2).argmax(), H.shape)
    mid = np.float32([e[c][k[c]] + 1.5 for c in range(3)])    # 一番多い色から始め、合う所だけで、ゆるい傾きを直していく
    W = np.exp(-((y - mid) ** 2).sum(1) / 128)
    pull = np.diag([1e-3] + [len(y) * .004] * 2 + [len(y) * .016] * 3)
    for _ in range(15):
        A = t * W[:, None]
        co = np.linalg.solve(A.T @ t + pull, A.T @ (y - mid))
        d, n = np.sqrt(((y - mid - t @ co) ** 2).sum(1)), W > .3
        s = max(1.5, 1.2 * float(median(d[n]))) if n.sum() > 20 else 1.5
        W = np.clip(1 - (d / (4 * s)) ** 2, 0, None) ** 2
    under = mid + T0 @ np.float32(co)
    times, base = np.zeros((h, w), np.float32), np.zeros_like(a)
    times[seen] = np.sqrt(((x0 - under) ** 2).sum(1)) / s
    base[seen] = np.clip(np.exp(under / 100 @ np.linalg.inv(TURN).T) - 8, 0, 255)
    times = np.where(seen, soft(times, 1.5), 0)
    return {"times": times, "seen": seen, "base": base, "spots": _spots(times, ALONE, base, a), "share": float((times > ALONE).sum() / seen.sum())}


def near(picture: np.ndarray) -> dict:
    """すぐ近くの下地（まわりの真ん中の色）と違う色の所。地の色が場所ごとに変わる物（目の奥など）の、小さな点や斑点。
    細い血管や毛のような、もともとある物も出る"""
    a = _colour(picture)
    h, w = a.shape[:2]
    k = max(1, round(w / 350))                                # 下地は、粗い絵で求める
    seen, M = _seen(a, 8), TURN.copy()
    M[0] /= GRAY                                              # 照り返しの無い、近くどうしの比べなので、明るさも同じ重みで
    x = np.float32((np.log(soft(a, 1.) + 8) @ M.T) * 100)
    small = lambda q: cv2.resize(q, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)            # noqa: E731
    large = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)                                     # noqa: E731
    fill = ndimage.distance_transform_edt(small(np.float32(seen)) <= .9, return_distances=False, return_indices=True)     # 見ない所は、一番近い見た所の色で埋める
    X = small(x)[fill[0], fill[1]]
    low, high, r = X.min((0, 1)), X.max((0, 1)), max(3, int(NEAR * w / k) | 1)
    q = np.uint8((X - low) / (high - low + 1e-6) * 255)
    B = large(np.dstack([soft(cv2.medianBlur(q[..., c].copy(), r), r / 6) for c in range(3)]) / 255 * (high - low) + low)
    D = np.where(seen[..., None], x - B, 0)
    v = D[seen][::max(1, int(seen.sum()) // MANY)]            # 色の三つの向きを、普段のばらつきでそろえる。明るさはよく揺れ、色あいはあまり揺れない
    v = v - np.median(v, 0)
    v = v[(np.abs(v) <= 3 * 1.4826 * np.median(np.abs(v), 0) + 1e-3).all(1)]
    d = np.sqrt(((D @ np.linalg.cholesky(np.linalg.inv(np.cov(v.T) + .1 * np.eye(3))).astype(np.float32)) ** 2).sum(-1))
    s = large(np.float32(cv2.medianBlur(np.uint8(np.clip(small(np.minimum(d, 8))[fill[0], fill[1]] * 30, 0, 255)), r))) / 30 / 1.54       # 1.54：三つの向きの、普段の長さの真ん中
    times = np.where(seen, d / np.maximum(s, .6), 0).astype(np.float32)
    base = np.clip(np.exp(B / 100 @ np.linalg.inv(M).T) - 8, 0, 255)
    return {"times": times, "seen": seen, "base": base, "spots": _spots(times, CLOSE, base, a), "share": float((times > CLOSE).sum() / seen.sum())}


def _side(a, base, on) -> np.ndarray:
    """下地より明るい 2・暗い 3・色あいだけ違う 4"""
    ratio = np.log((a.mean(-1) + 8) / (base.mean(-1) + 8))
    return np.where(on, np.where(ratio > EVEN, 2, np.where(ratio < -EVEN, 3, 4)), 0).astype(np.uint8)


def layers(picture: np.ndarray, wide: dict, close: dict) -> np.ndarray:
    """乗っている所を、形と明るさで層（LAYERS の番号）に分ける。0：下地のまま。
    線（血管・毛・配線など）も消さない。線の途中で太くなる所は、線に混ぜず別の層にする"""
    a, w = soft(picture, 1.), picture.shape[1]
    over = close["times"] > CLOSE
    on = over | (wide["times"] > ALONE)                       # 広い物のまん中は、すぐ近くの下地では見えない。絵の全体の下地で見えた所を足す
    base = np.where(over[..., None], close["base"], wide["base"])
    out = _side(a, base, on)
    dark = a[..., 1] < base[..., 1]                           # 緑の値：血も、影も、ここが一番下がる
    for side in (True, False):                                # 暗い物どうし、明るい物どうしでつなぐ
        m = on & (dark == side)
        solid = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        gaps, n = ndimage.label(~solid)                       # 雑音で開いた小さな穴は、幅を測る前に埋める（線で囲まれた広い所は埋めない）
        solid |= np.isin(gaps, np.flatnonzero(np.bincount(gaps.ravel(), minlength=n + 1) <= HOLE))
        lab, _ = ndimage.label(solid, np.ones((3, 3)))
        for no, box in enumerate(ndimage.find_objects(lab), 1):
            c = lab[box] == no
            size = int(c.sum())
            if size < 30 or np.hypot(*c.shape) <= FAR * w or size > .6 * c.size:
                continue
            e = cv2.distanceTransform(np.pad(c.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            breadth = 2 * float(median(e[(e >= ndimage.maximum_filter(e, 3) - 1e-3) & c]))
            if size / breadth <= THIN * breadth:
                continue
            core = e > FAT * breadth / 2 + 1
            fat = grow(core, FAT * breadth / 2) if core.any() else core
            if (fat & c).sum() > .5 * size:                   # 大半が太い物は、細い所の付いた「かたまり」
                continue
            q, here = out[box], c & m[box]
            q[here] = 1
            q[here & fat] = 5
    return out


def answer(picture) -> dict:
    """alone と near の答えを、書き出せる形に"""
    v = np.float32(picture.stored)
    v = v * (255 / (255. if v.max() <= 255 else 65535.))
    wide, close = alone(v), near(v)
    kind = layers(v, wide, close)
    mm = (lambda n: {"mm2": round(n * picture.spacing[0] * picture.spacing[1], 3)}) if picture.spacing else lambda n: {}
    row = lambda i, s: {"no": i, **{k: s[k] for k in ("box", "px", "times", "base", "over", "base_rgb", "over_rgb")}, **mm(s["px"])}      # noqa: E731
    some = wide["spots"] or close["spots"]
    for s in close["spots"]:                                  # その所で一番広い層
        s["layer"] = int(np.bincount(kind[s["where"][0]][s["where"][1]], minlength=6)[1:].argmax()) + 1
    lines, numbers = ST.measure((kind == 1) | (kind == 5), close["times"])
    rest = [s for s in close["spots"] if s["layer"] not in (1, 5)]
    for s, b in zip(rest, ST.beside(numbers, [np.column_stack(np.nonzero(s["where"][1])) + [s["where"][0][0].start, s["where"][0][1].start] for s in rest])):
        s["beside"] = b
    if picture.spacing:                                       # 縦と横の間隔が同じ時だけ、mm でも言う
        for q in lines:
            for r in (q, *q["parts"]):
                if abs(picture.spacing[0] - picture.spacing[1]) < 1e-6 * picture.spacing[0]:
                    r["length_mm"] = round(r["length"] * picture.spacing[0], 3)
    h, w = kind.shape
    def spread(k):                                            # 個数・面積と、絵を縦横 4 つずつに分けた時の、場所ごとの面積
        lab, n = ndimage.label(kind == k, np.ones((3, 3)))
        size = np.bincount(lab.ravel())[1:]
        size = size[size >= LEAST]
        cells = [[int((kind[h * i // 4:h * (i + 1) // 4, w * j // 4:w * (j + 1) // 4] == k).sum()) for j in range(4)] for i in range(4)]
        return {"name": LAYERS[k], "share": round(float((kind == k).sum() / wide["seen"].sum()), 4), "places": int(len(size)), "px": int(size.sum()),
                **({"middle_px": float(median(size)), "largest_px": int(size.max())} if len(size) else {}), "cells_px": cells, **mm(int(size.sum()))}
    return {"name": picture.name, "verdict": "下地と違う色がある" if some else "下地と違う色は見つからない", "unseen": round(float(1 - wide["seen"].mean()), 4),
            "line": ALONE, "share": round(wide["share"], 4), "spots": [row(i, s) for i, s in enumerate(wide["spots"], 1)],
            "near": {"line": CLOSE, "share": round(close["share"], 4), "spots": [{**row(i, s), "layer": LAYERS[s["layer"]], **s.get("beside", {})} for i, s in enumerate(close["spots"], 1)]},
            "layers": [spread(k) for k in LAYERS], "lines": lines,
            "key": "図の色：緑＝細長くつながる物、黄から赤＝下地より明るい、水色から青＝下地より暗い、紫＝色あいだけ違う、白い線で囲んだ桃色＝線の途中のふくらみ。濃いほど、下地の色から遠い。斜線は見ていない所",
            "notes": ["下地は、この画像の中でゆるく広がる一番多い色とした。乗っている物が画面の半分より広いと、下地と取り違える事がある",
                      "色だけを見ている。下地と同じ色で、形だけが違う所は出ない。毛・血管・目盛りのような、もともとある物も出る", *([phrase("暗くて見ていない所が {0:.0%} ある", 1 - wide["seen"].mean())] if wide["seen"].mean() < .995 else [])],
            "_": {"wide": wide, "near": close, "layers": {"near": kind, "wide": _side(soft(v, 1.), wide["base"], wide["times"] > ALONE)}}}


def _deep(picture, got, hue: int | None = None) -> tuple[np.ndarray, int]:
    """線の太さを測るための、下地からの濃さ（対数。暗い線が正）と、使った色。色は、線が一番はっきり見える一つ"""
    v = np.float32(picture.stored)[..., :3]
    v = cv2.GaussianBlur(v * (255 / (255. if v.max() <= 255 else 65535.)), (0, 0), .6)
    far = np.log((got["_"]["near"]["base"] + 8) / (v + 8))
    if hue is None:
        on = got["_"]["layers"]["near"] == 1
        hue = int(np.abs(far[on]).mean(0).argmax()) if on.any() else 1
    return far[..., hue], hue


def together(before, now) -> dict:
    """前の絵 before と今の絵 now を重ね、同じ場所の線の太さを比べる。今の絵の答え（answer）に ages を足して返す"""
    if any(p.stored.ndim != 3 or p.stored.shape[2] < 3 for p in (before, now)):
        raise CompareError("色の写真（赤・緑・青）だけを見られます")
    old, new = answer(before), answer(now)
    now_, hue = _deep(now, new)
    old_, _ = _deep(before, old, hue)
    # 重ねる手がかりは、下地を引いた細かい模様。元の明るさのまま合わせると、丸いふちや大きな明暗だけがよく合って、回りを間違えても「合っている」と出る
    fine = []
    for v, got in ((old_, old), (now_, new)):
        out = cv2.dilate(np.uint8(~got["_"]["wide"]["seen"]), np.ones((9, 9), np.uint8)) > 0
        fine += [np.where(out, 0, np.clip(100 * v, -60, 60)).astype(np.float32)[..., None], out]
    laid = AL.align(fine[0], fine[2], fine[1], fine[3], True)
    ages = new["ages"] = {"before": before.name, "place": laid.told, "wider": [], "narrower": [], "gone": [], "new": [], "maybe": [], "notes": []}
    if laid.how not in ("重ねた", "そのまま", "大きさだけ合わせた") or laid.M.shape != (2, 3) or laid.agree < SAME:
        ages["notes"].append(phrase("前の画像と重ねられなかったので、線の太さは比べていない（細かい模様の似かた {0:.2f}）", laid.agree))
        return new
    M = np.vstack([laid.M, [0, 0, 1]])
    back = np.linalg.inv(M)
    move = lambda K: lambda y, x: (K[1, 0] * x + K[1, 1] * y + K[1, 2], K[0, 0] * x + K[0, 1] * y + K[0, 2])                    # noqa: E731
    size = float(np.hypot(laid.M[0, 0], laid.M[1, 0]))
    side = lambda q, v: median([v[tuple(np.int64(p["_path"][len(p["_path"]) // 2].round()))] for p in q["parts"]]) > 0           # noqa: E731
    rows, gone = [], []
    for sign in (1, -1):                                      # 暗い線と明るい線を、別々に
        rows += ST.follow([q for q in new["lines"] if side(q, now_) == (sign > 0)], sign * now_, sign * old_, move(M), size, ~old["_"]["wide"]["seen"])
        gone += ST.follow([q for q in old["lines"] if side(q, old_) == (sign > 0)], sign * old_, sign * now_, move(back), 1 / size, ~new["_"]["wide"]["seen"])
    many, about = ST.drift(rows)
    ages.update(about, wider=[c for c in many if c["sure"] and c["ratio"] > 1], narrower=[c for c in many if c["sure"] and c["ratio"] < 1], maybe=[c for c in many if not c["sure"]])
    for c in ST.lost(rows):
        ages["new" if c["sure"] else "maybe"].append({**c, "why": "new"})
    for c in ST.lost(gone):                                   # 前の絵の場所 → 今の絵の場所
        c["_path"] = np.column_stack(move(back)(c["_path"][:, 0], c["_path"][:, 1]))
        ages["gone" if c["sure"] else "maybe"].append({**c, "why": "gone", "at": [round(float(v), 1) for v in c["_path"][len(c["_path"]) // 2][::-1]], "width": round(c["width"] / size, 2)})
    for n, c in enumerate([*ages["narrower"], *ages["wider"], *ages["gone"], *ages["new"], *ages["maybe"]], 1):
        c["no"] = n
    if "all" not in about:
        ages["notes"].append(phrase("比べられる線が短く、普段のゆれが分からないので、太さの変化は言わない"))
    elif abs(about["all"] - 1) > .03:
        ages["notes"].append(phrase("線が全体に {0:.2f} 倍に見える。ぼけ・明るさ・撮影条件の違いかもしれないので、場所ごとの変化からは引いた", about["all"]))
    ages["notes"].append(phrase("太さの変化は、撮影条件（ピント・脈・瞳の大きさなど）でも動く。本当に変わったのか、どういう意味かは、見る人が決める"))
    return new
