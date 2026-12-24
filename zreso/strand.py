"""細長くつながる物（血管・配線・ひび・毛など）の計測：太さ・長さ・枝分かれ・曲がり方と、ほかの変化との位置関係。

線を一画素の太さの芯まで細らせ、枝分かれの所で区切って、一本ずつ測る。何の線かは言わない。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, spatial

EIGHT = np.ones((3, 3))
STUB = 1.5                                # 太さの何倍より短い枝は、縁のでこぼこから出たひげとして芯から外す
STEP = 1.5                                # 芯の道筋をならす（点の数）。画素の段々で長さが伸びないように
LEAST = .3                                # px：太さの誤差は、これより小さいとは言わない（ぼけの分、少し太めに出る。3 px の線で +.4、5 px より太い線で +.1〜.3）
SHORT = 8                                 # px：これより短い区間は、太さと曲がり方を言わない


def thin(mask: np.ndarray) -> np.ndarray:
    """芯（Zhang と Suen の方法。両側から一皮ずつ、つながりを切らずにむく）"""
    a = np.pad(mask.astype(bool), 1)
    while True:
        gone = False
        for first in (True, False):
            y, x = np.nonzero(a)
            n = [a[y + dy, x + dx] for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            many, turns = sum(v.astype(np.int8) for v in n), sum((~n[i] & n[(i + 1) % 8]).astype(np.int8) for i in range(8))
            u, r, d, l = n[0], n[2], n[4], n[6]                                                              # noqa: E741
            side = ~(u & r & d) & ~(r & d & l) if first else ~(u & r & l) & ~(u & d & l)
            off = (many >= 2) & (many <= 6) & (turns == 1) & side
            a[y[off], x[off]] = False
            gone |= bool(off.any())
        if not gone:
            return a[1:-1, 1:-1]


def _cross(core) -> np.ndarray:
    """枝分かれの点：まわりを一周した時、線に三回より多く入る所"""
    p = np.pad(core, 1)
    n = [np.roll(p, s, (0, 1))[1:-1, 1:-1] for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
    return core & (sum((~n[i] & n[(i + 1) % 8]).astype(np.int8) for i in range(8)) >= 3)


def _walk(points) -> np.ndarray:
    """一本の区間の点を、端から順に並べる"""
    left, at = {tuple(p) for p in points}, None
    near = lambda p: [q for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (q := (p[0] + dy, p[1] + dx)) in left and q != p]             # noqa: E731
    at = min(left, key=lambda p: (len(near(p)), p))
    out = [at]
    left.discard(at)
    while many := near(at):
        at = min(many, key=lambda q: abs(q[0] - at[0]) + abs(q[1] - at[1]))                                  # 隣り合う方を先に、ななめは後に
        out.append(at)
        left.discard(at)
    return np.float64(out)


def _smooth(p) -> np.ndarray:
    if len(p) < 5:
        return p
    q = ndimage.gaussian_filter1d(p, STEP, axis=0, mode="nearest")
    q[0], q[-1] = p[0], p[-1]
    return q


def _breadth(depth, p) -> tuple[float, float] | None:
    """太さ：線に直角に切った断面で、一番深い所の半分の深さになる幅（真ん中の値と、その誤差）"""
    if len(p) < SHORT:
        return None
    t = np.gradient(ndimage.gaussian_filter1d(p, 3, axis=0, mode="nearest"), axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    r = np.arange(-30, 30.01, .25)
    at = p[2:-2, :, None] + np.stack([-t[2:-2, 1], t[2:-2, 0]], 1)[..., None] * r
    v = ndimage.map_coordinates(depth, at.transpose(1, 0, 2), order=1, mode="nearest")
    v = ndimage.uniform_filter1d(v, 5, axis=0, mode="nearest")                                               # 線にそって少しならす
    mid, wide = len(r) // 2, []
    for row in v:
        k = mid - 8 + int(row[mid - 8:mid + 9].argmax())
        half, i, j = row[k] / 2, k, k
        while i > 0 and row[i] > half:
            i -= 1
        while j < len(r) - 1 and row[j] > half:
            j += 1
        if row[k] > 0 and i > 0 and j < len(r) - 1:
            f = lambda a, b: (row[a] - half) / (row[a] - row[b] + 1e-9)                                      # noqa: E731
            wide.append((j - 1 + f(j - 1, j) - (i + 1 - f(i + 1, i))) * .25)
    if len(wide) < 3:
        return None
    w = np.float64(wide)
    return float(np.median(w)), float(1.4826 * np.median(np.abs(w - np.median(w))) / np.sqrt(max(len(w) / 5, 1)) * 1.25)


def measure(mask: np.ndarray, depth: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """mask 線の層・depth 下地からの遠さ（太さを測るため）→ つながった線ごとの答えと、線の番号の絵。長い順"""
    lab, n = ndimage.label(mask, EIGHT)
    core, half = thin(mask), cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    for _ in range(2):                                        # 短いひげを外すと、枝分かれが一本に戻る事があるので、二度
        cut = cv2.dilate(_cross(core).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        parts, k = ndimage.label(core & ~cut, EIGHT)
        if not k:
            break
        ends = core & (ndimage.convolve(core.astype(np.uint8), EIGHT.astype(np.uint8), mode="constant") == 2)
        size, tip = np.bincount(parts.ravel(), minlength=k + 1), np.bincount(parts[ends], minlength=k + 1)
        touch = np.zeros(k + 1, bool)
        touch[np.unique(parts[cv2.dilate(cut.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])] = True
        thick = ndimage.maximum(np.where(cut, half, 0), lab, range(n + 1)) if n else np.zeros(1)            # 枝分かれの所の、線の太さの半分
        first = np.zeros(k + 1, int)
        first[parts[parts > 0]] = lab[parts > 0]
        short = (tip == 1) & touch & (size < STUB * 2 * np.asarray(thick)[first])
        short[0] = False
        if not short.any():
            break
        core = thin(core & ~short[parts])
    forks, m = ndimage.label(cv2.dilate(_cross(core).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, EIGHT)
    mid = np.float64(ndimage.center_of_mass(forks > 0, forks, range(1, m + 1))).reshape(-1, 2)
    parts, k = ndimage.label(core & (forks == 0), EIGHT)
    rows = {}
    spots = ndimage.find_objects(parts)
    for no in range(1, k + 1):
        y, x = np.nonzero(parts[spots[no - 1]] == no)
        p = np.column_stack([y + spots[no - 1][0].start, x + spots[no - 1][1].start])
        if len(p) < 3:
            continue
        p = _walk(p)
        for back in (False, True):                            # 枝分かれの真ん中までつなぐ（区切る時に、まわりの点を外したので）
            p = p[::-1] if back else p
            if m and (d := np.linalg.norm(mid - p[-1], axis=1)).min() < 4:
                p = np.vstack([p, mid[d.argmin()]])
        p = _smooth(p)
        long = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        chord = max(float(np.linalg.norm(p[-1] - p[0])), 1.)
        row = {"_path": p, "from": [round(float(v), 1) for v in p[0][::-1]], "to": [round(float(v), 1) for v in p[-1][::-1]], "length": round(long, 1)}
        w = _breadth(depth, p)
        if w:
            row["width"] = [round(w[0], 2), round(float(np.hypot(w[1], LEAST)), 2)]
            row["bend"] = round(long / chord, 3)              # 道のり ÷ まっすぐの距離。1 なら、まっすぐ
        rows.setdefault(int(lab[tuple(np.int64(p[len(p) // 2].round()))]) or int(lab[tuple(np.int64(p[0].round()))]), []).append(row)
    out = []
    for no, box in enumerate(ndimage.find_objects(lab), 1):
        many = rows.get(no)
        if not many:
            continue
        here = np.unique(forks[lab == no])
        wide = [(r["width"][0], r["length"]) for r in many if "width" in r]
        out.append({"old": no, "box": [box[1].start, box[0].start, box[1].stop - box[1].start, box[0].stop - box[0].start], "length": round(sum(r["length"] for r in many), 1), "forks": int((here > 0).sum()),
                    **({"width": round(float(np.average([a for a, _ in wide], weights=[b for _, b in wide])), 2)} if wide else {}), "parts": sorted(many, key=lambda r: -r["length"])})
    out.sort(key=lambda r: -r["length"])
    turn = np.zeros(n + 1, np.int32)
    for i, r in enumerate(out, 1):
        turn[r.pop("old")] = i
    return [{"no": i, **r} for i, r in enumerate(out, 1)], turn[lab]


def beside(numbers: np.ndarray, places: list) -> list[dict]:
    """それぞれの所（画素の y, x の並び）から、一番近い線の番号と、縁から縁までの距離（px）。触れていれば 0"""
    on = np.column_stack(np.nonzero(numbers))
    if not len(on):
        return [{} for _ in places]
    tree = spatial.cKDTree(on)
    out = []
    for p in places:
        d, i = tree.query(p)
        k = int(d.argmin())
        out.append({"line": int(numbers[tuple(on[i[k]])]), "away": round(max(float(d[k]) - 1., 0.), 1)})
    return out


# ── 前の絵と今の絵で、同じ場所の線の太さを比べる ─────────────────────────────────────────────
WINDOW = 24                               # 芯の点の数：この長さごとに、太さを一つ言う
STEPS = 8                                 # 芯の点の数：この間隔で、ずらしながら見る
DRIFT = 3.                                # 線ごとの、普段のゆれの何倍から「変わった」と言うか
LITTLE = .06                              # 太さの違いが、この割合より小さければ言わない
LONG = 48                                 # px：これより長く続けば「変わった」。短い物は「はっきりしない」（枝分かれ・隣の線に触れた所の跳ねは、ほとんど短い）
FEW = 30                                  # 窓がこれより少なければ、普段のゆれが分からないので、太さの変化は言わない
GONE = .35                                # 濃さが、前のこの割合より薄ければ「見えなくなった」
REACHES = np.arange(-30, 30.01, .25)


def ribbon(v: np.ndarray, p: np.ndarray, at=None, soft: int = 1) -> np.ndarray:
    """芯 p にそって、直角に切った断面を並べた帯（点の数 × 241）。at は、この絵の場所を、もう一枚の絵の場所へ移す関数"""
    t = np.gradient(ndimage.gaussian_filter1d(p, 3, axis=0, mode="nearest"), axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    q = p[:, :, None] + np.stack([-t[:, 1], t[:, 0]], 1)[..., None] * REACHES
    y, x = q[:, 0], q[:, 1]
    if at is not None:
        y, x = at(y, x)
    return cv2.remap(np.float32(v), np.float32(x), np.float32(y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def girth(cut: np.ndarray) -> tuple[float, float, float] | None:
    """断面（下地からの濃さ、線が正）一つ → (太さ, 一番濃い所の濃さ, 真ん中のずれ)。両側の下地を引き、半分の濃さの幅を測る"""
    mid = len(cut) // 2
    k = mid - 16 + int(cut[mid - 16:mid + 17].argmax())
    top = cut[k]
    i = j = k
    while i > 0 and cut[i] > .5 * top:
        i -= 1
    while j < len(cut) - 1 and cut[j] > .5 * top:
        j += 1
    if top <= 0 or i == 0 or j == len(cut) - 1:
        return None
    wide = (j - i) * .25                                      # 粗い幅が分かったら、そのすぐ外を下地として、引き直す
    a, b = max(0, int(k - 1.6 * wide / .25)), min(len(cut), int(k + 1.6 * wide / .25) + 1)
    left, right = np.median(cut[a:max(i - int(.3 * wide / .25), a + 1)]), np.median(cut[min(j + int(.3 * wide / .25), b - 1):b])
    c = cut - np.interp(np.arange(len(cut)), [i, j], [left, right])
    top, i, j = c[k], k, k
    while i > 0 and c[i] > .5 * top:
        i -= 1
    while j < len(c) - 1 and c[j] > .5 * top:
        j += 1
    if top <= 0 or i == 0 or j == len(c) - 1:
        return None
    cross = lambda m, n: (c[m] - .5 * top) / (c[m] - c[n] + 1e-9)                                            # noqa: E731
    lo, hi = i + 1 - cross(i + 1, i), j - 1 + cross(j - 1, j)
    return float((hi - lo) * .25), float(top), float((hi + lo) / 2 - mid) * .25


def follow(lines: list, here: np.ndarray, there: np.ndarray, at, size: float = 1., hole: np.ndarray | None = None) -> list[dict]:
    """here の絵の線（measure の答え）の、同じ場所の太さを、二枚それぞれの元の画素で測る（置き直してから測ると、太さが変わって見える）。
    here と there は下地からの濃さ（線が正）、at は here の場所 → there の場所（y, x）、size は here の 1 px が there の何 px か。太さは here の px にそろえて返す"""
    rows = []
    for q in lines:
        for n, s in enumerate(q["parts"]):
            p = s["_path"]
            if len(p) < WINDOW:
                continue
            a, b = ribbon(here, p), ribbon(there, p, at)
            y, x = at(p[:, 0], p[:, 1])
            h, w = there.shape
            out = (y < 2) | (x < 2) | (y > h - 3) | (x > w - 3)
            if hole is not None:
                out |= hole[np.clip(np.int64(y), 0, h - 1), np.clip(np.int64(x), 0, w - 1)]
            for i in range(0, len(p) - WINDOW + 1, STEPS):
                one = girth(a[i:i + WINDOW].mean(0))
                if one is None or out[i:i + WINDOW].any():
                    continue
                two = girth(b[i:i + WINDOW].mean(0))
                m = REACHES.size // 2
                deep = float(b[i:i + WINDOW].mean(0)[m - 8:m + 9].max() / one[1])                       # 同じ所の、相手の濃さ ÷ 自分の濃さ
                rows.append({"line": q["no"], "part": n, "i": i, "at": p[i + WINDOW // 2], "wide": one[0], "was": two[0] / size if two else None, "deep": deep})
    return rows


def usual(rows: list) -> tuple[float, np.ndarray]:
    """(全体に共通の、太さの違い〔対数〕, 窓ごとの普段のゆれ)。ゆれは、近い太さの窓どうしの散らばり。変わった所が混じっても動きにくい、真ん中の値で"""
    r = np.array([np.log(q["wide"] / q["was"]) for q in rows])
    all_, order = float(np.median(r)), np.argsort([q["was"] for q in rows])
    out, k = np.zeros(len(r)), max(40, len(r) // 5)
    for n, j in enumerate(order):
        lo = min(max(0, n - k // 2), max(0, len(r) - k))
        near = r[order[lo:lo + k]]
        out[j] = 1.4826 * np.median(np.abs(near - np.median(near)))
    return all_, np.maximum(out, .01)


def drift(rows: list) -> tuple[list[dict], dict]:
    """follow の答え（今の絵の線を、前の絵で測った物）→ 太さが変わった所と、全体の様子。強い順"""
    known = [q for q in rows if q["was"] and q["deep"] > GONE]
    if len(known) < FEW:
        return [], {"windows": len(known)}
    all_, shake = usual(known)
    got: list[dict] = []
    chain: list = []

    def close():
        if chain:
            v = [c[1] for c in chain]
            top = max(chain, key=lambda c: abs(c[2]))
            q = [c[0] for c in chain]
            got.append({"line": q[0]["line"], "at": [round(float(top[0]["at"][1]), 1), round(float(top[0]["at"][0]), 1)], "length": WINDOW + STEPS * (len(chain) - 1),
                        "before": round(float(np.median([c["was"] for c in q])) * float(np.exp(all_)), 2), "now": round(float(np.median([c["wide"] for c in q])), 2), "ratio": round(float(np.exp(np.median(v))), 3),
                        "pm": round(float(top[3]), 3), "times": round(abs(float(top[2])), 1),
                        "sure": WINDOW + STEPS * (len(chain) - 1) >= LONG and .5 < float(np.median([c["deep"] for c in q])) < 2., "_path": np.array([c["at"] for c in q])})
        chain.clear()

    last = None
    for q, s in zip(known, shake):
        v = float(np.log(q["wide"] / q["was"])) - all_
        same = last is not None and (last["line"], last["part"]) == (q["line"], q["part"]) and q["i"] - last["i"] == STEPS
        far = abs(v) > max(DRIFT * s, LITTLE)
        if chain and (not same or not far or chain[-1][1] * v < 0):
            close()
        if far:
            chain.append((q, v, v / s, s))
        last = q
    close()
    got = [g for g in got if g["length"] > WINDOW]           # 隣の窓でも同じ向きに変わっている所だけ（一つの窓だけの跳ねは、偶然が多い）
    got.sort(key=lambda g: -g["times"])
    return got, {"windows": len(known), "all": round(float(np.exp(all_)), 3), "shake": round(float(np.median(shake)), 3)}


def lost(rows: list) -> list[dict]:
    """follow の答え → 相手の絵で、同じ所の線が見えない所（隣り合う窓をまとめる）。今の線で呼べば「新しく見える」、前の線で呼べば「見えなくなった」"""
    got, chain = [], []
    for q in [*rows, None]:
        if chain and (q is None or (q["line"], q["part"]) != (chain[-1]["line"], chain[-1]["part"]) or q["i"] - chain[-1]["i"] != STEPS or q["deep"] > GONE):
            if len(chain) > 1:
                p = np.array([c["at"] for c in chain])
                got.append({"line": chain[0]["line"], "at": [round(float(v), 1) for v in p[len(p) // 2][::-1]], "length": WINDOW + STEPS * (len(chain) - 1), "width": round(float(np.median([c["wide"] for c in chain])), 2),
                            "left": round(max(float(np.median([c["deep"] for c in chain])), 0.), 2), "sure": WINDOW + STEPS * (len(chain) - 1) >= LONG, "_path": p})
            chain = []
        if q is not None and q["deep"] <= GONE:
            chain.append(q)
    return sorted(got, key=lambda g: -g["length"])
