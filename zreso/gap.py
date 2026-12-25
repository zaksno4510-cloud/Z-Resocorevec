"""間隔：物の縁から、となりの物の縁まで。画素より細かく、± と、物の大きさに対する割合つきで測り、前と今を比べる。

  縁どうしが向き合う所を切り出し、「左の物・すき間・右の物」の三つの濃さと、曲がった二本の縁と、ぼけの強さを、一度に当てはめる。
  画素を補って読み直さない（読み直すと縁が鈍る）。画素ごとの場所を、向き合う向きの座標に直して、そのまま当てはめる。
  いちばん狭い所の間隔は、当てはめた二本の縁の間の、一番短い距離。
  ぼけより狭いすき間では、幅とすき間の濃さを分けられない。その時は、まわりの地の濃さを手がかりにして、± を広く言う。

物は、縁が一周はっきりした物（tree.py と同じ切り出し・同じ番号）。端まで続く縁（関節のすき間、ひび、部品の合わせ目）は、人が線を引いて場所を言う。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree
from scipy.special import ndtr

from . import compare as C, size as Z, things as T, tree as E
from .read import Picture
from .say import phrase
from .work import median

FAR = 1.                     # 小さい方の物の直径の何倍までを、となりとみなすか
HALF = 4., 14.               # px：向き合う縁に沿って、片側に見る長さの下限と上限
SIDE = 7.                    # px：縁の外側（物の中）へ見る深さ
SAY = 3.                     # 誤差の何倍違えば、変わったと言うか
FORM = .02                   # 当てはめる形のあいまいさ（濃さの段差に対する割合）
LOST = 4.                    # px：切り出した縁のおおよその間隔と、これより違う答えは信じない
BLUR = .2, 4.                # px：ぼけの強さとして、ありうる範囲
SHARE = .4                   # 誤差が間隔のこの割合を超えたら、「これ以下」とだけ言う


def _facing(a: np.ndarray, b: np.ndarray):
    """二つの物の、画素の上でいちばん近い縁どうし（右へ, 下へ）"""
    rim = [np.argwhere(m & ~ndimage.binary_erosion(m)).astype(np.float64)[:, ::-1] for m in (a, b)]
    d, i = cKDTree(rim[1]).query(rim[0])
    near = d < d.min() + .8                                   # 平らに向き合う所は、真ん中を取る
    p = rim[0][near].mean(0)
    k = np.flatnonzero(near)[np.argmin(np.hypot(*(rim[0][near] - p).T))]
    return rim[0][k], rim[1][i[k]], float(d.min())


def _curves(q, t):
    """当てはめた二本の縁（t：縁に沿った場所）。曲がりは 10 px を 1 とする単位で持つ（小さ過ぎる数は、当てはめの刻みに負ける）"""
    u = t / 10
    return tuple(q[k] + q[k + 1] * t + u * u * (q[k + 2] + u * (q[j] + u * q[j + 1])) for k, j in ((0, 14), (3, 16)))


def _bends(q, t):
    """二本の縁の曲がり（2 階微分）"""
    u = t / 10
    return tuple((2 * q[k] + 6 * q[j] * u + 12 * q[j + 1] * u * u) / 100 for k, j in ((2, 14), (5, 16)))


def _closest(q, half):
    """(いちばん短い距離, 左の縁の t, 右の縁の t)"""
    t = np.linspace(-half, half, 57)
    a, b = _curves(q, t)
    d = np.hypot(t[:, None] - t[None], a[:, None] - b[None])
    i, j = np.unravel_index(int(d.argmin()), d.shape)
    at = np.float64([t[i], t[j]])

    def rest(s):
        return [s[1] - s[0], _curves(q, s[1])[1] - _curves(q, s[0])[0]]
    step = t[1] - t[0]
    low, high = np.maximum(at - step, -half) - 1e-9, np.minimum(at + step, half) + 1e-9
    at = optimize.least_squares(rest, at, bounds=(low, high), xtol=1e-10).x
    n = rest(at)
    return float(np.hypot(*n) * np.sign(n[1])), float(at[0]), float(at[1])


def _fit(v, use, p, q, half, sigma, blur, ground, link, still=False):
    """p（左の縁）から q（右の縁）への向きで、二本の縁を当てはめる。still：見る場所を動かさない（人が決めた帯）"""
    rough, far = float(np.hypot(*(q - p))), (p + q) / 2
    for turn in range(3):
        mid, d = (p + q) / 2, q - p
        wide = max(float(np.hypot(*d)), 1e-6)
        n = d / wide
        s = np.float64([n[1], -n[0]])
        reach = half + wide / 2 + SIDE + 2
        x0, y0 = np.maximum(np.floor(mid - reach), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(mid + reach) + 1, v.shape[::-1]).astype(int)
        box = np.s_[y0:y1, x0:x1]
        y, x = np.mgrid[box].astype(np.float64)
        x, y = x - mid[0], y - mid[1]
        t, w = x * s[0] + y * s[1], x * n[0] + y * n[1]
        see = use[box] & (np.abs(t) <= half) & (np.abs(np.abs(w) - wide / 2) <= SIDE)                         # 広いすき間の真ん中は見ない（地の濃淡に引っぱられる）
        left, right = see & (w < -wide / 2 - 2), see & (w > wide / 2 + 2)
        if min(left.sum(), right.sum()) < 12:
            return None
        data, t, w = v[box][see].astype(np.float64), t[see], w[see]
        L, R = float(median(v[box][left])), float(median(v[box][right]))
        middle = data[(np.abs(w) < max(wide / 2 - 1.5 * blur[0], .6)) & (np.abs(w) > wide / 2 - SIDE)]
        G = float(median(middle)) if len(middle) > 5 and wide > 3 * blur[0] else ground[0]
        tall = max(min(abs(L - G), abs(R - G)), 1e-9)
        noise = float(np.hypot(sigma, FORM * tall))
        # 0-2 左の縁・3-5 右の縁・6-8 濃さ（左・すき間・右）・9 ぼけ・10-13 物の中のゆるい坂・14-17 縁の、円より細かい曲がり・18-19 すき間の中のゆるい坂（広い時だけ）
        start = np.float64([-wide / 2, 0, 0, wide / 2, 0, 0, L, G, R, blur[0], *[0] * 10])
        slope = tall / 25
        prior = {2: (0., 8.), 5: (0., 8.), **{k: (0., 1.) for k in range(14, 18)}, 18: (0., slope / 2 if wide > 6 else 1e-3 * slope), 19: (0., slope / 2 if wide > 6 else 1e-3 * slope), 7: ground, 9: blur, **{k: (0., slope) for k in range(10, 14)}}

        def model(k):
            a, b = _curves(k, t)
            z = max(abs(k[9]), .2)
            # 丸い縁は、ぼけると丸みの内側へ寄って見える（ぼけ² × 曲がり ÷ 2）。その分を入れて当てはめるので、a・b は本当の縁
            ca, cb = _bends(k, t)
            a, b = a + z * z / 2 * ca, b + z * z / 2 * cb
            in_a, in_b = ndtr((a - w) / z / np.sqrt(1 + (k[1] + k[2] * t / 50) ** 2)), ndtr((w - b) / z / np.sqrt(1 + (k[4] + k[5] * t / 50) ** 2))
            return k[7] + (k[18] * w + k[19] * t) * (1 - in_a - in_b) + (k[6] - k[7] + k[10] * (w - a) + k[11] * t) * in_a + (k[8] - k[7] + k[12] * (w - b) + k[13] * t) * in_b
        k, J, e = Z._solve(model, start, data, prior, noise)
        gap, ta, tb = _closest(k, half)
        a, b = _curves(k, ta)[0], _curves(k, tb)[1]
        if not np.isfinite(k).all() or gap < .05 or abs(gap - rough) > LOST or not BLUR[0] < abs(k[9]) < BLUR[1]:
            return None                                       # 二本の縁が交わった（触れている）・当てはめが、見ている縁から離れた
        to = lambda t_, w_: mid + t_ * s + w_ * n                                                    # noqa: E731
        p2, q2 = to(ta, a), to(tb, b)
        edge = max(abs(ta), abs(tb)) > .7 * half
        level = float(np.subtract(*_curves(k, 0.)[::-1])) - gap < LEVEL                                   # 縁が平行：横へ動いても、もっと狭い所は無い
        if still or level or turn == 2 or not (edge or np.hypot(*(p2 - p)) + np.hypot(*(q2 - q)) > 2.5) or np.hypot(*(q2 - p2)) < .3:
            break
        p, q = p2, q2
        if np.hypot(*((p + q) / 2 - far)) > 2 * half:
            return None
    size = len(data)
    chi = float(np.sqrt(np.mean(e[:size] ** 2)))
    # 雑音は隣どうしでつながっている。画素の表に戻して、つながりごと誤差にする
    full = np.zeros((*see.shape, len(k)))
    full[see] = J[:size]
    H = np.linalg.pinv(J.T @ J)
    extra = J[size:].T @ J[size:]
    cov = H @ (Z.noise_through(full, link) + extra) @ H * max(1., chi) ** 2
    g = np.float64([(_closest(k + h, half)[0] - _closest(k - h, half)[0]) / 2e-3 for h in 1e-3 * np.eye(len(k))])
    err = float(np.sqrt(max(g @ cov @ g, 0)))
    rest = np.zeros(see.shape)
    rest[see] = e[:size]
    lim = np.linspace(-half, half, 41)
    mean = lambda k: float(np.mean(np.diff(_curves(k, lim), axis=0) / np.sqrt(1 + (.5 * (k[1] + k[4])) ** 2)))      # noqa: E731
    gm = np.float64([(mean(k + h) - mean(k - h)) / 2e-3 for h in 1e-3 * np.eye(len(k))])
    return {"gap": gap, "err": err, "from": p2, "to": q2, "chi": chi, "levels": [float(q) for q in k[6:9]], "tall": tall, "blur": float(abs(k[9])), "rest": rest, "see": see,
            "mean": [mean(k), float(np.sqrt(max(gm @ cov @ gm, 0)))], "half": half}


def _told(got, sheet, spacing) -> dict | None:
    """答えの形に"""
    if got is None or got["tall"] < 4 * sheet["sigma"] / np.sqrt(got["half"]) or got["chi"] > 6:        # 段差が雑音に埋もれる・形が合わない
        return None
    r = {"gap": [round(max(got["gap"], 0.), 3), round(got["err"], 3)], "from": [round(float(v), 2) for v in got["from"]], "to": [round(float(v), 2) for v in got["to"]], "mean": [round(v, 3) for v in got["mean"]]}
    if got["err"] > SHARE * max(got["gap"], 1e-9):
        r["under"] = round(max(got["gap"], 0.) + 2 * got["err"], 2)
    if spacing is not None:
        r["mm"] = [round(v * spacing, 4) for v in r["gap"]]
    return r


def _sheet(v, use):
    """一枚の絵の、雑音・ぼけ・雑音のつながり"""
    sigma = max(T.noise_of(v, use), 1e-6 * float(np.ptp(v[use])))
    smooth = cv2.GaussianBlur(v, (0, 0), 1.5)
    steep = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=1 / 8))
    calm = use & (cv2.dilate((steep > 1.2 * sigma).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0)
    link = np.zeros((2 * Z.LAG + 1,) * 2)
    link[Z.LAG, Z.LAG] = 1
    if calm.sum() > 4000:                                     # ゆるい濃淡を引いてから。引いた分の負のつながりは、0 とみなす
        flat = v - cv2.GaussianBlur(v, (0, 0), 6)
        link = np.maximum(Z.link_of(flat / sigma, calm), 0)
    return {"v": v, "use": use, "sigma": sigma, "blur": Z.blur_of(v, use & ~_opposed(v, sigma), sigma), "link": link}


def _opposed(v, sigma):
    """向かいに、逆向きの縁が近くにある縁。なますと打ち消し合って急に見えるので、ぼけの強さを読むのには使わない"""
    s = cv2.GaussianBlur(v, (0, 0), 1.)
    gx, gy = (cv2.Sobel(s, cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))
    G = np.hypot(gx, gy) + 1e-12
    y, x = np.mgrid[:v.shape[0], :v.shape[1]].astype(np.float32)
    bad = np.zeros(v.shape, bool)
    for d in (*range(-9, -1), *range(2, 10)):
        at = x + d * gx / G, y + d * gy / G
        far = [cv2.remap(q, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in (gx, gy)]
        bad |= (far[0] * gx + far[1] * gy) / G < -np.maximum(.25 * G, .6 * sigma)
    return bad & (G > .6 * sigma)


def _ground(sheet, away, at, reach):
    """すき間のまわりの、物の無い所の濃さと、そのばらつき"""
    v = sheet["v"]
    x0, y0 = np.maximum(np.floor(at - reach), 0).astype(int)
    x1, y1 = np.ceil(at + reach).astype(int) + 1
    box = np.s_[y0:y1, x0:x1]
    ok = (sheet["use"] & away)[box]
    if ok.sum() < 30:
        return float(median(v[sheet["use"]])), 1e3 * float(np.ptp(v[sheet["use"]]))
    q = v[box][ok]
    return float(median(q)), max(float(np.std(q)), sheet["sigma"] / 3)


def _between(sheet, a, b, away, spacing):
    p, q, d = _facing(a["m"], b["m"])
    half = float(np.clip(.2 * min(a["r"]["diameter"], b["r"]["diameter"]), *HALF))
    ground = _ground(sheet, away, (p + q) / 2, 25 + d)
    return _told(_fit(sheet["v"], sheet["use"], p, q, half, sheet["sigma"], sheet["blur"], ground, sheet["link"]), sheet, spacing)


def _along(sheet, line, band, spacing):
    """人が引いた線にそって、向き合う二つの縁を探し、当てはめる"""
    v, use = sheet["v"], sheet["use"]
    a, b = np.float64(line[:2]), np.float64(line[2:])
    long = float(np.hypot(*(b - a)))
    if long < 4:
        raise C.CompareError("線が短過ぎます。片方の物の中から、もう片方の物の中まで引いてください")
    n = (b - a) / long
    s, half = np.float64([n[1], -n[0]]), band / 2
    w, t = np.meshgrid(np.arange(0, long + 1e-6, .5), np.arange(-half, half + .1, 1.))
    x, y = a[0] + w * n[0] + t * s[0], a[1] + w * n[1] + t * s[1]
    if x.min() < 0 or y.min() < 0 or x.max() > v.shape[1] - 1 or y.max() > v.shape[0] - 1:
        raise C.CompareError("線（と、その幅）が、画像の外に出ています")
    f = np.median(cv2.remap(v, np.float32(x), np.float32(y), cv2.INTER_LINEAR), 0)
    g = np.gradient(ndimage.gaussian_filter1d(f, 2.), .5)
    # 二本の縁の組：下りて上がる（すき間が暗い）か、上がって下りる。弱い方の縁が一番強い組
    best = (0., 0, 0)
    for sign in (1, -1):
        tops = [i for i in range(1, len(g) - 1) if sign * g[i] < 0 and sign * g[i] <= min(sign * g[i - 1], sign * g[i + 1])]
        ends = [j for j in range(1, len(g) - 1) if sign * g[j] > 0 and sign * g[j] >= max(sign * g[j - 1], sign * g[j + 1])]
        for i in tops:
            for j in ends:
                if j > i and min(abs(g[i]), abs(g[j])) > best[0]:
                    best = (min(abs(g[i]), abs(g[j])), i, j)
    if best[0] <= 0:
        return None
    p, q = a + n * w[0][best[1]], a + n * w[0][best[2]]
    return _told(_fit(v, use, p, q, half, sheet["sigma"], sheet["blur"], (float(f[best[1]:best[2] + 1].min() if g[best[1]] < 0 else f[best[1]:best[2] + 1].max()), 1e3 * sheet["sigma"]), sheet["link"], still=True), sheet, spacing)


def _compare(was, now, two: bool) -> dict:
    """前と今の間隔 → 変化。two：二枚を比べている時（一枚だけなら、変化は言わない）"""
    row = {"was": was, "now": now, "change": None, "percent": None, "history": "分からない" if two else None}
    if was and now:
        d, e = now["gap"][0] - was["gap"][0], float(np.hypot(was["gap"][1], now["gap"][1]))
        row["change"] = [round(d, 3), round(e, 3)]
        if was["gap"][0] > 5 * was["gap"][1]:
            k = now["gap"][0] / was["gap"][0]
            row["percent"] = [round(100 * (k - 1), 2), round(100 * k * float(np.hypot(now["gap"][1] / max(now["gap"][0], 1e-9), was["gap"][1] / was["gap"][0])), 2)]
        row["history"] = "同じ" if abs(d) < SAY * e else "広がった" if d > 0 else "狭くなった"
    return row


def measure(ref: Picture, test: Picture | None = None, rules: C.Rules | None = None, lines: list | None = None, band: float = 16.) -> dict:
    """となり合う物の間隔を全部。test があれば、位置・倍率・明るさをそろえてから、前と今を比べる。
    lines：[(x1, y1, x2, y2), …]（ref の絵の上の線。片方の物の中から、もう片方の中まで）。渡すと、その場所だけを測る。band：線の幅 px"""
    base = E.stage(ref, test if test is not None else ref, rules)
    use, spacing = base["use"], (test if test is not None else ref).spacing
    if spacing is not None:
        if abs(spacing[0] / spacing[1] - 1) > .01:
            raise C.CompareError("縦と横で、1 画素の大きさが違う画像の間隔は、まだ測れません")
        spacing = float(np.mean(spacing))
    sheets = [_sheet(v, use) for v in ((base["A"], base["B"]) if test is not None else (base["A"],))]
    out, rows = {"place": base["laid"].told, "light": base["light"], "gaps": []}, []
    if lines:
        M = np.linalg.inv(np.vstack([base["laid"].M, [0, 0, 1]]))
        for k, line in enumerate(lines):
            line = [float(c) for at in (line[:2], line[2:]) for c in (M @ [*at, 1])[:2]]
            got = [_along(s, line, band, spacing) for s in sheets]
            rows.append({"id": phrase("線{0}", k + 1), "things": None, "line": [round(v, 2) for v in line], "band": band, **_compare(got[0], got[1] if test is not None else None, test is not None), "share": None})
    else:
        old, names = _split(base["tops"][0], base["found"][0])
        now, _ = _split(base["tops"][1], base["found"][1])
        far = [cv2.dilate(np.any([g["m"] for g in base["found"][k]] or [np.zeros(use.shape, bool)], 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) == 0 for k in range(2)]
        back = {i: j for j, i in E._pair(old, now).items()}
        for i, a in enumerate(old):
            for j in range(i + 1, len(old)):
                b = old[j]
                if min(a["px"], b["px"]) < E.SHEET or not _neighbours(a, b, old):
                    continue
                was = _between(sheets[0], a, b, far[0], spacing)
                after = None
                if test is not None and i in back and j in back:
                    after = _between(sheets[1], now[back[i]], now[back[j]], far[1], spacing)
                mean = [np.mean([p[c]["r"]["diameter"] for p, c in zip(t, q)]) for t, q in (((old, old), (i, j)), *([((now, now), (back[i], back[j]))] if after else []))]
                if was is None and after is None:
                    continue
                row = {"id": phrase("{0}–{1}", names[i], names[j]), "things": [names[i], names[j]], **_compare(was, after, test is not None)}
                row["share"] = [None if g is None else [round(v / m, 4) for v in g["gap"]] for g, m in zip((was, after), (*mean, mean[-1]))]      # 二つの物の直径の平均に対する割合
                rows.append(row)
    out["gaps"] = rows
    out["_"] = {"named": [] if lines else [(names[i], g["r"]["at"]) for i, g in enumerate(old)]}
    return out


def _split(tops, found):
    """すき間が狭くて一つに見えている物を、中の物に分ける。番号は 3a・3b のように、元の物の番号に字を足す"""
    out, names = [], {}
    for k, g in enumerate(tops):
        me = next(i for i, f in enumerate(found) if f is g)
        kids = [f for f in found if f["parent"] == me and f["sign"] == g["sign"] and f["px"] >= E.SHEET]
        apart = len(kids) > 1 and sum(f["px"] for f in kids) > .6 * g["px"]
        for n, f in enumerate(kids if apart else [g]):
            names[len(out)] = f"{k + 1}{chr(97 + n)}" if apart else str(k + 1)
            out.append(f)
    return out, names


RIM = 4                      # 物の縁から何画素までにおさまる物を、その物の縁取りとみなすか
LEVEL = .1                   # 真ん中と、いちばん狭い所の差が、この画素より小さければ、平行な縁とみなす
CRUMB = .1                   # 二つの物の、小さい方のこの割合より小さい物は、間に入っていても、間隔を測るじゃまにしない（面の模様のかけらなど）


def _neighbours(a, b, every) -> bool:
    """間に、ほかの物が入らない、近い二つか"""
    reach = FAR * min(a["r"]["diameter"], b["r"]["diameter"])
    if np.hypot(*np.subtract(a["r"]["at"], b["r"]["at"])) > .75 * (a["r"]["diameter"] + b["r"]["diameter"]) + reach + 10:
        return False
    if (a["m"] & b["m"]).any():
        return False
    p, q, d = _facing(a["m"], b["m"])
    if d > reach:
        return False
    x, y = (np.rint(np.linspace(p[k], q[k], max(3, int(2 * d)))).astype(int) for k in (0, 1))
    between = [g for g in every if g is not a and g is not b and g["px"] > CRUMB * min(a["px"], b["px"]) and g["m"][y, x].any()]
    if not between:
        return True
    near = cv2.dilate((a["m"] | b["m"]).astype(np.uint8), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0                    # 物に張り付いた縁取りは、その物の一部
    return all(g["m"][near].sum() > .9 * g["px"] for g in between)
