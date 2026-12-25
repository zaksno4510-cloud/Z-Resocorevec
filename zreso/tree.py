"""階層の番号：台紙 → 物 → 所 → 中。上の階で「動いた・太った・回った」を数で言い、それを差し引いてから、その上に残った違いだけを見る。

  切り出す  縁が一周はっきりしている所を物とする。物の中にも同じ物があれば、その子（所）になる
  物のシート  物ごとに、動き・大きさ・回り・濃さの 4 つだけを合わせる。合わせた分は、必ず別の数（± つき）として言う
              形の細かい変化まで合わせると、見つけたい変化を消してしまうので、これ以上は合わせない
  所        物のシートの上に残った違いを探す。前からある所に乗っていれば、その所の変化（濃くなった・広がった・消えた・中の一部）と言う
  番地      親の真ん中からの向き（度。物が回っても変わらない）と、縁までの何割の所か

言うのは、場所・大きさ・濃さの変化まで。それが何か（傷・病気など）は、人が決める。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, optimize

from . import align as AL, base as B0, compare as C, ends as EN, light as LI, noise as NO, things as T, windows as WI
from .read import Picture
from .say import phrase, phrases
from .work import median

LEVELS = 32                  # 切り出しで試す、濃さの段の数
CLEAR = 4.                   # 縁の急さが、絵のふだんの急さの何倍なら「はっきりしている」か
ROUND = .8                   # 縁の何割がはっきりしていれば、一つの物と認めるか
DOTS = 13                    # px：点を消す、中央値の窓
GROUND = 25.                 # px：地のゆるい濃淡とみなす広さ（標準偏差）
SHEET = 150                  # px：これより小さい物は、シートにしない（向きと割合が決まらない）
WHOLE = .3                   # 絵のこの割合より広い物は、台紙の側とみなす
SHADE = 10.                  # px：物の中の、ゆるい濃淡とみなす広さ
REST = .3                    # px：物を合わせた後に残るずれの見込み
MANY = 8                     # 一つの物の上に、これより多く違いが残ったら、合っていないとみなす
SAY = 3.                     # 誤差の何倍違えば、変わったと言うか
BLURS = 4., 2., 1.
UNCLEAR = "はっきりしない（片方の画像でしか切り出せない）"
LOST = "合わせきれない（動き・太り・回転だけでは、前の形に重ならない）"
NOT_LAID = "上は見ていない（小さい・端にかかる）"
TURNS = 0., -12., 12.         # 度：回りを探し始める向き
LOOSE = 2.5                  # 位置・大きさ・回りの ± にかける余裕（物の中や地の濃淡の違いの分。答えの分かる素材で合わせた値）


def find(v: np.ndarray, use: np.ndarray) -> list[dict]:
    """縁が一周はっきりしている所を、全部（入れ子のまま）。[{m: 画素, px, sign, rim}]"""
    s = cv2.GaussianBlur(np.where(use, v, median(v[use])).astype(np.float32), (0, 0), 1.)
    gx, gy = (cv2.Sobel(s, cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))
    steep = np.hypot(gx, gy)
    lo, hi = np.percentile(s[use], (.1, 99.9))
    need = max(CLEAR * float(median(steep[use])), .004 * (hi - lo))
    steep = cv2.dilate(steep, np.ones((3, 3), np.uint8))      # 段を切る絵の縁は、元の縁から 1 px ほどずれる事がある
    got, cross = [], np.ones((3, 3), np.uint8)
    # そのままの絵だけだと、縁の近くの点から漏れて物が欠け、地の濃い所・薄い所にある物を落とす。点を消した絵と、地のゆるい濃淡を引いた絵でも切る
    byte = np.uint8(np.clip((s - lo) / (hi - lo + 1e-12) * 255, 0, 255))
    plain = cv2.medianBlur(byte, DOTS).astype(np.float32) / 255 * (hi - lo) + lo
    level = plain - cv2.GaussianBlur(plain, (0, 0), GROUND)
    cuts = [(q, sign, t, small) for q, small in ((s, 0), (plain, SHEET), (level, SHEET)) for sign in (1, -1) for t in np.linspace(*np.percentile(q[use], (.1, 99.9)), LEVELS + 2)[1:-1]]
    for q, sign, t, small in cuts:
        on = (sign * q > sign * t) & use
        back, _ = ndimage.label(~on)
        open_ = np.unique(np.concatenate([back[0], back[-1], back[:, 0], back[:, -1]]))
        on = on | ~np.isin(back, open_) & (back > 0)                              # 中の穴は、その物の中
        lab, n = ndimage.label(on)
        if not n:
            continue
        px = np.bincount(lab.ravel(), minlength=n + 1)
        rim = lab * (cv2.erode(on.astype(np.uint8), cross) == 0)
        r = rim.ravel()
        count = np.maximum(np.bincount(r, minlength=n + 1), 1)
        clear = np.bincount(r, (steep.ravel() > need), minlength=n + 1) / count
        mean = np.bincount(r, steep.ravel(), minlength=n + 1) / count
        boxes = ndimage.find_objects(lab)
        for k in range(1, n + 1):
            if px[k] >= max(T.LEAST, small) and px[k] < WHOLE * use.sum() and clear[k] > ROUND:
                got.append({"px": int(px[k]), "sign": sign, "rim": float(mean[k]), "box": boxes[k - 1], "m": lab[boxes[k - 1]] == k})
    got.sort(key=lambda g: -g["rim"])
    kept = []
    for g in got:                                             # 同じ物を違う段で切った物どうしは、縁が一番急な一つに
        if all(_alike(g, k) < (.5 if min(g["px"], k["px"]) >= SHEET or g["sign"] != k["sign"] else .15) for k in kept):      # 小さい点は、ぼけの途中で切った輪も同じ物
            kept.append(g)
    for g in kept:
        full = np.zeros(v.shape, bool)
        full[g["box"]] = g["m"]
        g["m"] = full
    return sorted(kept, key=lambda g: -g["px"])


def _alike(g, k) -> float:
    a, b = g["box"], k["box"]
    if any(p.stop <= q.start or q.stop <= p.start for p, q in zip(a, b)):
        return 0.
    cut = [slice(max(p.start, q.start), min(p.stop, q.stop)) for p, q in zip(a, b)]
    x, y = (g["m"][tuple(slice(c.start - p.start, c.stop - p.start) for c, p in zip(cut, a))], k["m"][tuple(slice(c.start - q.start, c.stop - q.start) for c, q in zip(cut, b))])
    both = int((x & y).sum())
    return both / (g["px"] + k["px"] - both)


def _nest(found: list) -> None:
    """親：自分を 8 割以上含む、いちばん小さい物"""
    for i, g in enumerate(found):
        g["parent"] = None
        for j in range(i - 1, -1, -1):
            if found[j]["px"] > 1.3 * g["px"] and (found[j]["m"] & g["m"]).sum() > .8 * g["px"]:
                g["parent"] = j
                break


def _measure(v, g, sigma, spacing) -> dict:
    ys, xs = np.nonzero(g["m"])
    box = np.s_[max(0, ys.min() - 9):ys.max() + 10, max(0, xs.min() - 9):xs.max() + 10]
    r = T.measure(v[box], np.where(g["m"][box], 1, 2), 1, sigma, spacing)
    if ys.min() == 0 or xs.min() == 0 or ys.max() == v.shape[0] - 1 or xs.max() == v.shape[1] - 1:
        r["edge"] = True
    r["at"] = [r["at"][1] + box[1].start, r["at"][0] + box[0].start]                 # [右へ, 下へ]
    return r


def _pair(old: list, now: list, to=lambda p: p) -> dict:
    """{今の番号: 前の番号}。場所・大きさ・濃淡の向きが近い物どうし"""
    if not old or not now:
        return {}
    cost = np.full((len(old), len(now)), 99.)
    for i, a in enumerate(old):
        for j, b in enumerate(now):
            if a["sign"] == b["sign"]:
                far = np.hypot(*np.subtract(to(a["r"]["at"]), b["r"]["at"])) / (.5 * min(a["r"]["diameter"], b["r"]["diameter"]) + 2)
                cost[i, j] = far + abs(np.log(a["r"]["size"] / b["r"]["size"]))
    # 組にできない相手は、どれだけ遠くても同じ重さ。遠さを足すと、一つ消えただけで、動いていない物どうしの組まで崩れる
    return {j: i for i, j in zip(*optimize.linear_sum_assignment(np.minimum(cost, 1.2))) if cost[i, j] < 1.2}


def _own(A: np.ndarray, B: np.ndarray, old: dict, now: dict, use: np.ndarray) -> dict:
    """物ひとつの、前から今への動き・大きさ・回り・濃さ（± つき）と、今の画素ごとの、前の絵での場所"""
    wide = cv2.dilate(now["m"].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
    ys, xs = np.nonzero(wide)
    pad = 12
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    box = np.s_[y0:min(A.shape[0], ys.max() + pad + 1), x0:min(A.shape[1], xs.max() + pad + 1)]
    Y, X = np.mgrid[box].astype(np.float32)
    every, inside = (wide & use)[box], cv2.GaussianBlur(now["m"][box].astype(np.float32), (0, 0), 1.)
    c = np.float64(old["r"]["at"])
    p = np.float64([*np.subtract(now["r"]["at"], c), .5 * np.log(now["r"]["size"] / old["r"]["size"]), 0., 0.])
    tight = np.diag([1e-6, 1e-6, 1 / .15 ** 2, 1 / np.radians(25) ** 2, 1e-9])         # 手がかりが無い時（丸い物の回りなど）に、とんでもない答えへ行かせない

    def place(p):
        u, w = X - c[0] - p[0], Y - c[1] - p[1]
        s, q = np.exp(-p[2]), p[3]
        return np.float32(s * (np.cos(q) * u + np.sin(q) * w)), np.float32(s * (-np.sin(q) * u + np.cos(q) * w))
    def settle(p, blur):
        a, b = (cv2.GaussianBlur(v, (0, 0), blur) for v in (A, B))
        gx, gy = (cv2.Sobel(a, cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))
        near = every & (Y % 2 == 0) & (X % 2 == 0) if blur >= 4 else every                    # 大まかな段は、一つおきの画素で足りる
        few = 4 if blur >= 4 else 1
        b = b[box][near].astype(np.float64)
        m = inside[near].astype(np.float64)
        for turn in range(12):
            u, w = place(p)
            at = (np.float32(u + c[0]), np.float32(w + c[1]))
            look = lambda v: cv2.remap(v, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[near].astype(np.float64)      # noqa: E731
            f, dx, dy = look(a), look(gx), look(gy)
            u, w = u[near].astype(np.float64), w[near].astype(np.float64)
            e = b - f - p[4] * m
            s, k, q = np.exp(-p[2]), np.cos(p[3]), np.sin(p[3])
            J = np.stack([-s * (dx * k - dy * q), -s * (dx * q + dy * k), -(dx * u + dy * w), dx * w - dy * u, m], 1)
            sd = NO.mad(e) + 1e-6 * (np.ptp(b) + 1e-12)
            wt = 1 / (1 + (e / (3 * sd)) ** 2) ** 2 / sd ** 2 / (4 * np.pi * (blur ** 2 + .27) / few)      # なました画素の雑音はつながっているので、独立な数だけ数える
            H = (J * wt[:, None]).T @ J + tight
            step = np.linalg.solve(H, J.T @ (wt * e) - tight @ (p * [0, 0, 1, 1, 0]))
            p = p + step
            if np.abs(step[:2]).max() < .003 and np.abs(step[2:4]).max() < 1e-4:
                break
        return p, H, sd, float(np.mean((e / sd) ** 2 / (1 + (e / (3 * sd)) ** 2)) * sd ** 2)
    # 回りは、始め方で答えが変わる。いくつかの向きから大まかに合わせて、一番合った物から細かく
    starts = [settle(p + [0, 0, 0, np.radians(t), 0], BLURS[0]) for t in TURNS]
    p, H, sd, _ = min(starts, key=lambda r: r[3])
    for blur in BLURS[1:]:
        p, H, sd, _ = settle(p, blur)
    err = np.sqrt(np.diag(np.linalg.inv(H)))

    def left(p):
        """p で合わせた後に残る違い。大きく外れた所は、数え過ぎない"""
        u, w = place(p)
        f = cv2.remap(A, np.float32(u + c[0]), np.float32(w + c[1]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = ((B[box] - f - np.float32(p[4]) * inside)[every] / sd).astype(np.float64)
        return float(np.mean(e ** 2 / (1 + (e / 3) ** 2)))
    if left(np.zeros(5)) <= left(p):                          # 動かさない方が合う（小さい点では、回りや大きさがはっきりせず、答えが流れる）
        p = np.zeros(5)
    u, w = place(p)
    grid = [np.zeros(A.shape, np.float32) for _ in range(2)]
    grid[0][box], grid[1][box] = u + np.float32(c[0]), w + np.float32(c[1])
    return {"p": p, "err": err, "c": c, "grid": grid, "sd": float(sd)}


def _through(own):
    """前の絵の場所 → 今の絵の場所"""
    (dx, dy, g, t, _), c = own["p"], own["c"]
    s, k, q = np.exp(g), np.cos(t), np.sin(t)
    return lambda at: [float(c[0] + dx + s * (k * (at[0] - c[0]) - q * (at[1] - c[1]))), float(c[1] + dy + s * (q * (at[0] - c[0]) + k * (at[1] - c[1])))]


def _address(at, r, turn=0.) -> dict:
    """親の真ん中からの向き（度。右が 0、下が 90。物が回った分は引く）と、縁までの何割の所か"""
    d = np.subtract(at, r["at"])
    way = np.degrees(np.arctan2(d[1], d[0])) % 360
    shares = np.float64(r["urchin"]["shares"]) * r["urchin"]["mean"]
    k = way / 360 * len(shares)
    edge = np.interp(k, np.arange(len(shares) + 1), [*shares, shares[0]])
    return {"way": round(float((way - turn) % 360), 1), "out": round(float(np.hypot(*d) / max(edge, 1e-9)), 3)}


def _spots(D: np.ndarray, m: np.ndarray, slack: np.ndarray, sigma: float, unit: list, K: float) -> list[dict]:
    """物のシートの上に残った違い。いちばん確かな所から一つずつ"""
    ys, xs = np.nonzero(m)
    box = np.s_[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 3):xs.max() + 4]
    m, D = m[box], D[box]
    down = np.sqrt(sigma ** 2 + slack[box] ** 2)
    Z, soft, out = np.where(m, D / down, 0).astype(np.float32), cv2.GaussianBlur(np.where(m, D, 0).astype(np.float32), (0, 0), .8), []
    for _ in range(12):
        F = np.stack([WI.apply(Z, k) / u for k, u in zip(WI.KERNELS[:len(unit)], unit)])
        F[:, ~m] = 0
        n, y, x = np.unravel_index(int(np.abs(F).argmax()), F.shape)
        if abs(F[n, y, x]) < K:
            break
        sign, reach = np.sign(F[n, y, x]), 2.5 * WI.ROUND[n] + 2
        yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]
        near = m & (np.hypot(yy - y, xx - x) <= reach)
        top = np.quantile(sign * soft[near], .95)
        lab, _ = ndimage.label(m & (sign * soft > .5 * top) & (np.hypot(yy - y, xx - x) <= 3 * reach))
        ids = np.unique(lab[near & (np.hypot(yy - y, xx - x) <= max(1.5, .5 * reach))])
        r = np.isin(lab, ids[ids > 0])
        if r.sum() < 4:
            r = near & (np.hypot(yy - y, xx - x) <= 1.5)
        full = np.zeros(slack.shape, bool)
        full[box] = r
        out.append({"m": full, "strength": float(abs(F[n, y, x])), "sign": sign})
        Z[cv2.dilate(r.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    return out


def tree(ref: Picture, test: Picture, rules: C.Rules | None = None, normals: list | None = None) -> dict:
    """前の絵と今の絵の、階層の番号と変化。normals：変わっていないと分かっている絵（3 枚以上）。物ごとの「いつもの範囲」を作る"""
    got = _tree(ref, test, rules)
    if normals:
        if len(normals) < 3:
            raise C.CompareError("いつもの範囲を作るには、変わっていないと分かっている画像が 3 枚以上要ります")
        _usual(got, [_tree(ref, p, rules) for p in normals])
    return got


def _usual(got, calm) -> None:
    """正常時の変動範囲：前の絵が同じなので、物の番号もそろう。範囲は、真ん中 ± (3 × ばらつき と、測る誤差の 2 倍の、大きい方)"""
    past = [{n["id"]: n["own"] for n in t["nodes"] if n["level"] == "物" and n["was"] and n["own"]} for t in calm]
    for n in got["nodes"]:
        rows = [p[n["id"]] for p in past if n["level"] == "物" and n["id"] in p]
        if n["level"] != "物" or not n["own"] or len(rows) < 3:
            continue
        n["usual"], out = {"pictures": len(rows)}, []
        for key, say in (("across", "動いた"), ("down", "動いた"), ("scale", ("太った", "痩せた")), ("turn", "回った"), ("tone", ("濃さが上がった", "濃さが下がった"))):
            pick = lambda o: o["move"][key == "down"] if key in ("across", "down") else o[key]               # noqa: E731
            v = [pick(o) for o in rows if pick(o)[0] is not None]
            mine = pick(n["own"])
            if len(v) < 3 or mine[0] is None:
                continue
            x = np.float64([q[0] for q in v])
            wide = max(3 * float(x.std(ddof=1)) * np.sqrt(1 + 1 / len(x)), 2 * float(np.hypot(mine[1], median([q[1] for q in v]))))
            lo, hi = float(x.mean() - wide), float(x.mean() + wide)
            n["usual"][key] = [round(lo, 3), round(hi, 3)]
            if not lo <= mine[0] <= hi:
                out.append(say if isinstance(say, str) else say[mine[0] < 0])
        said = n["history"][0].split("・")
        n["within"] = [q for q in said if q != "同じ" and q not in out]            # 変わったが、いつもの範囲の中。消さずに書く


def stage(ref: Picture, test: Picture, rules: C.Rules | None = None) -> dict:
    """下ごしらえ：二枚の位置と明るさをそろえ、物を切り出し、番号の順に並べ、前と今で対応させる"""
    rules = rules or C.Rules()
    (a, ma), (b, mb) = B0.prepare(ref), B0.prepare(test)
    a, b = a.mean(-1), b.mean(-1)
    laid = AL.align(a, b, ma, mb, vague=EN.vague(ref, test, rules))
    if laid.how == "確かめられない" and a.shape != b.shape:
        raise C.CompareError("大きさの違う画像で、位置が合わせられません")
    A, gone = AL.lay(a, ma, laid, mb.shape)
    use = ~(gone | mb)
    if use.sum() < 400:
        raise C.CompareError("重なる所が、ほとんどありません")
    A, B = (np.where(use, v, median(v[use])).astype(np.float32) for v in (A, b))
    light = None
    if rules.light == "fit":
        lost = EN.blown(ref, test, laid, ma, mb.shape).any(-1) & rules.clip                                           # 二枚とも振り切れた所は、明るさ合わせの手がかりにしない
        clear = use & ~lost
        A, light = LI.match(A, B, clear if clear.sum() >= 400 else use, ref.count, B0.least(ref, test, A))
        A = np.where(lost, B, A).astype(np.float32)                                          # 本当の値が分からない所を、違いと言わない
    old, now = find(A, use), find(B, use)
    noise = [T.noise_of(v, use) for v in (A, B)]
    rim = cv2.erode(np.pad(use, 1).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4)[1:-1, 1:-1] == 0       # 絵の端・重ならない所のきわ
    for v, found, s in ((A, old, noise[0]), (B, now, noise[1])):
        for g in found:
            g["r"] = _measure(v, g, s, test.spacing)
            g["r"]["edge"] |= bool((g["m"] & rim).any())
        _nest(found)
    tops = [[g for g in found if g["parent"] is None or g["px"] >= SHEET and found[g["parent"]]["parent"] is None and found[g["parent"]]["px"] > .1 * use.sum()] for found in (old, now)]
    pairs = _pair(*tops)
    return {"A": A, "B": B, "use": use, "laid": laid, "light": light, "noise": noise, "found": (old, now), "tops": tops, "pairs": pairs}


def _tree(ref: Picture, test: Picture, rules: C.Rules | None = None) -> dict:
    rules = rules or C.Rules()
    q = stage(ref, test, rules)
    A, B, use, laid, light, noise, (old, now), tops, pairs = (q[k] for k in ("A", "B", "use", "laid", "light", "noise", "found", "tops", "pairs"))
    nodes = [{"id": "台紙", "level": "台紙", "parent": None, "was": None, "now": None, "share": None, "own": laid.told, "usual": None, "sure": None, "light": light, "history": ["重ねた" if laid.how == "重ねた" else laid.how], "children": []}]
    back = {i: j for j, i in pairs.items()}
    left, sheets = [], []
    steep = np.hypot(cv2.Sobel(A, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(A, cv2.CV_32F, 0, 1, scale=1 / 8))
    for i, g in enumerate(tops[0]):
        if i not in back:
            continue
        h = tops[1][back[i]]
        if min(g["px"], h["px"]) < SHEET or g["r"]["edge"] or h["r"]["edge"]:
            continue
        own = _own(A, B, g, h, use)
        inside = cv2.GaussianBlur(h["m"].astype(np.float32), (0, 0), 1.)
        look = lambda v: cv2.remap(v, *own["grid"], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)            # noqa: E731
        laid_on = look(A) + np.float32(own["p"][4]) * inside
        m = cv2.erode(h["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        D = np.where(m, B - laid_on, 0).astype(np.float32)
        calm = np.clip(D, *(np.array([-2, 2]) * NO.mad(D[m]))).astype(np.float32)                                # 物の中の、ゆるい濃淡の残りを引く。強い違いには引かれないように切ってから
        wide = lambda v: cv2.GaussianBlur(v, (0, 0), SHADE)                                                       # noqa: E731
        D = np.where(m, D - wide(calm) / np.maximum(wide(m.astype(np.float32)), 1e-3), 0).astype(np.float32)
        if m.sum() < SHEET / 2:
            continue
        sheets.append({"old": i, "now": back[i], "own": own, "on": laid_on, "D": D, "m": m, "slack": np.float32((REST + LOOSE * float(np.hypot(*own["err"][:2]))) * look(steep))})
        left.append(D[m])
    if sheets:
        pool = np.concatenate(left)
        sigma = max(NO.mad(pool), AL.LEAST * float(np.ptp(np.percentile(B[use], (.5, 99.5))))) or B0.least(ref, test, B)                    # 雑音の無い絵でも、描き直し・縮小でこれくらいは合わない
        rough = [[WI.apply(np.where(s["m"], s["D"] / np.sqrt(sigma ** 2 + s["slack"] ** 2), 0).astype(np.float32), k)[s["m"]] for s in sheets] for k in WI.KERNELS[:4]]
        unit = [max(NO.mad(np.concatenate(r)), 1.) for r in rough]
        for n, s in enumerate(sheets):                        # 透けて重なる絵では、物が動くと下の地の濃淡が残る。むらの多い物の上では、その分きびしく
            s["unit"] = [max(u, NO.mad(r[n])) for u, r in zip(unit, rough)]
        looks = [sum(1 / (k > k.max() * .5).sum() for k in q) for q in (WI.KERNELS[:4], WI.KERNELS)]                # 丸い窓 4 つで、物の上だけを探す。見る所が少ない分、しきい値は低くてよい
        K = WI.threshold(rules.false_per_picture, sum(int(s["m"].sum()) for s in sheets) * looks[0] / looks[1], 1)
    by = {(s["old"], s["now"]): s for s in sheets}
    no, joined, first = 0, [], {}
    for i, g in enumerate(tops[0]):
        no += 1
        j = back.get(i)
        n = _node(str(no), "物", "台紙", g["r"], tops[1][j]["r"] if j is not None else None)
        nodes.append(n)
        first[i] = n["id"]
        s = by.get((i, j))
        if j is None:
            n["history"], n["mapped"] = [_still(g, A, B, "消えた")], g["r"]["at"]
            into = next((k for k in pairs if (tops[1][k]["m"] & g["m"]).sum() > .6 * g["px"] and tops[1][k]["sign"] == g["sign"]), None)
            if n["history"] != ["消えた"]:
                pass
            elif into is not None:                            # 前の物の上に、ほかの物の今の姿が広く重なる
                joined.append((n, pairs[into]))
            elif g["r"]["edge"]:                              # 端の切れ端は、撮った範囲の違いで出入りする
                n["history"] = [NOT_LAID]
        elif s is None:
            n["history"] = [NOT_LAID]
        else:
            found = _spots(s["D"], s["m"], s["slack"], sigma, s["unit"], K)
            if len(found) >= MANY or sum(int(q["m"].sum()) for q in found) > .3 * s["m"].sum():          # 残りだらけ：シートが物に合っていない。その上の細かい事は言わない
                n["history"], s["lost"] = [LOST], True
                continue
            _say_own(n, s, sigma)
            _parts(found, nodes, n, s, g, tops[1][j], old, now, B, sigma, K)
    for j, h in enumerate(tops[1]):
        if j not in pairs:
            no += 1
            n = _node(str(no), "物", "台紙", None, h["r"])
            n["history"] = [_still(h, B, A, "新しい")]
            source = next((k for k, g in enumerate(tops[0]) if (g["m"] & h["m"]).sum() > .6 * h["px"] and g["sign"] == h["sign"]), None)
            if n["history"] != ["新しい"]:
                pass
            elif source is not None:
                n["history"], n["from"] = ["分かれた"], first[source]
            elif h["r"]["edge"]:
                n["history"] = [NOT_LAID]
            nodes.append(n)
    for n, i in joined:
        n["history"], n["into"] = ["くっついた"], first[i]
    for n in nodes[1:]:
        next(q for q in nodes if q["id"] == n["parent"])["children"].append(n["id"])
    return {"nodes": nodes, "place": laid.told, "light": light, "threshold": round(K, 2) if sheets else None, "noise": B0.digits(sigma, 5) if sheets else None, "_": {"ref": A, "sheets": [s for s in sheets if "lost" not in s]}}


def _still(g, own, other, word) -> str:
    """片方の絵でしか切り出せなかった物。もう片方の同じ所にも、まわりとの差が残っているなら、無くなった・現れたとは言わない"""
    everywhere = np.ones(own.shape, bool)
    a, b = _contrast(own, g["m"], everywhere), _contrast(other, g["m"], everywhere)
    left = b / a if a else 1.
    return word if left < .3 else "同じ" if .8 < left < 1.25 else UNCLEAR


def _node(no, level, parent, was, now) -> dict:
    """どの階も同じ形：元と今の位置・大きさ・濃さ、親に対する番地、正常の範囲、履歴、確からしさ、子"""
    brief = lambda r: None if r is None else {"at": [round(float(v), 2) for v in r["at"]], "size": [r["size"], r["size_error"]], "value": [r["value"], r["value_error"]], "edge": r["edge"]}      # noqa: E731
    return {"id": no, "level": level, "parent": parent, "was": brief(was), "now": brief(now), "share": None, "own": None, "usual": None, "history": [], "sure": None, "children": []}


def _say_own(n, s, sigma) -> None:
    p, e = s["own"]["p"], np.hypot(LOOSE * s["own"]["err"], [.03, .03, .002, np.radians(.15), 0])
    turn = [round(float(np.degrees(p[3])), 2), round(float(np.degrees(e[3])), 2)]
    n["own"] = {"move": [[round(float(p[k]), 3), round(float(e[k]), 3)] for k in (0, 1)], "scale": [round(100 * float(np.expm1(p[2])), 2), round(100 * float(e[2]), 2)],
                "turn": turn if turn[1] < 3 else [None, turn[1]], "tone": [B0.digits(p[4]), B0.digits(e[4])]}
    say = []
    if np.hypot(p[0], p[1]) > SAY * np.hypot(e[0], e[1]) / np.sqrt(2):
        say.append("動いた")
    if abs(p[2]) > SAY * e[2]:
        say.append("太った" if p[2] > 0 else "痩せた")
    if turn[1] < 3 and abs(turn[0]) > SAY * turn[1]:
        say.append("回った")
    if abs(p[4]) > max(SAY * e[4], .3 * sigma):
        say.append("濃さが上がった" if p[4] > 0 else "濃さが下がった")
    n["history"] = [phrases("・", say) or "同じ"]


def _parts(found, nodes, n, s, g, h, old, now, B, sigma, K) -> None:
    """物の上の所：前からある所・新しい所と、その変化"""
    own = s["own"]
    kids = [[q for q in every if q is not top and q["px"] < .5 * top["px"] and (q["m"] & top["m"]).sum() > .8 * q["px"]] for every, top in ((old, g), (now, h))]
    to = _through(own)
    pairs = _pair(*kids, to)
    back = {i: j for j, i in pairs.items()}
    moved = lambda q: cv2.remap(q["m"].astype(np.float32), *own["grid"], cv2.INTER_LINEAR) > .5                   # noqa: E731
    parts = [{"old": q, "now": kids[1][back[i]] if i in back else None, "on": moved(q)} for i, q in enumerate(kids[0])]
    parts += [{"old": None, "now": q, "on": q["m"]} for j, q in enumerate(kids[1]) if j not in pairs]
    fresh = []
    for spot in found:
        def share(p):                                         # 違いが、その所（前か今）にどれだけ乗っているか
            body = p["on"] | (p["now"]["m"] if p["now"] else False)
            return (spot["m"] & body).sum() / spot["m"].sum()
        best = max(parts, key=share, default=None)
        if best is not None and share(best) > .5:
            best.setdefault("spots", []).append(spot)
        else:
            fresh.append(spot)
    turn = float(np.degrees(own["p"][3]))
    k = 0
    for p in parts:
        k += 1
        q = _node(phrase("{0}-{1}", n['id'], k), "所", n["id"], p["old"] and p["old"]["r"], p["now"] and p["now"]["r"])
        q["mapped"] = to(p["old"]["r"]["at"]) if p["old"] else p["now"]["r"]["at"]
        q["share"] = _address(q["now"]["at"] if q["now"] else q["mapped"], h["r"], turn)
        nodes.append(q)
        _say_part(nodes, q, p, s, B, sigma, n, h, turn, K)
    for spot in fresh:
        k += 1
        ys, xs = np.nonzero(spot["m"])
        q = _node(phrase("{0}-{1}", n['id'], k), "所", n["id"], None, None)
        q["now"] = {"at": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)], "size": [len(ys), round(float(np.sqrt(len(ys))), 1)], "value": None, "edge": False}
        q["share"], q["history"] = _address(q["now"]["at"], h["r"], turn), [_say_spot(spot, s, B, sigma)]
        q["change"], q["sure"] = _change(spot["m"], s, sigma), round(spot["strength"] / K, 2)
        if q["history"] != ["新しい所"]:                      # 前にもあった所：前の絵での場所も
            x, y = (int(round(v)) for v in q["now"]["at"])
            q["was"] = {**q["now"], "at": [round(float(own["grid"][0][y, x]), 2), round(float(own["grid"][1][y, x]), 2)]}
            if q["history"] == ["消えた"]:
                q["mapped"], q["now"] = q["now"]["at"], None
        nodes.append(q)


def _change(m, s, sigma) -> list:
    core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    core = core if core.sum() >= 4 else m
    return [round(float(s["D"][core].mean()), 3), round(float(sigma * np.sqrt(3 / core.sum())), 3)]          # 3：となりの画素の雑音がつながっている分


def _contrast(v, m, body) -> float:
    k = np.ones((3, 3), np.uint8)
    one = m.astype(np.uint8)
    ring = (cv2.dilate(one, k, iterations=5) > 0) & (cv2.dilate(one, k, iterations=2) == 0) & body
    core = cv2.erode(one, k) > 0
    core = core if core.sum() >= 4 else m
    return float(median(v[core]) - median(v[ring])) if ring.sum() >= 8 else 0.


def _say_spot(spot, s, B, sigma) -> str:
    """切り出しでは拾えない、薄い所：前にもあったか"""
    ys, xs = np.nonzero(spot["m"])
    hull = np.zeros(spot["m"].shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(np.stack([xs, ys], 1))), 1)
    core = (hull > 0) & ~(cv2.dilate(spot["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & s["m"]
    if core.sum() >= 6:                                       # 輪・三日月の形の違い：囲まれた所に前から物があれば、その縁が動いた
        ring = (cv2.dilate(hull, np.ones((3, 3), np.uint8), iterations=5) > 0) & (cv2.dilate(hull, np.ones((3, 3), np.uint8), iterations=2) == 0) & s["m"]
        was = float(median(s["on"][core]) - median(s["on"][ring])) if ring.sum() >= 8 else 0.
        if abs(was) > 1.5 * sigma:
            return "広がった" if was * spot["sign"] > 0 else "縮んだ"
    a, b = _contrast(s["on"], spot["m"], s["m"]), _contrast(B, spot["m"], s["m"])
    d = abs(b - a)
    if abs(a) < max(.4 * d, 1.5 * sigma):
        return "新しい所"
    if abs(b) < max(.4 * d, 1.5 * sigma):
        return "消えた"
    return "濃くなった" if abs(b) > abs(a) else "薄くなった"


def _say_part(nodes, q, p, s, B, sigma, n, h, turn, K) -> None:
    spots = p.get("spots", [])
    if not spots:
        q["history"] = ["同じ"]
        return
    q["sure"] = round(max(t["strength"] for t in spots) / K, 2)
    if p["old"] is None:
        q["history"], q["change"] = ["新しい所"], _change(p["now"]["m"], s, sigma)
        return
    if p["now"] is None and abs(_contrast(B, p["on"], s["m"])) < .4 * abs(_contrast(s["on"], p["on"], s["m"])):
        q["history"], q["change"] = ["消えた"], _change(p["on"], s, sigma)
        return
    inner = [t for t in spots if (t["m"] & p["on"]).sum() > .8 * t["m"].sum()]
    core = cv2.erode(p["on"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    q["change"] = _change(p["on"], s, sigma)
    if inner and core.sum() > 60 and max(t["m"].sum() for t in inner) < .5 * p["on"].sum():
        q["history"] = ["中が変わった"]
        r = p["now"]["r"] if p["now"] else None
        for k, t in enumerate(inner, 1):
            ys, xs = np.nonzero(t["m"])
            c = _node(phrase("{0}-{1}", q['id'], k), "中", q["id"], None, None)
            c["now"] = {"at": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)], "size": [len(ys), round(float(np.sqrt(len(ys))), 1)], "value": None, "edge": False}
            c["share"], c["in_part"] = _address(c["now"]["at"], h["r"], turn), _address(c["now"]["at"], r, turn) if r else None
            c["change"], c["sure"] = _change(t["m"], s, sigma), round(t["strength"] / K, 2)
            c["history"] = ["濃くなった" if np.sign(c["change"][0]) == p["old"]["sign"] else "薄くなった"]
            nodes.append(c)
        return
    base = _contrast(s["on"], p["on"], s["m"])
    say = []
    if abs(q["change"][0]) > max(SAY * q["change"][1], .15 * abs(base)):
        say.append("濃くなった" if q["change"][0] * base > 0 else "薄くなった")
    if p["now"]:
        grow = p["now"]["r"]["size"] / (p["old"]["r"]["size"] * np.exp(2 * s["own"]["p"][2])) - 1
        e = float(np.hypot(p["now"]["r"]["size_error"] / p["now"]["r"]["size"], p["old"]["r"]["size_error"] / p["old"]["r"]["size"]))
        q["grown"] = [round(100 * grow, 1), round(100 * e, 1)]
        if abs(grow) > max(SAY * e, .1):
            say.append("広がった" if grow > 0 else "縮んだ")
    q["history"] = [phrases("・", say) or "形が変わった"]
