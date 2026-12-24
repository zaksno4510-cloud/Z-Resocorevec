"""近くで見る：縮めた絵で怪しい所に当たりを付け、そこだけ元の大きさの写真で、良品を一枚ずつその場で合わせ直して見る。

人が見分ける時と同じ事を、一か所ずつ聞く：周りとつながっているか・どれだけ伸びているか・大きいか・良品のどれにも無い色か・影はあるか・
元の群から外へ広がったのか・表面の並びが乱れていないか。答えは見る順番と呼び名に使い、傷かどうかは決めない。
線は、良品を一枚ずつ抜いて同じ事をした時の値から引く（傷の答えは使わない）"""
import cv2
import numpy as np
from scipy import ndimage

from . import align as AL
from . import tilt as TL
from .work import each

FEW = 5                                  # 良品がこれより少ないと、幅が分からない
MOST = 22                                # 当たりは、地図ごとにこの数まで
NEAR = 5                                 # px（縮めた絵）：当たりどうしの間
SPOT = 14                                # px（元の大きさ）：当たりの所と見る広さ
ROOM = 56                                # px（元の大きさ）：いっしょに切り出す、まわりの広さ
OVER = 12.                               # 良品のどの一枚の色からも、これだけ（0〜255）離れたら「変わった画素」
JOINED = .1                              # 縁のこの割合が、同じ色の元からある群に触れていれば「つながっている」
ASKED = ("size", "length", "off", "buzz")          # 良品の値を覚えておく質問
LINED = [0, 3]                           # そのうち、線に使う物。長さ・色の外れも足すと、良品での余計が 2 倍になった


def _blur(v, s=1.):
    return cv2.GaussianBlur(np.float32(v), (0, 0), s)


def _wide(v, r):
    return cv2.dilate(np.float32(v), np.ones((2 * r + 1,) * 2, np.uint8))


def _thin(v, r):
    return cv2.erode(np.float32(v), np.ones((2 * r + 1,) * 2, np.uint8))


def _grey(v):
    return cv2.cvtColor(np.uint8(np.clip(v, 0, 255)), cv2.COLOR_RGB2GRAY)


def _down(v, size):
    return cv2.resize(np.float32(v), size[::-1], interpolation=cv2.INTER_AREA)


def rough(v) -> np.ndarray:
    """画素の段差のざらつき"""
    return np.sqrt(_blur((v - _blur(v, 1.5)) ** 2, 1.5)).mean(-1)


def buzz(v) -> np.ndarray:
    """並びの乱れ（ざわつき）：線にそった向きにも、明暗が跳ねている量。線を横切る跳ねは数えない"""
    g = _blur(_grey(v), .7)
    x, y = (cv2.Sobel(g, cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))
    a, b, c = _blur(x * x, 2.5), _blur(y * y, 2.5), _blur(x * y, 2.5)
    return np.sqrt(np.maximum(0, (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c * c)))


def place(whole: np.ndarray, laid, size: tuple, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """元の大きさの写真を、台帳の場所（元の大きさ）へ置く：(絵, 写っていない所)。laid は、縮めた絵どうしの重ね方（台帳 → 今）"""
    h, w = size
    big = (round(w / ratio), round(h / ratio))
    x, y = ((cv2.resize(np.float32(v), big, interpolation=cv2.INTER_CUBIC) + .5) / ratio - .5 for v in AL.where(AL.back(laid), h, w))
    out = (x < 0) | (y < 0) | (x > whole.shape[1] - 1) | (y > whole.shape[0] - 1)
    return cv2.remap(whole, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)), out


def doubts(x, goods, use) -> list:
    """当たり：怪しい所（たて, よこ。縮めた絵の場所）。その場所の良品の幅からの外れ・良品のどれにも無い色・ざらつきの三つの地図から、順番に取る"""
    m, more, X, g = goods.mean(0), len(goods) / (len(goods) - 1), _blur(x), [_blur(v) for v in goods]
    M = _blur(m)
    span = np.max([_wide(np.abs(v - M).max(-1), 1) for v in g], 0) * more
    low, high = np.min([_thin(v, 1) for v in g], 0), np.max([_wide(v, 1) for v in g], 0)
    maps = (np.abs(X - M).max(-1) / (span + 6), np.maximum(low - X, X - high).max(-1) / 10, rough(x) / (np.max([_wide(rough(v), 1) for v in goods], 0) + 2))
    tops = []
    for q in maps:
        q = np.where(use, q, 0)
        ys, xs = np.nonzero((q == _wide(q, NEAR)) & (q > .5))
        best = np.argsort(-q[ys, xs])[:MOST]
        tops.append(list(zip(ys[best].tolist(), xs[best].tolist())))
    out = []
    for k in range(MOST):
        for t in tops:
            if k < len(t) and all(max(abs(t[k][0] - a), abs(t[k][1] - b)) > NEAR for a, b in out):
                out.append(t[k])
    return out


def _light(v, m, keep):
    out = np.empty_like(v)
    for c in range(3):
        a, b = v[..., c][keep], m[..., c][keep]
        out[..., c] = (v[..., c] - np.median(a)) * np.clip(np.std(b) / max(np.std(a), 1), .7, 1.4) + np.median(b)
    return out


def _fit(v, m, keep):
    """その場で合わせ直す（動きと回転だけ）。怪しい所は、合わせる手がかりに使わない（使うと、ずれた物を元へ戻してしまう）"""
    try:
        _, M = cv2.findTransformECC(_blur(_grey(m)), _blur(_grey(v)), np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, (3, 40, 1e-4), np.uint8(keep) * 255, 3)
    except cv2.error:
        return v
    mid = np.array([v.shape[1] / 2, v.shape[0] / 2])
    far = np.hypot(*(M @ np.append(mid, 1) - mid))
    return cv2.warpAffine(v, M, v.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) if far <= 12 else v


def _follow(v, m, most=14):
    """部品そのものに合わせる：先端や縁の場所をそろえ、同じ順番の画素どうしを見比べられるようにする"""
    a, b = (_blur(np.hypot(*(cv2.Sobel(_blur(_grey(q)), cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1))))) for q in (v, m))
    s = cv2.matchTemplate(np.pad(a, most, mode="edge"), b, cv2.TM_CCOEFF_NORMED)
    y, x = np.mgrid[-most:most + 1, -most:most + 1]
    j = np.unravel_index((s - .004 * np.hypot(y, x)).argmax(), s.shape)
    M = np.float32([[1, 0, j[1] - most], [0, 1, j[0] - most]])
    try:
        _, M = cv2.findTransformECC(b, a, M, cv2.MOTION_EUCLIDEAN, (3, 30, 1e-4), None, 3)
    except cv2.error:
        pass
    return cv2.warpAffine(v, M, v.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def ask(x, goods, y, x0) -> tuple | None:
    """(質問の答え, 切り出した範囲, その中の、変わった画素の群)。良品のどれかと同じ色しか無ければ None"""
    H, W = x.shape[:2]
    top, left = int(np.clip(y - ROOM, 0, H - 2 * ROOM)), int(np.clip(x0 - ROOM, 0, W - 2 * ROOM))
    cut = np.s_[top:top + 2 * ROOM, left:left + 2 * ROOM]
    yy, xx = np.mgrid[cut]
    far = np.hypot(yy - y, xx - x0)
    spot, keep = far <= SPOT, far > SPOT + 6
    all_ = [np.float32(v[cut]) for v in (x, *goods)]
    for _ in range(2):                                        # 一度合わせると、手本（良品の真ん中）がくっきりする。もう一度合わせる
        m = np.median(all_[1:], 0)
        all_ = [_light(_fit(_light(v, m, keep), m, keep), m, keep) for v in all_]
    X, g = _blur(all_[0], .8), [_blur(v, .8) for v in all_[1:]]
    off = np.maximum(0, np.maximum(np.min([_thin(v, 2) for v in g], 0) - X, X - np.max([_wide(v, 2) for v in g], 0))).max(-1)
    lab, _ = ndimage.label(off > OVER, np.ones((3, 3)))
    near = np.unique(lab[spot & (lab > 0)])
    if not len(near):
        return None
    on = lab == max(near, key=lambda k: off[(lab == k) & spot].sum())
    ys, xs = np.nonzero(on)
    m = np.median(g, 0)
    length, width = sorted((v + 1 for v in cv2.minAreaRect(np.float32(np.c_[xs, ys]))[1]), reverse=True)
    colour = np.median(X[on], 0)
    ring, same = (_wide(on, 6) > 0) & ~on, (np.abs(X - colour).max(-1) < 25) & (np.abs(m - colour).max(-1) < 30)
    joined = float((ring & same).sum() / max(1, ring.sum()))
    spread = float(np.percentile(cv2.distanceTransform(np.uint8(~(same & ~on)), cv2.DIST_L2, 3)[on], 90)) if joined >= JOINED else 0.
    around, dark = (_wide(on, 7) > 0) & (_wide(on, 2) == 0), (X - m).mean(-1)
    way = np.floor((np.arctan2(yy - top - ys.mean(), xx - left - xs.mean()) + np.pi) / (np.pi / 4)).astype(int) % 8
    shade = max((-float(np.median(dark[q])) for k in range(8) if (q := around & (way == k)).sum() >= 5), default=0.)
    m = np.median(all_[1:], 0)
    calm = [float(np.median(buzz(_follow(v, m))[spot])) for v in all_]
    strong = float(np.sort(off[on])[-25:].mean())
    return {"px": len(ys), "length": round(float(length), 1), "width": round(float(width), 1), "off": round(strong, 1), "size": round(strong * len(ys) ** .5, 1), "joined": round(joined, 2),
            "spread": round(spread, 1), "shadow": round(max(shade, 0.), 1), "buzz": round(calm[0] / (max(calm[1:]) + .5), 2)}, cut, on


def _things(x, out, goods, small, use) -> list:
    """当たりごとの答え：[(答え, 場所（元の大きさ）)]。同じ物は一度だけ"""
    ratio = use.shape[0] / x.shape[0]
    at = doubts(_down(x, use.shape), small, use & (_wide(_down(np.float32(out), use.shape) > .01, 3) == 0))
    got = []
    for a in each(lambda p: ask(x, goods, *(int((v + .5) / ratio) for v in p)), at):
        if a is None:
            continue
        on = np.zeros(x.shape[:2], bool)
        on[a[1]] = a[2]
        if not any((on & m).sum() > .5 * min(on.sum(), m.sum()) for _, m in got):
            got.append((a[0], on))
    return got


def learn(base, a, ma, pictures, ratio: float) -> None:
    """台帳 base に、元の大きさの良品と、良品から引いた線を持たせる。a, ma は、台帳の絵と見えない所。pictures は (縮めた絵, 見えない所, 元の大きさの絵)"""
    def one(p):
        v, mv, whole = p
        return place(whole, TL.tilt(a, v, ma, mv, AL.align(a, v, ma, mv)), ma.shape, ratio)
    placed = each(one, pictures)
    fine, gone = np.stack([v for v, _ in placed]), np.any([g for _, g in placed], 0)
    use = (_wide(ma, 3) == 0) & (_wide(_down(np.float32(gone), ma.shape) > .01, 3) == 0)
    small = np.stack([_down(v, ma.shape) for v in fine])
    most = []
    for i in range(len(fine)):
        got = [q for q, _ in _things(fine[i], gone, np.delete(fine, i, 0), np.delete(small, i, 0), use)]
        most.append([max((q[k] for q in got), default=0.) for k in ASKED])
    base.fine, base.fine_gone, base.fine_most = fine, gone, np.float32(most)


def _seeds(m, most=3) -> list:
    """見る所：場所の真ん中に一番近い画素と、そこから一番遠い画素（長い物は、端も見る）"""
    p = np.argwhere(m).astype(np.float32)
    out = [p[np.hypot(*(p - p.mean(0)).T).argmin()]]
    while len(out) < most and (far := np.min([np.hypot(*(p - q).T) for q in out], 0)).max() > 2 * NEAR:
        out.append(p[far.argmax()])
    return [tuple(int(v) for v in q) for q in out]


def look(base, ma, whole, laid, spots: list, ratio: float) -> list:
    """見つけた物 spots（今の絵での場所の印）を、一つずつ近くで見た答え。良品のどれかと同じ色しか無ければ None。
    times：ふつうの良品（一枚ずつ抜いて見た時の、真ん中の一枚）の、一番大きい物の何倍か"""
    if not spots:
        return []
    v, out = place(whole, laid, ma.shape, ratio)
    out = out | base.fine_gone
    line = np.maximum(np.median(base.fine_most, 0), 1e-3)
    x, y = AL.where(laid, *spots[0].shape)
    jobs = [(i, int((y[p] + .5) / ratio), int((x[p] + .5) / ratio)) for i, m in enumerate(spots) for p in _seeds(m)]
    jobs = [j for j in jobs if 0 <= j[1] < out.shape[0] and 0 <= j[2] < out.shape[1] and not out[j[1], j[2]]]
    got, seen = [None] * len(spots), {j[0] for j in jobs}
    for (i, *_), a in zip(jobs, each(lambda j: ask(v, base.fine, *j[1:]), jobs)):
        if a is None:
            continue
        q = a[0]
        value = np.array([q[k] for k in ASKED])
        q["times"] = round(float((value / line)[LINED].max()), 2)
        q["what"] = "spread" if q["joined"] >= JOINED and q["spread"] >= 2 else "buzz" if q["buzz"] > max(1., line[3]) else "stuck" if q["joined"] < JOINED and q["length"] < line[1] else "new"
        if got[i] is None or q["times"] > got[i]["times"]:
            got[i] = q
    return [q if q or i in seen else {} for i, q in enumerate(got)]          # {}：近くからは見られなかった所
