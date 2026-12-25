"""動きの地図：二枚の絵で、どこが・どちらへ・何 px（mm）動き、どれだけ伸び縮みしたかを、升目ごとに ± つきで測る。

  重ねる    まず全体（置き方のずれ・回り）を合わせ、残りを、小さい絵から順に、升目の窓ごとに詰める。
           窓どうしは、答えを混ぜない。だから、ひびや継ぎ目を境に片側だけがずれた所も、なまらずに出る
  ±        窓の中の形のはっきりさと、絵の雑音（となりとのつながりも）から出す。雑音が作る見かけの形は、手がかりに数えない
  分からない  形の無い所、二枚で絵が変わっていて合わない所は「分からない」。0 とは言わない
  物の動き   一番多くの升目が乗る「全体の動き」（置き方の違い）を引いた残り。動かない所を指定すれば、そこを基準にする

言うのは、写った絵の上での動きだけ。奥行きの動きや、動いた理由は分からない。
"""
from __future__ import annotations

import cv2
import numpy as np

from . import align as AL, base as B0, ends as EN, light as LI, noise as NO
from .compare import CompareError, Rules
from .read import Picture
from .say import phrase
from .work import median

GRID = 16                    # px：升目の間
WINDOW = 9.                  # px：窓の広さ（標準偏差）
STEPS = (4, 2, 1)            # 絵を何分の 1 にして始めるか
BLUR = .4                    # px：これより誤差が大きい升目は「分からない」
LEAST = .02                  # px：絵の写し直しで残る誤差。これより細かくは信じない
EDGE = .05                   # px：急な縁で、描き直しやぼけの違いのせいで残る、画素ごとの場所の食い違い
ASIDE = 8.                   # px：手がかりが、升目の真ん中からこれより離れた所にしか無ければ、その升目の動きとは言わない
SURE = 4.5                   # 誤差の何倍動いて、はじめて「動いた」と言うか
AGREE = 1.6                  # 合わせた後の差が、雑音の何倍（2 乗で）を超えたら「絵が変わっていて合わない」か
FAR = 12.                    # px：全体の動きから、ここまでの動きを探す


def measure(ref: Picture, test: Picture, rules: Rules | None = None, still: np.ndarray | None = None) -> dict:
    """still は、動かない所（基準点）の真偽（今の絵と同じ大きさ）。場所は、今の絵の画素。move は、物が動いた向き（右, 下）"""
    rules = rules or Rules()
    a, ma = B0.prepare(ref)
    b, mb = B0.prepare(test)
    if a.shape[2] != b.shape[2]:
        raise CompareError("色の持ち方（灰・色・透け）が違います")
    h, w = mb.shape
    if min(h, w) < 4 * GRID:
        raise CompareError("画像が小さ過ぎて、動きの地図を作れません")
    laid = AL.align(a, b, ma, mb, vague=EN.vague(ref, test, rules))
    if laid.how == "確かめられない":
        raise CompareError("同じ形が見つからず、位置を合わせられません")
    a, b = (np.where(m, np.nanmedian(v), v.mean(-1)).astype(np.float32) for v, m in ((a, ma), (b, mb)))
    D = np.zeros((h, w, 2), np.float32)
    for step in STEPS:
        for turn in range(4 if step > 1 else 6):
            d, err, fit = _once(a, b, ma, mb, laid, D, step, ref, test, rules)
            good = np.isfinite(err).all(-1) & (err.max(-1) < 4 * BLUR)      # 合わなさは、まだ動かす前の物なので、ここでは見ない。外れは、まわりとの見比べで除く
            new = _spread(d, np.where(good, 1 / np.maximum(err.max(-1), LEAST) ** 2, 0), (h, w), step)
            change = float(np.abs(new - D).max())
            D = new
            if change < .02 * step:
                break
    ys, xs = (np.arange(GRID // 2, n, GRID) for n in (h, w))
    d, err, fit, seen = (v[np.ix_(ys, xs)] for v in _once(a, b, ma, mb, laid, D, 1, ref, test, rules, last=True))
    err = np.hypot(err, LEAST)
    known = np.isfinite(err).all(-1) & (err.max(-1) < BLUR) & (fit < AGREE)
    X, Y = np.meshgrid(xs, ys)
    known &= np.hypot(seen[..., 0] - X, seen[..., 1] - Y) < ASIDE
    X, Y = (np.where(known, seen[..., c], q) for c, q in enumerate((X, Y)))
    M = laid.M
    fx, fy = X + d[..., 0], Y + d[..., 1]
    whole = np.stack([M[0, 0] * fx + M[0, 1] * fy + M[0, 2] - X, M[1, 0] * fx + M[1, 1] * fy + M[1, 2] - Y], -1)      # 今の画素 → 前の絵の場所
    base = known if still is None else known & np.asarray(still, bool)[np.ix_(ys, xs)]
    if base.sum() < 6:
        raise CompareError("動かない所に、位置の手がかりがありません" if still is not None else "動きを測れる形が、ほとんどありません")
    P, rest = _whole(X, Y, whole, err, base)
    move = -(whole - rest)
    size = np.hypot(move[..., 0], move[..., 1])
    e = np.sqrt((err ** 2 * move ** 2).sum(-1)) / np.maximum(size, 1e-9)
    moved = known & (size > SURE * np.maximum(e, 1e-9))
    lost = ~known & np.isfinite(err).all(-1) & (fit >= AGREE)      # 形はあるのに、二枚で合わない所：大きく動いたか、変わった
    got = {"x": X, "y": Y, "whole": whole, "move": move, "error": err, "known": known, "moved": moved, "fit": fit, "lost": lost}
    stretch, wrong = _stretch(got)
    notes = []
    if known.mean() < .2:
        notes.append(phrase("動きを測れたのは、画像の {0:.0%} だけ。残りは、手がかりになる形が無いか、二枚で画像が変わっていて分からない", known.mean()))
    if still is None:
        notes.append("一番多くの升目が乗る動きを、置き方の違いとみなして引いた。画像の大半がいっしょに動いた時は、分からない")
    got.update(size=[w, h], grid=GRID, unit=test.unit, spacing_mm=test.spacing, place={**laid.told, "matrix": [[round(float(v), 6) for v in q] for q in P]}, seen=round(float(known.mean()), 4), notes=notes, stretch=stretch, stretch_error=wrong)
    got["parts"], got["unmatched"] = _parts(got), int(lost.sum())
    if lost.any():
        notes.append(phrase("形が合わず、動きを測れない所が {0} 升目ある（図の赤い枠）。およそ {1:g} px より大きく動いたか、物そのものが変わっている。大きな動きは「画像比較」で測れる", got["unmatched"], FAR))
    return got


def _stretch(got):
    """升目ごとの (広さの伸び縮み, 誤差)。まわり 3×3（足りなければ 5×5）の、測れた升目の動きに、平らな傾きを当てはめる。これより狭い伸び縮みは、小さめに出る"""
    x, y, u, e, k = got["x"], got["y"], got["move"], got["error"], got["known"]
    out, wrong = np.full(k.shape, np.nan), np.full(k.shape, np.nan)
    for i, j in np.argwhere(k):
        for r in (1, 2):
            s = np.s_[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
            m = k[s]
            if m.sum() >= 6:
                break
        else:
            continue
        P = np.stack([np.ones(m.sum()), x[s][m] - x[i, j], y[s][m] - y[i, j]], 1)
        total, var, fine = 0., 0., True
        for c in (0, 1):
            Q = P / e[s][m][:, c:c + 1]
            H = Q.T @ Q
            if np.linalg.cond(H) > 1e6:
                fine = False
                break
            C = np.linalg.inv(H)
            b = C @ Q.T @ (u[s][m][:, c] / e[s][m][:, c])
            bad = float(((u[s][m][:, c] / e[s][m][:, c] - Q @ b) ** 2).sum()) / max(1, m.sum() - 3)
            total, var = total + b[c + 1], var + C[c + 1, c + 1] * max(1., bad)
        if fine:
            out[i, j], wrong[i, j] = total, np.sqrt(var)
    return out, wrong


def _parts(got) -> list:
    """同じ向きに動いた、となり合う升目のまとまり（大きく動いた順）"""
    moved, u, e = got["moved"], got["move"], got["error"].max(-1)
    own, no = np.zeros(moved.shape, int), 0
    for i, j in np.argwhere(moved):
        if own[i, j]:
            continue
        no += 1
        own[i, j], line = no, [(i, j)]
        while line:
            a, b = line.pop()
            for c, d in np.argwhere(moved[max(0, a - 2):a + 3, max(0, b - 2):b + 3] & (own[max(0, a - 2):a + 3, max(0, b - 2):b + 3] == 0)) + (max(0, a - 2), max(0, b - 2)):
                if u[a, b] @ u[c, d] > .7 * np.linalg.norm(u[a, b]) * np.linalg.norm(u[c, d]):
                    own[c, d] = no
                    line.append((c, d))
    out = []
    for n in range(1, no + 1):
        m = own == n
        if m.sum() < 2:                                       # 一つだけの升目は、偶然か、小さな変化のせい。地図には残し、まとまりとは言わない
            continue
        size = np.where(m, np.hypot(u[..., 0], u[..., 1]), 0)
        i, j = np.unravel_index(int(size.argmax()), m.shape)
        w = 1 / e[m] ** 2
        mean = (u[m] * w[:, None]).sum(0) / w.sum()
        near = m & np.isfinite(got["stretch"]) & (np.abs(got["stretch"]) > 3 * np.nan_to_num(got["stretch_error"], nan=np.inf))
        x0, y0 = got["x"][m].min() - GRID / 2, got["y"][m].min() - GRID / 2
        row = {"box": [round(float(v)) for v in (x0, y0, got["x"][m].max() + GRID / 2 - x0, got["y"][m].max() + GRID / 2 - y0)], "tiles": int(m.sum()), "move": [round(float(v), 3) for v in mean],
               "most": {"at": [round(float(got[k][i, j]), 1) for k in "xy"], "move": [round(float(v), 3) for v in u[i, j]], "px": round(float(size[i, j]), 3), "error": round(float(e[i, j]), 3)}}
        if near.any():
            k = np.argmax(np.where(near, np.abs(got["stretch"]), 0))
            row["stretch"] = [round(float(got["stretch"].ravel()[k]), 4), round(float(got["stretch_error"].ravel()[k]), 4)]
        if got["spacing_mm"]:
            row["most"].update(mm=round(float(np.hypot(*(u[i, j] * got["spacing_mm"][::-1]))), 4), error_mm=round(float(e[i, j] * max(got["spacing_mm"])), 4))
        out.append(row)
    out.sort(key=lambda r: -r["most"]["px"])
    return [{"no": k + 1, **r} for k, r in enumerate(out)]


def _once(a, b, ma, mb, laid, D, step, ref, test, rules, last=False):
    """今の動き D から始めて、画素ごとの窓でもう一歩：(動き, 誤差, 合わなさ)。step 分の 1 の絵で見る"""
    h, w = b.shape
    now = AL.Laid(laid.M, laid.how, laid.error, laid.agree, D)
    A, gone = AL.lay(a, ma, now, (h, w))
    use = ~(gone | mb)
    if rules.clip and rules.light == "fit":                   # 二枚とも振り切れた所は、本当の値が分からない。動きの手がかりにもしない
        clear = use & ~EN.blown(ref, test, now, ma, (h, w)).any(-1)
        use = clear if clear.sum() >= 400 else use
    A0 = np.where(gone, median(A[use]), A)
    fit = LI.match(A0, b, use, 1, B0.least(ref, test, A0))[0] if rules.light == "fit" else A0
    r = np.where(use, b - fit, 0).astype(np.float32)
    m = np.where(use, (b + fit) / 2, fit).astype(np.float32)
    if step > 1:
        k = lambda v: cv2.resize(v, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)      # noqa: E731
        r, m, use = k(r), k(m), k(use.astype(np.float32)) > .99
    sigma, _ = NO.measure(r, cv2.GaussianBlur(m, (0, 0), 1.), NO.steep(m), use, B0.least(ref, test, fit) / step)
    r = np.where(use, r / sigma, 0).astype(np.float32)
    soft = cv2.GaussianBlur(r, (0, 0), 1.)
    wide = 3. if last else 4.
    weight = np.where(use, 1 / (1 + (soft / wide) ** 2) ** 2, 0).astype(np.float32)          # 変わった所（傷）には引っぱられない
    if last:                                                  # 変わった所の縁は、差が半端で重みが残るのに、傾きは強い。まわりごと外す
        weight = cv2.erode(weight, np.ones((9, 9), np.uint8))
    grad = lambda v: [cv2.sepFilter2D(v, cv2.CV_32F, *q) for q in ((SLOPE, SMOOTH), (SMOOTH, SLOPE))]          # noqa: E731
    g = [q / sigma for q in grad(m)]
    n = grad(r)
    loose = np.sqrt(1 + EDGE ** 2 * (g[0] ** 2 + g[1] ** 2))    # 急な縁ほど、差は雑音より大きく残る。それを見込む
    weight = weight / loose ** 2
    win = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), WINDOW)                   # noqa: E731
    W = np.maximum(win(weight), 1e-6)
    # 今までの動きに「足す分」でなく、窓の動きそのものを解く。足す形だと、窓より細かいゆらぎが消えずに、回すほどたまる
    was = [k(D[..., c]) / step if step > 1 else D[..., c] for c in (0, 1)]
    goal = r + g[0] * was[0] + g[1] * was[1]
    # 平らな足し算の違いは、窓ごとに引く
    mean = [win(weight * q) / W for q in (*g, goal)]
    gx, gy, e = (q - v for q, v in zip((*g, goal), mean))
    calm = weight * loose ** 2 > .5
    noise = [float((n[i] * n[j])[calm].mean()) / 4 if calm.any() else 0. for i, j in ((0, 0), (0, 1), (1, 1))]      # 二枚の平均の絵に残る雑音が作る、見かけの傾き
    xx, xy, yy = (win(weight * p) - W * q for p, q in ((gx * gx, noise[0]), (gx * gy, noise[1]), (gy * gy, noise[2])))
    tx, ty = win(weight * gx * e), win(weight * gy * e)
    far = [win(weight * q) for q in was]                      # 見かけの傾きの分は、こちらからも引く
    tx, ty = tx - noise[0] * far[0] - noise[1] * far[1], ty - noise[1] * far[0] - noise[2] * far[1]
    det = xx * yy - xy * xy
    half = (xx + yy) / 2
    low = half - np.sqrt(np.maximum((xx - yy) ** 2 / 4 + xy * xy, 0))                        # いちばん手がかりの弱い向き
    ok = (low > .05 * (noise[0] + noise[2]) / 2 * W + 1e-9) & (det > 0)
    det = np.where(ok, det, 1.)
    # 誤差：雑音のとなりとのつながりを入れて、窓の中の足し算のばらつきを出す
    link = _link(r, calm)
    lx, ly = (cv2.filter2D(q, cv2.CV_32F, link, borderType=cv2.BORDER_REFLECT) for q in (gx * weight * loose, gy * weight * loose))
    small = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), WINDOW / np.sqrt(2)) / (4 * np.pi * WINDOW ** 2)      # 窓の重みの 2 乗    # noqa: E731
    bxx, bxy, byy = small(weight * loose * gx * lx), small(weight * loose * gx * ly), small(weight * loose * gy * ly)
    ixx, ixy, iyy = yy / det, -xy / det, xx / det
    vx = ixx * (ixx * bxx + ixy * bxy) + ixy * (ixx * bxy + ixy * byy)
    vy = ixy * (ixy * bxx + iyy * bxy) + iyy * (ixy * bxy + iyy * byy)
    err = np.where(ok[..., None], np.sqrt(np.maximum(np.dstack([vx, vy]), 0)), np.inf).astype(np.float32) * step
    go = np.dstack([ixx * tx + ixy * ty, ixy * tx + iyy * ty]) * step
    here = np.dstack(was) * step
    long = np.hypot(*(go - here).transpose(2, 0, 1))          # 一度に進むのは、見ている絵で 1.5 画素まで
    go = np.where(ok[..., None], here + (go - here) * np.minimum(1, 1.5 * step / np.maximum(long, 1e-9))[..., None], here).astype(np.float32)
    bad = win(np.where(use, np.minimum((r / loose) ** 2, 25), 0)) / np.maximum(win(use.astype(np.float32)), 1e-3)
    bad = np.where(win(use.astype(np.float32)) > .5, bad, np.inf)
    if last:                                                  # 手がかりのある場所の真ん中。升目の真ん中でなく、そこの動きとして言う
        q = weight * (gx * gx + gy * gy - noise[0] - noise[2])
        x, y = (np.arange(n_, dtype=np.float32) for n_ in q.shape[::-1])
        n_ = np.maximum(win(q), 1e-6)
        return go, err, bad, np.dstack([win(q * x) / n_, win(q * y[:, None]) / n_])
    if step > 1:
        up = lambda v: cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)              # noqa: E731
        go, err, bad = np.dstack([up(go[..., 0]), up(go[..., 1])]), np.dstack([up(err[..., 0]), up(err[..., 1])]), up(bad)
    return go, err, bad


SLOPE, SMOOTH = np.float32([-.1069, -.2846, 0, .2846, .1069]), np.float32([.0357, .2489, .4308, .2489, .0357])          # なめらかな絵の傾き（5 点）


def _link(r, calm, far=4) -> np.ndarray:
    """差の雑音が、となりの画素とどれだけつながっているか（ずらした物どうしの掛け算の平均）"""
    q = np.where(calm, np.clip(r, -4, 4), 0)
    n = float((q * q).sum()) + 1e-9
    h, w = q.shape
    out = np.zeros((2 * far + 1,) * 2, np.float32)
    for dy in range(far + 1):
        for dx in range(-far, far + 1):
            a, b = q[dy:, max(0, dx):w + min(0, dx)], q[:h - dy, max(0, -dx):w - max(0, dx)]
            out[far + dy, far + dx] = out[far - dy, far - dx] = float((a * b).sum()) / n
    return np.where(np.abs(out) > .02, out, 0).astype(np.float32)


def _spread(d, trust, size, step) -> np.ndarray:
    """次の一歩の出発点：外れた答えを、まわりの真ん中の値で直し、手がかりの無い所は、まわりからつなぐ。答えそのものには使わない"""
    k = GRID // 2
    pick = np.s_[k // 2::k, k // 2::k]
    v, t = d[pick].copy(), trust[pick]
    t = np.minimum(t, 1 / LEAST ** 2) * LEAST ** 2
    for c in (0, 1):
        q = np.where(t > 0, v[..., c], np.nan)
        far = ~(np.abs(q - _middle(q, 5 if step > 1 else 3)) < .75 * step)
        t = np.where(far, 0, t)
    out = np.zeros_like(v)
    top = np.zeros(t.shape)
    for s in (.6, 1.5, 4., 12., 40.):                         # 近い所から順に、足りない所だけを広い窓で埋める
        W = cv2.GaussianBlur(t.astype(np.float64), (0, 0), s)
        for c in (0, 1):
            q = cv2.GaussianBlur(t * v[..., c], (0, 0), s) / np.maximum(W, 1e-12)
            out[..., c] = np.where(top > 0, out[..., c], q)
        top = np.where(top > 0, top, W > 1e-4)
    x, y = (np.clip((np.arange(n, dtype=np.float32) - k // 2) / k, 0, m - 1) for n, m in ((size[1], t.shape[1]), (size[0], t.shape[0])))
    return np.clip(np.dstack([cv2.remap(np.float32(out[..., c]), *np.meshgrid(x, y), cv2.INTER_LINEAR) for c in (0, 1)]), -FAR, FAR)


def _middle(q, size) -> np.ndarray:
    """まわり size × size の中の、値のある所の真ん中の値。値が三つ以上ある所だけ（ほかは NaN）"""
    w = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(np.float64(q), size // 2, mode="edge"), (size, size)).reshape(*q.shape, -1), -1)                # NaN は、最後に並ぶ
    n = np.isfinite(w).sum(-1)
    at = lambda i: np.take_along_axis(w, np.maximum(i, 0)[..., None], -1)[..., 0]             # noqa: E731
    return np.where(n > 2, (at((n - 1) // 2) + at(n // 2)) / 2, np.nan).astype(q.dtype)


def _whole(X, Y, whole, err, base):
    """置き方の違い（ずれ・回り・大きさ）：一番多くの升目が乗る動き。(2×3, 升目ごとの動き)"""
    cx, cy = X.mean(), Y.mean()
    x, y, o, l = X - cx, Y - cy, np.zeros(X.shape), np.ones(X.shape)
    A = np.stack([np.stack([x, -y, l, o], -1), np.stack([y, x, o, l], -1)], -2).astype(np.float64)
    q, e = whole[base], np.maximum(err[base], LEAST)
    G = A[base]
    p = np.r_[0, 0, np.median(q, 0)]
    wide = np.inf
    for turn in range(40):
        off = np.hypot(*((q - G @ p) / e).T)
        s = max(1., 1.4826 * float(median(off)) / 1.7)
        wide = min(wide, s) if turn > 5 else s
        w = np.where(off < 5 * wide, (1 - (off / (5 * wide)) ** 2) ** 2, 0)[:, None] / e ** 2
        H = np.einsum("nki,nk,nkj->ij", G, w, G) + 1e-9 * np.eye(4)
        new = np.linalg.solve(H, np.einsum("nki,nk,nk->i", G, w, q))
        if np.abs(new - p).max() < 1e-7:
            break
        p = new
    c, s_, tx, ty = p
    return np.float64([[1 + c, -s_, tx - c * cx + s_ * cy], [s_, 1 + c, ty - s_ * cx - c * cy]]), A @ p
