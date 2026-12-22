"""基準の絵と調べる絵の、違う所を見つけて測る。物差しは、決まった数でなく、その絵の雑音。

  合わせる   基準の方だけを動かす（align）。全体の明るさの違いも当てはめ、合わせた分を必ず答えに書く（変化を黙って消さないため）
  雑音      差のばらつきを、明るさごとに測る（明るい所ほどざらつく絵もある）。急な縁には、重ね残りの分を足す
  見つける   丸い窓 5 段と、細長い窓 8 方向 2 長さで、弱く広い差も細い差も集める。いちばん確かな所から一つずつ取り出し、
            その分を差し引いてから次を探す（強い傷のすそを、別の傷と数えないため）
  しきい値   「傷の無い絵 1 枚あたり、偶然の知らせを何回まで許すか」から決める。値の単位にも分野にも関係しない
  言う事    違う所のほかに、比べていない所・振り切れて見えない所・この絵で見つけられる一番弱い差
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage, stats

from . import align as AL
from .read import Picture

ROUND = (.7, 1.4, 2.8, 5.6, 11.2)        # px：丸い窓の広さ（標準偏差）
LONG = ((1., 5.), (1., 10.))             # px：細長い窓の（太さ, 長さ）
WAYS = 8
BINS = 24                                # 雑音を測る、明るさの段
ENOUGH = 60000                           # 画素：ばらつきを測るのに使う数
MOST = 300                               # 一つずつ取り出す数の上限
MANY = .05                               # 見える所のこれだけ以上が違えば、位置の間違いも疑う
LITTLE = .7                              # 重なりがこれより少ない時も
WIDE = .35                               # 見える所のこれだけ以上が違えば、同じ物の前後とは言わない
TELL = (3., 8., 20.)                     # px：見つけられる弱さを言う、丸い傷の直径


class CompareError(ValueError):
    pass


@dataclass
class Rules:
    """分野の決まり。書いていない所は、どの分野でも使える値。"""
    name: str = "general"
    false_per_picture: float = .05       # 傷の無い絵 1 枚あたり、偶然の知らせをここまで許す
    least: float | None = None           # これより小さい差は、違いと数えない（値の単位で）
    light: str = "fit"                   # fit：全体の明るさの違いを合わせる　keep：合わせない（値そのものに意味がある時）
    least_px: int = 1                    # これより小さい所は数えない
    turned: bool = True                  # そのままで比べられない時は、大きく回した位置も試す
    evidence: tuple = ()                 # 本物の絵で確かめた記録


def _kernels() -> list[np.ndarray]:
    out = []
    for s in ROUND:
        r = int(np.ceil(3 * s))
        g = np.exp(-np.arange(-r, r + 1) ** 2 / 2 / s ** 2)
        out.append(np.outer(g, g))
    for thin, long in LONG:
        r = int(np.ceil(2.5 * long))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        for k in range(WAYS):
            c, s = np.cos(np.pi * k / WAYS), np.sin(np.pi * k / WAYS)
            out.append(np.exp(-((c * x + s * y) / long) ** 2 / 2 - ((-s * x + c * y) / thin) ** 2 / 2))
    return [np.float32(k / np.sqrt((k ** 2).sum())) for k in out]           # 独立な雑音なら、窓を通しても 1 のまま


KERNELS = _kernels()


def _filter(v: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(v, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)


def _mad(v: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.


def _terms(shape, order: int) -> np.ndarray:
    y, x = np.meshgrid(np.linspace(-1, 1, shape[0], dtype=np.float32), np.linspace(-1, 1, shape[1], dtype=np.float32), indexing="ij")
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)])


def _match_light(ref: np.ndarray, test: np.ndarray, see: np.ndarray) -> tuple[np.ndarray, dict]:
    """基準を、調べる絵の明るさへ。倍（場所で少し変わってよい）と足し（ゆるい傾きまで）。変わった所には引っぱられない。"""
    mul, add = _terms(ref.shape, 1), _terms(ref.shape, 2)
    at = np.flatnonzero(see)
    at = at[:: max(1, len(at) // 40000)]
    R, T = ref.ravel()[at].astype(np.float64), test.ravel()[at].astype(np.float64)
    mid, wide = float(np.median(R)), float(R.std()) or 1.
    X = np.concatenate([mul.reshape(3, -1)[:, at] * (R - mid) / wide, add.reshape(6, -1)[:, at]]).T
    w, b = np.ones(len(T)), None
    keep = 1e-6 * len(T) * np.eye(9)
    for _ in range(15):
        A = X * w[:, None]
        new = np.linalg.solve(A.T @ X + keep, A.T @ T)
        e = T - X @ new
        s = _mad(e) + 1e-9 * (np.abs(T).max() + 1)
        w = np.where(np.abs(e) < 4.7 * s, (1 - (e / (4.7 * s)) ** 2) ** 2, 0)
        if b is not None and np.abs(new - b).max() < 1e-6 * (np.abs(new).max() + 1e-12):
            break
        b = new
    gain, plus = np.tensordot(new[:3], mul, 1) / wide, np.tensordot(new[3:], add, 1)
    out = (gain * (ref - mid) + plus).astype(np.float32)
    g = float(np.median(gain[see]))
    return out, {"times": round(g, 4), "plus": round(float(np.median((out - ref)[see])), 4)}


def _noise(r: np.ndarray, level: np.ndarray, steep: np.ndarray, use: np.ndarray, floor: float) -> tuple[np.ndarray, float]:
    """(平らな所での雑音の大きさ（画素ごと）, 縁の急さ 1 あたりの重ね残り)"""
    at = np.flatnonzero(use)
    at = at[:: max(1, len(at) // 150000)]
    e, v, g = r.ravel()[at], level.ravel()[at], steep.ravel()[at]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, BINS + 1)))
    mids, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (v >= lo) & (v <= hi)
        b &= g <= np.quantile(g[b], .5) if b.sum() > 200 else True
        if b.sum() >= 80:
            mids.append(float(np.median(v[b])))
            sig.append(max(_mad(e[b]), floor))
    if not mids:
        return np.full(r.shape, max(_mad(e), floor), np.float32), 0.
    sig = np.float64(sig)
    if len(sig) > 4:                                          # 一段だけ飛び出た値は、傷か縁のせい
        sig = np.maximum(ndimage.median_filter(sig, 3, mode="nearest"), floor)
    sigma = np.interp(level, mids, sig).astype(np.float32)
    # 急な所での余り。2 割の外れまで入れて測る（重ね残りは、縁に沿ってまだらに出る）
    s, k = sigma.ravel()[at], 0.
    hard = g > np.quantile(g, .9)
    hard &= g > 3 * s
    if hard.sum() > 50:
        over = np.quantile(np.maximum(e[hard] ** 2 - (1.5 * s[hard]) ** 2, 0) / g[hard] ** 2, .9)
        k = float(np.sqrt(over)) / 1.28
    return sigma, k


def _over(f, soft, m, most) -> float:
    """重ね残りが、この窓でどれだけ残るか。縁の近くの実際の値から測る（同じ向きに出るとは限らない）。"""
    near = (soft > np.quantile(soft, .8)) & (soft > .05)
    if near.sum() < 100:
        return most if near.any() else 0.
    f2 = (f[near] ** 2).mean(-1)
    return min(most, float(np.sqrt(np.quantile(np.maximum(f2 - (1.5 * m) ** 2, 0) / soft[near] ** 2, .99))) / 2.33)


def _steep(v: np.ndarray) -> np.ndarray:
    n = np.ones((3, 3), np.uint8)
    s = cv2.GaussianBlur(v, (0, 0), .7)
    return cv2.morphologyEx(s, cv2.MORPH_GRADIENT, n)


def _prepare(p: Picture) -> tuple[np.ndarray, np.ndarray]:
    v = p.values.astype(np.float32)
    if p.colours == "色と透け":                                # 透けた所の下に隠れた色は、見えないので比べない
        top = p.limits[1] if p.limits else 1.
        v = np.dstack([v[..., :-1] * v[..., -1:] / top, v[..., -1]])
    v = v[..., None] if v.ndim == 2 else v
    miss = np.isnan(v).any(-1)
    return v, miss




def compare(ref: Picture, test: Picture, rules: Rules | None = None, leave: np.ndarray | None = None) -> dict:
    """基準の絵 ref と、調べる絵 test の、違う所。leave は比べない範囲（調べる絵と同じ大きさの真偽）。"""
    rules = rules or Rules()
    got = _compare(ref, test, rules, leave, False)
    if rules.turned and (got.get("place_matters") or got.get("differs", 0) > MANY or got.get("seen", 1) < LITTLE):
        # 違う所が多過ぎる時・重なりが少ない時は、位置の間違いを疑う。大きく回した答えの方が、はっきりよく合えばそちら
        again = _compare(ref, test, rules, leave, True)
        a, b = (g.get("place", {}).get("agree", -1.) for g in (got, again))
        if again["verdict"] != "比べられない" and 1 - b < .5 * (1 - a):
            again["notes"].append(f"絵が大きく回っていた（{again['place']['turn']:g} 度）ので、回して合わせた")
            got = again
    got.pop("place_matters", None)
    return got


def _compare(ref, test, rules, leave, far) -> dict:
    """場所は全部、調べる絵の画素で言う（左上の画素のまん中が 0, 0）。"_" の中は、図を描くための配列。"""
    a, ma = _prepare(ref)
    b, mb = _prepare(test)
    base = {"size": [b.shape[1], b.shape[0]], "unit": test.unit, "spacing_mm": test.spacing, "rules": rules.name, "notes": [*(f"基準：{n}" for n in ref.notes), *test.notes]}
    cannot = lambda why, **more: {"verdict": "比べられない", "why": why, **base, "changes": [], **more, "_": {}}          # noqa: E731
    if a.shape[2] != b.shape[2]:
        if 1 in (a.shape[2], b.shape[2]):
            return cannot("片方は灰、片方は色の絵です")
        return cannot("透けのある絵と、無い絵です")
    if ref.unit != test.unit and ref.unit and test.unit:
        return cannot(f"値の単位が違います（{ref.unit} と {test.unit}）")
    if ref.stored.shape == test.stored.shape and ref.stored.dtype == test.stored.dtype and (ref.slope, ref.intercept) == (test.slope, test.intercept) \
            and np.array_equal(ref.stored, test.stored, equal_nan=ref.stored.dtype.kind == "f"):
        return {"verdict": "同じ", **base, "changes": [], "seen": round(float((~mb).mean()), 4), "_": {}}
    if ma.all() or mb.all():
        return cannot("値のある画素がありません")
    leave = np.zeros(mb.shape, bool) if leave is None else np.asarray(leave, bool)
    if leave.shape != mb.shape:
        raise CompareError("比べない範囲の大きさが、調べる絵と違います")

    laid = AL.align(a, b, ma, mb | leave, far)
    A, gone = AL.lay(a, ma, laid, mb.shape)
    A = A if A.ndim == 3 else A[..., None]
    see = ~(gone | mb | leave)
    base["place"], base["seen"] = laid.told, round(float(see.mean()), 4)
    if see.sum() < 400:
        return cannot("重なる所が、ほとんどありません", place_matters=True)
    lift = AL.lay(ref.clipped.astype(np.float32), np.zeros(ma.shape, bool), laid, mb.shape)[0] > .5
    blind = lift & test.clipped & see
    base["clipped"] = round(float(blind[see].mean()), 4)
    use = see & ~blind
    if use.sum() < 400:
        return cannot("ほとんどの所が、振り切れています")
    if laid.how == "確かめられない":
        flat = [max(_mad(cv2.GaussianBlur(v[..., 0], (0, 0), 4)[m]) / (_mad((v[..., 0] - cv2.GaussianBlur(v[..., 0], (0, 0), 1))[m]) + 1e-9), 0) for v, m in ((np.nan_to_num(a), ~ma), (np.nan_to_num(b), use))]
        if max(flat) > 1. or a.shape != b.shape:
            return cannot("同じ形が見つからず、位置を合わせられません", place_matters=True)
        base["notes"].append("位置を確かめる手がかりが無い絵。ずれていないものとして比べた")

    C = a.shape[2]
    b0 = np.where(mb[..., None], 0, b)
    R, light, sig, tilt = np.zeros_like(b0), [], np.zeros_like(b0), np.zeros_like(b0)
    step = max(abs(ref.step), abs(test.step))
    for c in range(C):
        A0 = np.where(gone, np.median(A[..., c][see]), A[..., c])
        fit, told = _match_light(A0, b0[..., c], use) if rules.light == "fit" else (A0, None)
        light.append(told)
        r = np.where(use, b0[..., c] - fit, 0)
        level, steep = cv2.GaussianBlur(fit, (0, 0), 1.), _steep(fit)
        sigma, k = _noise(r, level, steep, use, max(.29 * step * np.sqrt(2), 1e-7 * float(np.abs(fit).max() + 1e-30)))
        R[..., c], sig[..., c], tilt[..., c] = r, sigma, k * steep
    base["light"] = light if rules.light == "fit" else None
    Z = np.where(use[..., None], R / sig, 0).astype(np.float32)
    turn = np.eye(C, dtype=np.float32)
    if C > 1:                                                 # 色どうしの雑音のつながりを外す
        q = Z[use][:: max(1, int(use.sum()) // 50000)]
        q = q[(np.abs(q) < 4).all(1)]
        if len(q) > 100:
            w, U = np.linalg.eigh(np.cov(q.T) + 1e-3 * np.eye(C))
            turn = np.float32(U @ np.diag(w ** -.5) @ U.T)
            Z = Z @ turn
    rough = np.where(use, np.sqrt(((tilt / sig) ** 2).mean(-1)), 0).astype(np.float32)

    tests = use.sum() * sum(min(1., 1 / (2 * np.pi * (k ** 2).sum() * 0 + (k > k.max() * .5).sum())) for k in KERNELS)       # 窓の広さの分だけ、独立な見方は減る
    K = float(np.sqrt(stats.chi2.isf(min(rules.false_per_picture / tests, .01), C)))
    F = [np.dstack([_filter(Z[..., c], k) for c in range(C)]) if C > 1 else _filter(Z[..., 0], k)[..., None] for k in KERNELS]
    soft = [cv2.GaussianBlur(rough, (0, 0), s) for s in (*ROUND, 2., 3.)]
    soft = [soft[n] if n < len(ROUND) else soft[len(ROUND) + (n - len(ROUND)) // WAYS] for n in range(len(KERNELS))]
    clean = use.copy()                                        # まだ何も取り出していない所。雑音は、ここだけで測り直す

    def yardsticks():
        """(窓ごとの雑音, 画素ごとの物差し)。強い傷のすそが雑音に混ざると弱い傷が隠れるので、取り出すたびに測り直す"""
        unit, down = [], []
        at = np.flatnonzero(clean)
        at = at[np.random.default_rng(0).integers(0, len(at), ENOUGH)] if len(at) > ENOUGH else at      # 数万画素あれば足りる。等間隔だと、布や格子の目と重なる
        for n, k in enumerate(KERNELS):
            inside = F[n].reshape(-1, C)[at]
            m = max(_mad(inside), .3)
            m *= float(np.clip(np.quantile(np.abs(inside), .99) / m / 2.576, 1, 1.4))       # 雑音のすそが重い絵では、その分きびしく
            unit.append(m)
            down.append(np.hypot(m, _over(inside, soft[n].ravel()[at], m, float(k.sum())) * soft[n]))
        return unit, down

    unit, down = yardsticks()
    least = None if rules.least is None else float(rules.least)

    def score(n, box=np.s_[:, :]):
        return np.sqrt((F[n][box] ** 2).sum(-1)) / down[n][box]

    best = np.max([score(n) for n in range(len(KERNELS))], 0)
    best[~use] = 0
    hot = float((np.maximum(score(0), score(1)) > K)[use].mean())          # 広い窓は、強い傷のまわりまで広がって見えるので、細かい窓で数える
    base["differs"] = round(hot, 4)
    h, w = use.shape
    taken, numbers, rows, small = np.zeros((h, w), bool), np.zeros((h, w), np.int32), [], 0
    reach = max(k.shape[0] for k in KERNELS) // 2
    if hot > WIDE:
        return {**cannot(f"見える所の {hot:.0%} が違います。別の物か、位置が合っていません", place_matters=True), "_": {"ref": A, "see": see}}
    fresh = True
    while len(rows) + small < MOST:
        y, x = (int(v) for v in np.unravel_index(int(best.argmax()), best.shape))
        top = float(best[y, x])
        if top <= K:
            if fresh:
                break
            clean = use & ~taken
            if clean.sum() < 400:
                break
            unit, down = yardsticks()
            best = np.max([score(n) for n in range(len(KERNELS))], 0)
            best[~use | taken] = 0
            fresh = True
            continue
        fresh = False
        here = [float(score(n, np.s_[y:y + 1, x:x + 1])[0, 0]) for n in range(len(KERNELS))]
        n = int(np.argmax(here))
        peak = F[n][y, x] / KERNELS[n].sum()                  # 窓の重みで割って、差の大きさ（雑音の何倍か）に直す
        # 広がり：山の半分より強く、つながっている所。窓のぼけを減らすため、細かい窓で足りる強さなら細かい窓で見る
        fine = next((j for j in range(len(ROUND)) if np.linalg.norm(peak) / 2 * KERNELS[j].sum() > 2.5 * unit[j]), None)
        fine = n if fine is None or (n < len(ROUND) and fine > n) else fine
        shape = (F[fine] @ peak) / KERNELS[fine].sum()
        lab, _ = ndimage.label((shape > .5 * float(peak @ peak)) & use, np.ones((3, 3)))
        where = lab == lab[y, x] if lab[y, x] else np.zeros((h, w), bool)
        where[y, x] = True
        ys, xs = np.nonzero(where)
        away = np.maximum(1, int(np.ceil(1.5 * (ROUND[n] if n < len(ROUND) else 1.))))
        y0, y1, x0, x1 = max(0, ys.min() - away), min(h, ys.max() + away + 1), max(0, xs.min() - away), min(w, xs.max() + away + 1)
        area = cv2.dilate(where[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * away + 1,) * 2)) > 0
        diff = np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0)
        loud = float(np.abs(diff).max())
        if (least is None or loud >= least) and where.sum() >= rules.least_px:
            rows.append({"where": where, "strength": round(top / K * K, 1), "diff": diff, "at": (y, x)})
        else:
            small += 1
        # この傷の分を、全部の窓から差し引く
        Y0, Y1, X0, X1 = max(0, y0 - reach), min(h, y1 + reach), max(0, x0 - reach), min(w, x1 + reach)
        cut = np.zeros((Y1 - Y0, X1 - X0, C), np.float32)
        cut[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = Z[y0:y1, x0:x1] * area[..., None]
        Z[y0:y1, x0:x1] *= ~area[..., None]
        box = np.s_[Y0:Y1, X0:X1]
        now = np.zeros((Y1 - Y0, X1 - X0), np.float32)
        for j, k in enumerate(KERNELS):
            for c in range(C):
                F[j][Y0:Y1, X0:X1, c] -= _filter(cut[..., c], k)
            now = np.maximum(now, score(j, box))
        taken[y0:y1, x0:x1] |= area
        now[taken[box] | ~use[box]] = 0                       # 取り出した所は、二度数えない
        best[box] = now
    more = float(best.max()) > K
    base["limit"] = _limits(sig, use, unit, K, test)
    out = _places(rows, A, b0, R, sig, see, test, numbers)
    return {"verdict": "違う所がある" if out else "違いは見つからない", **base, "changes": out, "small": small, "more": more, "threshold": round(K, 2),
            "_": {"ref": A, "see": see, "blind": blind, "numbers": numbers, "leave": leave}}


def _limits(sig, use, unit, K, test) -> list:
    """この絵で 9 割見つかるはずの、一番弱い差（値の単位で）。丸い傷・真ん中の雑音の所で。"""
    s = float(np.median(np.sqrt((sig[use] ** 2).mean(-1))))
    out = []
    for d in TELL:
        r = int(np.ceil(d)) + 1
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        disc = np.clip(d / 2 + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
        gain = 0.
        for k, u in zip(KERNELS, unit):
            big = max(k.shape[0], disc.shape[0])
            pad = lambda v: np.pad(v, (big - v.shape[0]) // 2)                       # noqa: E731
            gain = max(gain, float((pad(k) * pad(disc)).sum()) / u)
        row = {"diameter_px": d, "least_difference": float(f"{(K + 1.28) / gain * s:.3g}")}
        if test.spacing:
            row["diameter_mm"] = round(d * float(np.mean(test.spacing)), 3)
        out.append(row)
    return out


def _places(rows, A, B, R, sig, see, test, numbers) -> list:
    """取り出した所を、くっついた物どうしまとめ、種類と大きさを付ける。"""
    h, w = see.shape
    lay = np.zeros((h, w), np.uint8)
    for r in rows:
        lay[r["where"]] = 1
    lab, n = ndimage.label(cv2.dilate(lay, np.ones((3, 3), np.uint8)), np.ones((3, 3)))
    group: dict = {}
    for r in rows:
        group.setdefault(int(lab[r["at"]]), []).append(r)
    out = []
    for g in sorted(group.values(), key=lambda g: -max(r["strength"] for r in g)):
        m = np.any([r["where"] for r in g], 0)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        no = len(out) + 1
        numbers[m] = no
        big = np.s_[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6]
        inside = m[big]
        ring = (cv2.dilate(inside.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & see[big] & (lay[big] == 0)
        lead = max(g, key=lambda r: r["strength"])
        d = lead["diff"]
        kind = "変わった"
        if ring.sum() >= 8:
            s = float(d @ d) + 1e-30
            out_a, out_b = (np.median(v[big][ring], 0) for v in (A, B))
            was, now = (float(((np.median(v[big][inside], 0) - o) @ d) / s) for v, o in ((A, out_a), (B, out_b)))
            if abs(was) < .35 and now > .65:
                kind = "増えた"
            elif abs(now) < .35 and was < -.65:
                kind = "消えた"
        cy, cx = float(ys.mean()), float(xs.mean())
        row = {"no": no, "kind": kind, "at": [round(cx, 1), round(cy, 1)], "box": [x0, y0, x1 - x0, y1 - y0], "px": int(m.sum()), "strength": lead["strength"],
               "difference": round(float(d[0]), 4) if len(d) == 1 else [round(float(v), 4) for v in d]}
        if test.spacing:
            row["mm2"] = round(int(m.sum()) * test.spacing[0] * test.spacing[1], 4)
        out.append(row)
    return _moved(out, A, B, numbers)


def _moved(rows, A, B, numbers) -> list:
    """消えた所と増えた所が、同じ形・同じ強さで一組だけ合えば、動いた。"""
    size = lambda r: np.float64([r["px"], *np.atleast_1d(r["difference"])])                  # noqa: E731
    gone, came = [r for r in rows if r["kind"] == "消えた"], [r for r in rows if r["kind"] == "増えた"]
    fits = {}
    for p in gone:
        for q in came:
            u, v = size(p), size(q)
            if max(u[0], v[0]) < 1.4 * min(u[0], v[0]) and np.linalg.norm(u[1:] + v[1:]) < .25 * np.linalg.norm(v[1:]) \
                    and all(abs(x - y) <= max(2, .25 * max(x, y)) for x, y in zip(p["box"][2:], q["box"][2:])):
                fits.setdefault(p["no"], []).append(q)
    used = [q["no"] for v in fits.values() for q in v]
    for p in gone:
        v = fits.get(p["no"], [])
        if len(v) == 1 and used.count(v[0]["no"]) == 1:
            q = v[0]
            step = [round(q["at"][k] - p["at"][k], 1) for k in (0, 1)]
            p.update(kind="動いた（元の所）", to=q["no"], move=step)
            q.update(kind="動いた（来た所）", came_from=p["no"], move=step)
    return rows
