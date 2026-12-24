"""群のシート：絵の全部の画素を、必ずどれかの群に入れる。

  細かい群   色の変わり目を境に、すき間なく分ける
  大きい群   隣どうしで色の近い群を、近い順につなぐ（段が上がるほど大きい。細かい群は、必ず一つの大きい群の中にある）
  層         離れていて繋がっていない群も、色が同じなら同じ層（白い印刷どうし、はんだどうし）
どの群にも入らない画素は無いので、「調べていない画素」が黙って残る事は無い。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

SEED = 1.0                   # px：この位のぼかしで、変わり目を見る
SNAP = 1                     # 縁の画素を、すぐ隣の平らな色へ寄せる回数
STEPS = (4., 8., 16.)        # 隣の群とつなぐ、色の近さ（CIELAB の ΔE）。段ごと
LEAST = 6                    # px：これより小さい群は、一番近い色の隣に入れる
BANDS = 14                   # 白黒の絵の、濃さの段の数
LAYER = 10.                  # 離れた群を、同じ層とみなす色の近さ


def _space(v) -> np.ndarray:
    """色 → 人の目にそった色の空間（CIELAB）。白黒は、明るさだけの色として"""
    v = np.float32(v)
    if v.ndim == 2:
        lo, hi = np.quantile(v, (.001, .999))
        v = np.repeat(np.float32((v - lo) / (hi - lo + 1e-9) * 255)[..., None], 3, 2)
    return cv2.cvtColor(np.clip(v[..., :3] / 255, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def split(v: np.ndarray, use: np.ndarray | None = None) -> dict:
    """v：(高さ, 幅, 3) の色。戻り値：levels＝段ごとの番号の絵（1 から。0 は使わない画素だけ）、layer＝一番大きい段の群 → 層の番号"""
    L = _space(v)
    s = np.dstack([cv2.GaussianBlur(np.float32(L[..., c]), (0, 0), SEED) for c in range(3)])
    g = np.sqrt(sum(ndimage.sobel(s[..., c], 0) ** 2 + ndimage.sobel(s[..., c], 1) ** 2 for c in range(3)))
    for _ in range(SNAP):
        s, g = _snap(s, g)
    low = ndimage.minimum_filter(g, 3) == g
    seeds = ndimage.label(low, np.ones((3, 3)))[0]
    deep = np.uint8(np.clip(g / (np.quantile(g, .995) + 1e-9) * 255, 0, 255))
    lab = ndimage.watershed_ift(deep, seeds.astype(np.int32))
    lab = np.unique(lab, return_inverse=True)[1].reshape(lab.shape)
    levels = []
    for step in STEPS:
        lab = _join(lab, s, step)
        levels.append(np.int32(lab + 1) if use is None else np.where(use, lab + 1, 0).astype(np.int32))
    return {"levels": levels, "layer": _layers(levels[-1], s), "lab": s}


def _snap(s, g):
    """縁の画素は、両側の混ざった色になる。まわり 3×3 で一番平らな所の色に寄せ、どちらかの側に決める"""
    h, w = g.shape
    y, x = np.mgrid[:h, :w]
    best, by, bx = g.copy(), y.copy(), x.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
            k = g[yy, xx] < best
            best[k], by[k], bx[k] = g[yy, xx][k], yy[k], xx[k]
    return s[by, bx], best


def _means(lab, s):
    n = lab.max() + 1
    px = np.bincount(lab.ravel(), minlength=n)
    return px, np.stack([np.bincount(lab.ravel(), s[..., c].ravel(), n) for c in range(3)], 1) / np.maximum(px, 1)[:, None]


def _join(lab, s, step):
    """隣どうしで、お互いに一番近く、色の差が step より小さい群をつなぐ。つなぐ物が無くなるまで"""
    for _ in range(40):
        px, mean = _means(lab, s)
        a = np.concatenate([lab[:, :-1].ravel(), lab[:-1].ravel()])
        b = np.concatenate([lab[:, 1:].ravel(), lab[1:].ravel()])
        k = a != b
        lo, hi = np.minimum(a[k], b[k]), np.maximum(a[k], b[k])
        pair = np.unique(lo.astype(np.int64) * len(px) + hi)
        lo, hi = pair // len(px), pair % len(px)
        if not len(lo):
            break
        far = np.linalg.norm(mean[lo] - mean[hi], axis=1)
        tiny = (px[lo] < LEAST) | (px[hi] < LEAST)
        far = np.where(tiny, far * 1e-3, far)
        best = np.full(len(px), np.inf)
        np.minimum.at(best, lo, far)
        np.minimum.at(best, hi, far)
        go = (far <= best[lo]) & (far <= best[hi]) & (far < step)
        if not go.any():
            break
        n, to = connected_components(sparse.coo_matrix((np.ones(go.sum()), (lo[go], hi[go])), (len(px),) * 2), directed=False)
        lab = to[lab]
    return lab


def _layers(lab, s) -> np.ndarray:
    """離れた群を、色で層にまとめる。広い群から順に、近い層が無ければ新しい層を作る"""
    px, mean = _means(lab, s)
    out, heads = np.zeros(len(px), np.int32), []
    for k in np.argsort(-px):
        if k == 0 or not px[k]:
            continue
        d = [float(np.linalg.norm(mean[k] - m)) for m in heads]
        if d and min(d) < LAYER:
            out[k] = int(np.argmin(d)) + 1
        else:
            heads.append(mean[k])
            out[k] = len(heads)
    return out


def shared(gots: list[dict]) -> list[np.ndarray]:
    """何枚かの絵で、層の番号をそろえる（色の近い群は、どの絵でも同じ層）。戻り値：絵ごとの、画素 → 層の番号"""
    each = [_means(g["levels"][-1], g["lab"]) for g in gots]
    every = sorted(((int(px[k]), i, k) for i, (px, _) in enumerate(each) for k in range(1, len(px)) if px[k]), reverse=True)
    heads, to = [], [np.zeros(len(px), np.int32) for px, _ in each]
    for _, i, k in every:                                     # 広い群から順に、近い層に入れる。無ければ新しい層
        m = each[i][1][k]
        d = np.linalg.norm(np.asarray(heads) - m, axis=1) if heads else np.array([np.inf])
        if d.min() >= LAYER:
            heads.append(m)
            to[i][k] = len(heads)
        else:
            to[i][k] = int(d.argmin()) + 1
    return [t[g["levels"][-1]] for t, g in zip(to, gots)]


def tones(n: int) -> np.ndarray:
    """n 個の、できるだけ離れた色（RGB）。前の色のどれからも一番遠い色を、順に選ぶ"""
    q = np.stack(np.meshgrid(*[np.linspace(40, 255, 9)] * 3, indexing="ij"), -1).reshape(1, -1, 3).astype(np.float32) / 255
    L = cv2.cvtColor(q, cv2.COLOR_RGB2LAB)[0]
    live = np.hypot(L[:, 1], L[:, 2]) > 35                    # くすんだ色は、見分けにくい
    q, L = q[0][live], L[live]
    pick, far = [int(np.argmax(L[:, 2] * -1))], np.full(len(L), np.inf)
    while len(pick) < min(n, len(L)):
        far = np.minimum(far, np.linalg.norm(L - L[pick[-1]], axis=1))
        pick.append(int(far.argmax()))
    return np.uint8(q[[pick[k % len(pick)] for k in range(n)]] * 255)


def paint(layers: list[np.ndarray]) -> list[np.ndarray]:
    """同じ群は同じ色、違う群は別の色（RGB）。離れていても同じ質の群は同じ色で、どの絵でも同じ割り当て"""
    colour = np.vstack([[[70, 70, 70]], tones(max(int(m.max()) for m in layers))]).astype(np.uint8)
    out = []
    for m in layers:
        out.append(colour[m])
    return out


def bands(v: np.ndarray, use: np.ndarray | None = None, by: np.ndarray | None = None) -> np.ndarray:
    """白黒の絵：濃さを BANDS 段に分けた番号（1 から）。よく使う濃さほど細かく分ける。小さく濃さの違う所は、まわりの縞の流れを乱す島に見える。
    by：段の境を決める値（何枚かで同じ境にする時）"""
    s = _soft(v)
    q = np.sort(s[::3, ::3], None) if by is None else np.sort(by, None)
    lo, hi = q[int(.002 * (len(q) - 1))], q[int(.998 * (len(q) - 1))]
    even = np.clip((s - lo) / (hi - lo + 1e-9), 0, 1)
    often = np.interp(s, q, np.linspace(0, 1, len(q)))
    out = np.clip((.5 * even + .5 * often) * BANDS, 0, BANDS - 1).astype(np.int32) + 1
    return out if use is None else np.where(use, out, 0)


def _soft(v):
    return cv2.GaussianBlur(np.float32(v), (0, 0), 1.5)


def view(pictures: list[np.ndarray], uses: list | None = None) -> list[np.ndarray]:
    """絵（前・今…）→ 同じ群を同じ色に塗った絵。色の割り当ては、どの絵でも同じ。使わない画素だけが灰色"""
    uses = uses or [None] * len(pictures)
    if pictures[0].ndim == 2:
        pictures = [np.float32(p) for p in pictures]
        mid = [np.percentile(p[u] if u is not None and u.any() else p, (25, 50, 75)) for p, u in zip(pictures, uses)]
        a, b, c = mid[-1]                                     # 明るさと強さの違い（別の人・線の量）は、最後の絵（今）にそろえてから、同じ段に分ける
        pictures = [(p - m[1]) * ((c - a) / max(m[2] - m[0], 1e-9)) + b if c > a else p for p, m in zip(pictures, mid)]
        by = np.concatenate([_soft(p)[::3, ::3][(u if u is not None else np.ones(p.shape, bool))[::3, ::3]] for p, u in zip(pictures, uses)])
        return paint([bands(p, u, by if len(by) else None) for p, u in zip(pictures, uses)])
    top = max(float(p.max()) for p in pictures)
    if top > 300:                                             # 8 bit より細かい色
        pictures = [p * (255 / top) for p in pictures]
    return paint(shared([split(p, u) for p, u in zip(pictures, uses)]))
