"""縁のゆれ：同じ物でも、作るたび・撮るたびに、輪郭が 1〜2 px ずつ違う。それを「違い」と数え上げないための見分け。

くっきりした縁が 1 px 動くと、そこの差は物の濃さそのもの（雑音の何十倍）になる。傾き × ずれ の見積もりでは、傾きの外まで動いた分を表せない。
そこで、値の差でなく「相手の縁が w px 以内にあるか」で見る。前から今、今から前の両方で見るので、線が丸ごと消えた・新しい物が出た、は説明できずに残る。

使うのは、ゆれが絵の全体で起きている時だけ。縁の動きが一部だけなら、それは本物の変化（太った・動いた）として扱う。
見分けた所も捨てない：灰色（ふだんの揺れ）で見せ、何 px・何か所かを答えに書く。
"""
from __future__ import annotations

import cv2
import numpy as np

TILE = 32                                   # px：縁がどこでゆれているかを数える升目
SHARP = 8.                                  # 雑音の何倍より高い段差を、くっきりした縁とみなすか
MOVED = 5.                                  # 雑音の何倍より大きい差を、縁が動いた跡とみなすか
HALF = .5                                   # 段差の高さの何割より大きい差を、縁が（0.5 px 以上）動いたとみなすか
SOFT = .15                                  # 段差の高さのこれだけまでの食い違いは、ぼけ方の違いとみなす
SPREAD = .25                                # 縁のある升目のこれだけ以上（4 か所に 1 か所）でゆれていれば「絵の全体」
ROOMS = 4                                   # 絵を縦横この数に分けて、ゆれが散らばっているかを見る
HALL = .5                                   # 縁のある区画の半分以上でゆれていれば「散らばっている」。一つの部品がずれただけなら、その部品のまわりに固まる
FEW = 12                                    # 縁のある升目がこれより少ない絵では、全体かどうかを言えない
REACH = (1., 1.5, 2.)                       # px：説明に使う、縁の動きの大きさ。小さい方から試す
REST = .03                                  # 説明できない升目がこれより少なくなったら、そこで止める


def _disc(w: float) -> np.ndarray:
    r = int(np.ceil(w))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= w * w + .01).astype(np.uint8)


def _told(old, new, sig, w) -> tuple[np.ndarray, np.ndarray]:
    """(縁が w px 以内で動いただけで説明できる画素, そのうち、本当に縁が通り過ぎた画素)"""
    k, bad, edge, far = _disc(w), *(np.zeros(old.shape[:2], bool) for _ in range(3))
    for c in range(old.shape[2]):
        a, b, s = old[..., c], new[..., c], sig[..., c]
        for p, q in ((a, b), (b, a)):
            top, low = cv2.dilate(p, k), cv2.erode(p, k)
            slack = np.maximum(2 * s, SOFT * (top - low))     # 縁のぼけ方の違いは、段差の高さに比例して残る
            bad |= (q - top > slack) | (low - q > slack)
            edge |= top - low > SHARP * s
            far |= np.abs(a - b) > np.maximum(MOVED * s, HALF * (top - low))      # 段差の半分より小さい差は、0.5 px に満たないずれ。それは compare の「縁の重ね残り」が扱う
    return edge & ~bad, edge & ~bad & far


def _tiles(m: np.ndarray, least: int) -> np.ndarray:
    h, w = (v // TILE * TILE for v in m.shape)
    return m[:h, :w].reshape(h // TILE, TILE, w // TILE, TILE).sum((1, 3)) >= least


def _spread(shook, has) -> bool:
    """ゆれが、絵のあちこちに散らばっているか。一か所に固まっているなら、それは部品が元の位置からずれた跡で、灰色にしてはいけない"""
    y, x = (np.arange(n) * ROOMS // n for n in has.shape)
    room = y[:, None] * ROOMS + x[None]
    edge, sway = (np.bincount(room.ravel(), v.ravel(), ROOMS * ROOMS) for v in (has, shook & has))
    return float((sway[edge > 0] > 0).mean()) >= HALL


def find(old: np.ndarray, new: np.ndarray, sig: np.ndarray, use: np.ndarray, two: bool = False) -> dict | None:
    """縁が絵の全体でゆれていれば {"px": 大きさ, "share": 縁のある所のうち、ゆれている割合, "where": 説明できる画素}。そうでなければ None。

    old, new：位置と明るさを合わせた二枚（縦, 横, 色）。sig：画素ごとの、差の雑音。two：白と黒だけの絵"""
    if min(use.shape) < 4 * TILE:
        return None
    old, new, sig = (np.where(use[..., None], v, o).astype(np.float32) for v, o in ((old, 0), (new, 0), (sig, 1)))
    inner = cv2.erode(use.astype(np.uint8), _disc(REACH[-1])) > 0
    tall = np.dstack([cv2.morphologyEx(old[..., c], cv2.MORPH_GRADIENT, _disc(1.)) for c in range(old.shape[2])])      # 縁の段差の高さ
    sharp = use & (tall > SHARP * sig).any(-1)
    has = _tiles(sharp & inner, TILE // 2)
    if has.sum() < FEW:
        return None
    moved = use & (np.abs(new - old) > MOVED * sig).any(-1)
    best = None
    for w in REACH:
        may, shook = (v & use for v in _told(old, new, sig, w))
        # 外すのは、本当に動いた画素と、その隣（ぼけた分）だけ。縁のそばの弱い点は、縁の暗い側と明るい側の間の値なので、「説明できる」だけでは消してしまう。
        # 白と黒だけの絵には、途中の濃さという物が無い（あるのは圧縮と重ね直しのぼけ）ので、説明できる所を全部外す
        told = may if two else may & (cv2.dilate(shook.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        # 縁に接した小さなかけら（ゆれより 1 px 深い角）は、ゆれの続き。縁から離れた小さな点は、そのまま違いとして残す
        n, lab, stats, _ = cv2.connectedComponentsWithStats((moved & ~may).astype(np.uint8), connectivity=8)
        crumb = stats[:, cv2.CC_STAT_AREA] < (w + 1) ** 2
        crumb &= np.bincount(lab.ravel(), (cv2.dilate(sharp.astype(np.uint8), _disc(w)) > 0).ravel(), n) >= stats[:, cv2.CC_STAT_AREA]
        crumb[0] = False
        crumb = crumb[lab]
        told = told | crumb
        sway = _tiles(shook & inner, TILE // 4)
        share = float(sway[has].mean())
        rest = float(_tiles(moved & ~may & ~crumb & inner, 3)[has].mean())
        best = {"px": w, "share": round(share, 3), "rest": round(rest, 3), "where": told}
        wide = _spread(sway, has)
        if rest < REST:
            break
    return best if best["share"] >= SPREAD and wide else None
