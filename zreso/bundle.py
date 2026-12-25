"""同じ所の違いをまとめる：一つの変化が、枠・本体・文字のように何行にも分かれて出た時、一か所として見せるための番号。行は消さない。

まとめるのは、根拠がある時だけ：動いた物の元と先・同じ部品（使う人が付けた名前）の中・ほかの違いにすっぽり入っている・包んだ形がほとんど同じ（ずれた部品の、元の枠と今の枠など）・合わせて一つの輪を作っている。近いだけの物は、別の傷かもしれないので分けておく。
"""
from __future__ import annotations

import cv2
import numpy as np

from .base import BROAD

INSIDE = .8                                # 違いの画素のこの割合より多くが、ほかの違いに包まれている・同じ部品の上にある時は、同じ所とみなす
MOSTLY = .6                                # 包んだ形どうしが、この割合より多く重なっていれば、同じ物の枠どうし
ALIKE = .5                                 # 包んだ形どうしの広さの比。これより違う物どうしは、枠どうしとはみなさない
FULL = .3                                  # 包む側は、包んだ広さのこの割合より多くが塗られているか、同じ向きに動いた物・消えた物の枠。長いひびの曲がり角に入っただけの別の傷を、まとめないため
SHARE = .15                                # 何件かで一つの輪を作る時、輪の内側の縁のこの割合より多くを受け持つ物だけを、輪の一部とみなす。端が触れただけの別の傷を、まとめないため
HOLE = 64                                  # px：これより小さい輪は、調べない
ORDER = ("clear", "place", "split", "faint")


def _hull(marks, no, box):
    """違い一つを包んだ形（その囲みの中だけ）と、塗られている割合"""
    x, y, w, h = box
    at = np.uint8(marks[y:y + h, x:x + w] == no)
    if not at.any():
        return None, 0.
    hull = cv2.fillConvexPoly(np.zeros_like(at), cv2.convexHull(cv2.findNonZero(at)), 1)
    return hull > 0, float(at.sum() / hull.sum())


def _shared(a, at, b, bt) -> bool:
    """包んだ形 a と b が、同じくらいの広さで、ほとんど重なるか"""
    x, y = max(at[0], bt[0]), max(at[1], bt[1])
    w, h = min(at[0] + at[2], bt[0] + bt[2]) - x, min(at[1] + at[3], bt[1] + bt[3]) - y
    small, large = sorted((int(a.sum()), int(b.sum())))
    if w <= 0 or h <= 0 or small < ALIKE * large:
        return False
    cut = lambda m, box: m[y - box[1]:y - box[1] + h, x - box[0]:x - box[0] + w]                # noqa: E731
    return int((cut(a, at) & cut(b, bt)).sum()) > MOSTLY * small


def _rings(marks, no, box) -> bool:
    """まん中を囲む輪か（消えた部品の枠など）。線が少し切れていてもよい"""
    x, y, w, h = box
    at = cv2.dilate(np.pad(np.uint8(marks[y:y + h, x:x + w] == no), 3), np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - at, connectivity=4)
    return any(stats[k, cv2.CC_STAT_AREA] > .5 * w * h for k in range(1, n) if k != lab[0, 0])


def _loops(marks) -> list:
    """何件かの違いが合わさって囲んでいる輪（ずれた部品の枠は、左下と右上の二つに割れて出る）：[(輪を作る番号, 輪の中に入っている番号)]"""
    k = np.ones((5, 5), np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - cv2.dilate(np.pad(np.uint8(marks > 0), 3), k), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if i == lab[0, 0] or area < HOLE or area < .5 * w * h or w * h > BROAD * marks.size:
            continue
        cut = np.s_[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
        hole = np.uint8(lab[cut] == i)
        full = cv2.drawContours(np.zeros_like(hole), cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
        own = np.pad(marks, 3)[cut]
        rim = own[(cv2.dilate(full, k, iterations=2) > full) & (own > 0)]
        many, counts = np.unique(rim, return_counts=True)
        within = own[cv2.fillConvexPoly(np.zeros_like(hole), cv2.convexHull(cv2.findNonZero(full)), 1) > 0]      # 縁に近い文字は、縁とつながって見える。包んだ形で見る
        inside = [int(q) for q in np.unique(within) if q and (within == q).sum() > INSIDE * (marks == q).sum()]
        out.append(([int(q) for q, c in zip(many, counts) if c > SHARE * rim.size and q not in inside], inside))
    return out


def add(got: dict, sorts: dict | None = None) -> list:
    """答えに bundles を足す：[{no, rows, lead, sort}]。強い順の、一つ目の行の順。lead：代表の行（一番広い物）。違いの行には bundle（その番号）が付く"""
    rows, marks = got.get("changes", []), got.get("_", {}).get("marks")
    up = {c["no"]: c["no"] for c in rows}

    def top(n):
        while up[n] != n:
            n = up[n]
        return n

    def tie(a, b):
        a, b = sorted((top(a), top(b)))
        up[b] = a
    for c in rows:
        mate = c.get("to", c.get("came_from"))
        if mate in up:
            tie(c["no"], mate)
    part: dict = {}
    for c in rows:
        q = (c.get("names") or [{}])[0]
        if q.get("of_it", 0) > INSIDE:
            tie(part.setdefault(q["name"], c["no"]), c["no"])
    if marks is not None and marks.ndim == 2:
        boxes = {c["no"]: cv2.boundingRect(np.uint8(marks == c["no"])) for c in rows}
        hulls = {no: _hull(marks, no, box)[0] for no, box in boxes.items() if box[2]}
        twins = set()
        for i, a in enumerate(hulls):
            for b in list(hulls)[i + 1:]:
                if _shared(hulls[a], boxes[a], hulls[b], boxes[b]):
                    tie(a, b)
                    twins |= {a, b}
        for ring, inside in _loops(marks):
            for q in (ring[1:] + inside) if ring else ():
                if ring[0] in up and q in up:
                    tie(ring[0], q)
        for c in rows:
            x, y, w, h = box = boxes[c["no"]]
            hull, full = _hull(marks, c["no"], box) if w and h and w * h < BROAD * marks.size else (None, 0.)
            if hull is None or not (full > FULL or c["no"] in twins or "to" in c or "came_from" in c or _rings(marks, c["no"], box)):
                continue
            here = marks[y:y + h, x:x + w]
            for q in rows:
                a, b, m, n = boxes[q["no"]]
                if q is c or not m or a >= x + w or b >= y + h or x >= a + m or y >= b + n:
                    continue
                if (hull & (here == q["no"])).sum() > INSIDE * (marks[b:b + n, a:a + m] == q["no"]).sum():
                    tie(c["no"], q["no"])
    kind = {no: k for k, many in (sorts or {}).items() for no in many}
    held: dict = {}
    for c in rows:
        held.setdefault(top(c["no"]), []).append(c)
    got["bundles"] = []
    for no, many in enumerate(held.values(), 1):
        for c in many:
            c["bundle"] = no
        moved = any("to" in c or "came_from" in c for c in many)
        got["bundles"].append({"no": no, "rows": [c["no"] for c in many], "lead": max(many, key=lambda c: c.get("px", 0))["no"], "sort": "place" if moved else min((kind.get(c["no"], "split") for c in many), key=ORDER.index)})
    return got["bundles"]
