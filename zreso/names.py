"""部品の名前：図面や部品表にある「名前と、あるはずの場所」を、見つけた所に結びつける。

  書き方   CSV（名前, x, y, 幅, 高さ。前の絵か、一枚目の良品の画素。一行目は見出しでもよい）か、同じ並びの一覧
  写し方   シートの番号と同じで、位置合わせを通して今の絵に写す。撮り方がずれても、名前は物に付いて動く
  答え     見つけた所ごとの names（重なる部品。多い順）と、部品ごとの表 parts（見えた割合・乗っている違い）

どの部品にも乗らない所は、names を空にし、一番近い部品と距離を near に書く。見えていない部品は、seen が 0 のまま表に残す（「違い無し」と読ませない）。
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from .base import CompareError
from .say import own, phrase, phrases
from .sheet import on_sheet

HALF = .5


def read(path) -> list:
    """CSV → [(名前, x, y, 幅, 高さ)…]。文字は UTF-8 か、日本語の表計算ソフトの Shift_JIS"""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp932", "replace")
    rows = [(k, r) for k, r in enumerate(csv.reader(io.StringIO(text)), 1) if any(q.strip() for q in r)]
    if rows and len(rows[0][1]) >= 5 and not any(_number(q) for q in rows[0][1][1:5]):
        rows = rows[1:]                                       # 見出し
    return check([r for _, r in rows], [k for k, _ in rows])


def _number(q) -> bool:
    try:
        return bool(np.isfinite(float(q)))
    except (TypeError, ValueError):
        return False


def check(rows, lines=None) -> list:
    """並びを確かめる。おかしい行は、何行目かを言って断る（黙って飛ばすと、その部品だけ見ていない事に気づけない）"""
    out, had = [], set()
    for k, r in zip(lines or range(1, len(rows) + 1), rows):
        r = list(r)
        name = str(r[0]).strip() if r else ""
        if len(r) < 5 or not name or not all(_number(q) for q in r[1:5]) or min(float(r[3]), float(r[4])) <= 0:
            raise CompareError(phrase("部品の名前の {0} 行目が読めません。「名前,x,y,幅,高さ」の形で書いてください", k))
        if name in had:
            raise CompareError(phrase("部品の名前が二度あります：{0}", name))
        had.add(name)
        out.append((own(name), *(float(q) for q in r[1:5])))
    if not out:
        raise CompareError("部品の名前が、一つもありません")
    return out


def add(got: dict, rows: list) -> None:
    """compare・past などの答えに、名前を足す：parts（表）と、違いごとの names・near"""
    x = got["_"]
    if x.get("marks") is None:
        return
    k, marks, see = x.get("scale", 1.), x["marks"], x["see"]
    X, Y = on_sheet(x["laid"], x.get("small", x)["marks"].shape, k, marks.shape)
    spots = np.flatnonzero(marks)
    mx, my, no = X.ravel()[spots], Y.ravel()[spots], marks.ravel()[spots]
    many = int(marks.max(initial=0)) + 1
    whole, sure = np.bincount(no, minlength=many), len(got["changes"])
    held: dict = {}
    sx, sy = max(X.shape[1] - 1, 1), max(X.shape[0] - 1, 1)
    each = abs(float((X[0, -1] - X[0, 0]) * (Y[-1, 0] - Y[0, 0]) - (X[-1, 0] - X[0, 0]) * (Y[0, -1] - Y[0, 0]))) / (sx * sy)      # 今の絵の 1 画素が、前の絵の何画素分か
    got["parts"] = []
    for name, x0, y0, w, h in rows:
        box = (X >= x0) & (X < x0 + w) & (Y >= y0) & (Y < y0 + h)
        px = np.bincount(no[(mx >= x0) & (mx < x0 + w) & (my >= y0) & (my < y0 + h)], minlength=many)
        on = [int(q) for q in np.argsort(-px, kind="stable") if px[q]]
        for q in on:
            held.setdefault(q, []).append({"name": name, "of_it": round(float(px[q] / whole[q]), 3), "of_part": round(min(1., float(px[q]) * each / (w * h)), 3)})
        got["parts"].append({"name": name, "box": [x0, y0, w, h], "seen": round(min(1., float(see[box].sum()) * each / (w * h)), 3), "changes": [q for q in on if q <= sure], "maybe": [q for q in on if q > sure]})
    for c in got["changes"] + got["maybe"]:
        c["names"] = sorted(held.get(c["no"], []), key=lambda q: (-q["of_it"], -q["of_part"]))
        at = no == c["no"]
        if not c["names"] and at.any():
            far = [float(np.hypot(np.maximum(np.maximum(x0 - mx[at], mx[at] - x0 - w), 0), np.maximum(np.maximum(y0 - my[at], my[at] - y0 - h), 0)).min()) for _, x0, y0, w, h in rows]
            i = int(np.argmin(far))
            c["near"] = {"name": rows[i][0], "px": round(far[i], 1)}
    dark = [q["name"] for q in got["parts"] if q["seen"] < HALF]
    if dark:
        got["notes"].append(phrase("半分以上が見えていない部品：{0}。違いが無いとは言えない", phrases("・", dark[:12]) + ("…" if len(dark) > 12 else "")))
