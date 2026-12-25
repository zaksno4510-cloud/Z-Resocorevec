"""見本：自作の、金属の板の画像二枚と、部品の名前の表。初めての人が、手元に画像が無くても、動きを確かめられる。

二枚目では、R3 がずれ、R4 が無く、ひびが一本と、小さな点が一つ増えている。地の模様は二枚とも同じで、ノイズだけが違う。
"""
from __future__ import annotations

import cv2
import numpy as np

HIGH, WIDE = 520, 760
PARTS = [(f"R{k + 1}", 182 + 110 * k, 213, 66, 94) for k in range(4)]


def names() -> str:
    """部品の名前の表（CSV）"""
    return "\n".join(["name,x,y,width,height", *(",".join(map(str, p)) for p in PARTS)]) + "\n"


def picture(now: bool = False, noise: int | None = None, seed: int = 3) -> np.ndarray:
    """0〜255 の色の画像（青・緑・赤の順）。noise：ノイズの番号。同じ物を何枚も撮った時のように、ノイズだけを替えられる"""
    r = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(r.normal(0, 1, (HIGH, WIDE)).astype(np.float32), (0, 0), sigmaX=14, sigmaY=.6)
    v = np.full((HIGH, WIDE, 3), (150, 156, 160), np.float32) + (grain / grain.std() * 4)[..., None]
    v = np.ascontiguousarray(np.uint8(np.clip(v, 0, 255)))
    cv2.rectangle(v, (0, 0), (WIDE, HIGH), (120, 125, 128), 16)
    for at in ((90, 90), (670, 90), (90, 430), (670, 430), (380, 90), (380, 430)):
        cv2.circle(v, at, 30, (176, 182, 186), -1)
        cv2.circle(v, at, 20, (38, 40, 42), -1)
    for k, (name, x, y, w, h) in enumerate(PARTS):
        if now and k == 3:
            continue
        x, y = (x + 10, y + 7) if not (now and k == 2) else (x + 19, y)
        a, b = (x - 9, y - 6), (x + w - 11, y + h - 8)
        cv2.rectangle(v, a, b, (70, 96, 88), -1)
        cv2.rectangle(v, a, b, (205, 208, 210), 2)
        cv2.putText(v, name, (x + 5, y + 48), cv2.FONT_HERSHEY_SIMPLEX, .8, (225, 228, 230), 2, cv2.LINE_AA)
    if now:
        crack = np.float32([[150, 380], [182, 362], [206, 368], [238, 344], [270, 350], [292, 334]])
        cv2.polylines(v, [np.int32(crack * 16)], False, (52, 50, 48), 3, cv2.LINE_AA, 4)
        cv2.circle(v, (560, 372), 6, (186, 190, 192), -1, cv2.LINE_AA)
    v = cv2.GaussianBlur(np.float32(v), (0, 0), .9) + np.random.default_rng(seed + 1 + now if noise is None else noise).normal(0, 2.2, v.shape)
    return np.uint8(np.clip(np.rint(v), 0, 255))
