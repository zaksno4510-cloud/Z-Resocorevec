"""小さな道具：ぼかす・ふくらませる・なだらかな網・外れに引っぱられない重み。どの部品からも使う。"""
from __future__ import annotations

import cv2
import numpy as np


def soft(v, s: float = 1.) -> np.ndarray:
    return cv2.GaussianBlur(np.float32(v), (0, 0), s)


def disc(r) -> np.ndarray:
    """半径 r 画素の丸（端数は切り上げ）"""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(r)) + 1,) * 2)


def grow(m, r) -> np.ndarray:
    """はい・いいえの地図を、丸く r 画素ふくらませる"""
    return cv2.dilate(np.uint8(m), disc(r)) > 0


def tukey(e, s: float) -> np.ndarray:
    """重み 0〜1：散らばり s の 4.7 倍より外れた物は、まったく数えない"""
    return np.where(np.abs(e) < 4.7 * s, (1 - (e / (4.7 * s)) ** 2) ** 2, 0)


def knots(x, far: float, n: int) -> np.ndarray:
    """なだらかな山（3 次の B スプライン）を 0〜n−1 に far おきに並べた基底の、場所 x での高さ（場所, 節）"""
    q = np.abs(x / far - (np.arange(int(np.ceil((n - 1) / far)) + 3)[:, None] - 1))
    return np.where(q < 1, 2 / 3 - q * q + q ** 3 / 2, np.where(q < 2, (2 - q) ** 3 / 6, 0)).T


def curl(ny: int, nx: int) -> np.ndarray:
    """節の網（ny × nx）の曲がり：となりどうしの二階の差。(curl @ 節の値)² の合計が、曲がりの大きさ"""
    step = lambda k, n: np.diff(np.eye(k), n, axis=0)                                                 # noqa: E731
    return np.concatenate([np.kron(np.eye(ny), step(nx, 2)), np.kron(step(ny, 2), np.eye(nx)), np.sqrt(2) * np.kron(step(ny, 1), step(nx, 1))])
