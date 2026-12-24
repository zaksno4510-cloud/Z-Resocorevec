"""振り切れ：一番上・一番下の値に張り付いて、本当の値が分からない所。"""
from __future__ import annotations


import cv2
import numpy as np

from . import align as AL, base as B0
from .read import Picture

def both(ref: Picture, test: Picture, laid, ma, shape) -> tuple[np.ndarray, np.ndarray]:
    """振り切れた所（上の端 1、下の端 -1）：基準の物を、調べる絵の場所に置いた物（画素の間は、あいだの値）と、調べる絵の物"""
    a, b = (np.atleast_3d(p.ends) for p in (ref, test))
    if a.shape[2] != b.shape[2] or not a.any():
        return np.zeros((*shape, b.shape[2]), np.float32), b
    return np.atleast_3d(AL.lay(a.astype(np.float32), np.zeros(ma.shape, bool), laid, shape, cv2.INTER_CUBIC)[0]), b


def solid(m) -> np.ndarray:
    """まとまって振り切れた所（まわり 7 × 7 px の 7 割より多くが振り切れた所と、その縁）。値が端に近い所で、雑音がたまたま端に付いただけの画素は、数えない"""
    core = cv2.blur(m.astype(np.float32), (7, 7)) > .7
    return m & (cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).reshape(m.shape)


def vague(ref: Picture, test: Picture, rules: B0.Rules) -> tuple | None:
    """それぞれの絵の、まとまって振り切れた所とその縁。露出が違うと、縁の見える場所が動く（線の量が 1 割違う鋳物の絵で .2〜.4 px）ので、位置の手がかりにしない。別の物どうし（loose）は、形の違いの方がずっと大きいので、そのまま"""
    if rules.loose or not rules.clip:
        return None
    out = [cv2.dilate(np.uint8(solid(np.abs(np.atleast_3d(p.ends)) > .02).any(-1)), np.ones((7, 7), np.uint8)) > 0 for p in (ref, test)]
    return tuple(out) if any(m.any() for m in out) else None


def blown(ref: Picture, test: Picture, laid, ma, shape) -> np.ndarray:
    """二枚とも同じ端に、まとまって振り切れていて、本当の値がどちらも分からない所（高さ, 幅, 色）。明るさ合わせに入れると、倍が何割も狂う（振り切れた空気は、線の量が変わっても同じ値のまま）"""
    a, b = both(ref, test, laid, ma, shape)
    return solid(((a > .5) & (b > 0)) | ((a < -.5) & (b < 0)))


def bounded(r, a, b) -> np.ndarray:
    """差 r のうち、振り切れだけで説明できる分を 0 に。振り切れた値は「それ以上」「それ以下」としか分からない：
    基準が上に振り切れていれば、今の方が明るいのは当たり前。暗い時だけが違い。今が上に振り切れていれば、明るい時だけが違い。
    まとまって振り切れた所と、その縁だけ。雑音がところどころ端に付いただけの所で片方の向きを消すと、残った向きへ平均がかたより、違いに見える"""
    near = cv2.dilate(solid((np.abs(a) > .5) | (b != 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    r = np.where(near & ((a > .02) | (b < 0)), np.minimum(r, 0), r)
    return np.where(near & ((a < -.02) | (b > 0)), np.maximum(r, 0), r)
