"""何枚か続けて撮った、同じ物の絵を、一枚にまとめる。

一枚の写真では雑音に埋もれる弱い変化は、線を下げても、偶然の知らせが増えるだけで見えない（強さが雑音の 3 倍の傷は、余計を一枚に 1 個まで許しても 1〜2 割しか拾えない）。
撮り直しの雑音は毎回別なので、n 枚を重ねて平均すると √n 倍はっきりする。4 枚で 2 倍。
位置と明るさは、一枚目に合わせてから平均する。"""
from __future__ import annotations

import warnings

import numpy as np

from . import base as B0
from .compare import CompareError, Rules
from .normal import _ends_on, _share, onto
from .read import Picture
from .say import phrase


def pile(pictures: list[Picture]) -> Picture:
    """一枚目の場所と明るさにそろえた平均。物が動いたり変わったりしていない、続けて撮った絵だけに使う"""
    first = pictures[0]
    if len(pictures) < 2:
        return first
    if any(p.colours == "色と透け" for p in pictures):
        raise CompareError("透けのある画像は、まだ重ねられません")
    raw = [B0.prepare(p) for p in pictures]
    if len({v.shape for v, _ in raw}) > 1:
        raise CompareError("続けて撮った画像の大きさか、色の持ち方がそろっていません")
    aim, off = raw[0]
    stack, ends = [np.where(off[..., None], np.nan, aim).astype(np.float32)], [np.atleast_3d(first.ends)]
    for k, (v, m) in enumerate(raw[1:], 1):
        got = onto(v, m, aim, off, pictures[k], first, Rules())
        if got is None:
            raise CompareError(phrase("続けて撮った画像の {0} 枚目（{1}）は、1 枚目と位置を合わせられません", k + 1, pictures[k].name))
        stack.append(got[0])
        ends.append(_ends_on(pictures[k], got[1], m, off.shape))
    S = np.stack(stack)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # どの絵でも見えない所
        mean = np.nanmean(S, 0)
    miss = ~np.isfinite(mean).all(-1)
    mean = np.where(miss[..., None], 0, mean)
    ends_at = first.limits if all(p.limits == first.limits for p in pictures) else None
    return Picture(np.float32(mean if mean.shape[2] > 1 else mean[..., 0]), unit=first.unit, spacing=first.spacing, limits=ends_at, missing=miss if miss.any() else None, colours=first.colours, inverted=first.inverted,
                   name=phrase("{0} ほか {1} 枚の平均", first.name, len(raw) - 1), notes=list(first.notes), edges=_share(ends))
