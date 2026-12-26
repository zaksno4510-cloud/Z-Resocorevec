"""何枚か続けて撮った、同じ物の絵を、一枚にまとめる。

一枚の写真では雑音に埋もれる弱い変化は、線を下げても、偶然の知らせが増えるだけで見えない（強さが雑音の 3 倍の傷は、余計を一枚に 1 個まで許しても 1〜2 割しか拾えない）。
撮り直しの雑音は毎回別なので、n 枚を重ねて平均すると √n 倍はっきりする。4 枚で 2 倍。
位置と明るさは、一枚目に合わせてから平均する。
一枚だけに写り込んだ物（横切った虫・手・反射）は、平均に入れると、薄い「変化」になって残る。そこだけ、その一枚を使わない。ただし、その時だけ出た本当の変化かもしれないので、どこを外したかを必ず言う。"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from . import base as B0
from .compare import CompareError, Rules
from .normal import _ends_on, _share, onto
from .read import Picture
from .say import phrase

STRAY, EDGE = 7., .25    # 写り込みとみなす食い違い：一枚の雑音（1 px ならした後）の何倍か ＋ まわりの明暗の幅の何割か（縁では、わずかなずれでも食い違う）


def _around(v: np.ndarray, n: int = 16) -> np.ndarray:
    """場所ごとの、ふつうの大きさ。まわり 3×3 区画の真ん中の値なので、写り込みに引っ張られない。明るい所ほど雑音の大きい写真のためで、絵ぜんたいの値の 3 倍まで"""
    h, w = v.shape
    whole, rows, cols = float(np.median(v)), max(h // n, 1), max(w // n, 1)
    part = np.float32([[np.median(q) for q in np.array_split(r, cols, 1)] for r in np.array_split(v, rows)])
    part = np.pad(part, 1, mode="edge")
    part = np.median(np.lib.stride_tricks.sliding_window_view(part, (3, 3)), (2, 3)).astype(np.float32)
    return np.clip(cv2.resize(part, (w, h), interpolation=cv2.INTER_LINEAR), whole, 3 * whole)


def _stray(S: np.ndarray) -> np.ndarray:
    """(枚, h, w)：ほかの写真と食い違う所。考え方の元：Zrebytescale（同じ作者、Apache-2.0）の stack.py。そこで重ねた絵と比べる所を、真ん中の値と比べる形にした"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mid = np.nan_to_num(np.nanmedian(S, 0))
    soft, one = lambda q, s: cv2.GaussianBlur(q, (0, 0), s).reshape(q.shape), np.ones((3, 3), np.uint8)                       # noqa: E731
    still = soft(mid, 1.)
    span = np.dstack([cv2.dilate(still[..., c], one) - cv2.erode(still[..., c], one) for c in range(still.shape[2])])
    off = np.stack([np.abs(soft(np.nan_to_num(v - mid), 1.)) for v in S])
    noise = 1.4826 * np.stack([_around(off[..., c].mean(0)) for c in range(off.shape[3])], 2)
    bad = [cv2.morphologyEx(np.uint8(b), cv2.MORPH_OPEN, one) for b in (off > STRAY * noise + EDGE * span + 1e-9).any(-1)]
    return np.stack([cv2.dilate(b, np.ones((9, 9), np.uint8)) for b in bad]) > 0


def _spots(bad: np.ndarray) -> tuple[int, str]:
    """(何か所, 場所の言葉)"""
    at = cv2.connectedComponentsWithStats(np.uint8(bad), connectivity=8)
    big = 1 + np.argsort(-at[2][1:, cv2.CC_STAT_AREA], kind="stable")
    return len(big), " / ".join(f"({at[3][k][0]:.0f}, {at[3][k][1]:.0f})" for k in big[:5]) + (" …" if len(big) > 5 else "")


def _set_aside(S: np.ndarray) -> tuple[np.ndarray, list]:
    """一枚だけに写っている所を NaN にした写真の束と、人に言う事"""
    bad = _stray(S)
    many, notes = bad.sum(0), []
    _, part = cv2.connectedComponents(np.uint8(many > 0), connectivity=8)
    split = np.isin(part, part[many > 1]) if len(S) > 2 else many > 0                                    # つながった所は、ひとまとまりで決める。二枚では、どちらがいつもの姿か決められない
    alone = bad & ~split
    for k in np.flatnonzero(alone.any((1, 2))):
        notes.append(phrase("続けて撮った画像の {0} 枚目だけ、ほかの写真と違う所が {1} か所ある（位置 {2}）。写り込みとみて、そこは平均に入れていない。その時だけ出た変化かもしれない時は、{0} 枚目だけでも検査する", int(k) + 1, *_spots(alone[k])))
    if split.any():
        notes.append(phrase("続けて撮った画像どうしが食い違う所が {0} か所ある（位置 {1}）。どれがいつもの姿か決められないので、平均のまま", *_spots(split)))
    return np.where(alone[..., None], np.nan, S), notes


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
    S, aside = _set_aside(np.stack(stack))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # どの絵でも見えない所
        mean = np.nanmean(S, 0)
    miss = ~np.isfinite(mean).all(-1)
    mean = np.where(miss[..., None], 0, mean)
    ends_at = first.limits if all(p.limits == first.limits for p in pictures) else None
    return Picture(np.float32(mean if mean.shape[2] > 1 else mean[..., 0]), unit=first.unit, spacing=first.spacing, limits=ends_at, missing=miss if miss.any() else None, colours=first.colours, inverted=first.inverted,
                   name=phrase("{0} ほか {1} 枚の平均", first.name, len(raw) - 1), notes=[*first.notes, *aside], edges=_share(ends))
