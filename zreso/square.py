"""前の絵や良品の台帳を、撮った向き・遠さの違う今の絵の見え方へ、先に合わせる。

自動の位置合わせが外れる絵のために、人が同じ四つの点を両方の絵で選ぶ道（比べる時は start、置き直した絵が要る時は by_points）と、
動き・階層・間隔のように、自分では斜めを直さない測り方のために、自動で斜めだけを直す道（by_itself）。
斜めを直すと、物が一方向に伸びた・広く傾いた変化も一緒に消える。だから黙って直さず、頼まれた時だけ直し、直した事を答えに書く。"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import align as AL, base as B0, ends as EN, tilt as TL
from .base import CompareError, Rules
from .read import Picture, shrink
from .say import phrase

NEAR = .03               # 選んだ四つの点から、絵の長い辺のこの割合より遠くへ動いた答えは使わない（人が示した場所を、自動が取り違えない）
FLAT = .02               # 四つの点が作る形の広さが、絵のこれより狭いと、少しの選び間違いが絵の端で大きくなる


def _put(ref: Picture, test: Picture, laid: AL.Laid, note: str) -> Picture:
    """前の絵を、laid で今の絵の場所へ置いた絵"""
    v, miss = B0.prepare(ref)
    size = test.stored.shape[:2]
    if "色と透け" in (ref.colours, test.colours):               # 透けは読む時に色へ掛けてあり、もう一度読むと二重に掛かる
        raise CompareError("四つの点は、色と透けのある画像には使えません。透けを外した画像で比べてください")
    on, gone = AL.lay(v, miss, laid, size)
    if (~gone).sum() < 400:
        raise CompareError("重なる所が、ほとんどありません")
    on = np.where(gone[..., None], 0, on.reshape(*size, -1)).astype(np.float32)
    ends = AL.lay(np.atleast_3d(ref.ends).astype(np.float32), np.zeros(miss.shape, bool), laid, size, cv2.INTER_LINEAR)[0].reshape(on.shape)
    return replace(ref, stored=on if on.shape[2] > 1 else on[..., 0], slope=1., intercept=0., limits=None, spacing=test.spacing, missing=gone, edges=ends, notes=[*ref.notes, note])


def by_points(ref: Picture, test: Picture, old, now) -> Picture:
    """old・now：同じ四つの物の角などの、前の絵での場所と、今の絵での場所（(右, 下) を同じ順に四つ）"""
    if ref.goods is not None or ref.count > 1:
        raise CompareError("良品データは、置き直せません")
    return _put(ref, test, _given(old, now, ref.stored.shape[:2], test.stored.shape[:2]), "前の画像を、選んだ四つの点で、今の画像の見え方へ置き直してから比べた")


def start(ref: Picture, test: Picture, old, now, rules: Rules | None = None) -> tuple[Picture, AL.Laid]:
    """四つの点から始めて、自動の合わせで詰めた重ね方：(注意を書き足した基準, compare の laid に渡す物)。基準の絵は置き直さない（ぼけず、台帳が持つ一枚ずつの良品の違いも、そのまま使える）。
    old は、前の絵での場所。台帳なら、登録した時の一枚目の良品での場所。どちらも、縮める前の絵の画素で"""
    rules, k = rules or Rules(), ref.ratio if test.ratio == 1 else 1.
    small = shrink(test, k) if k != 1 else test
    size, whole = small.stored.shape[:2], ref.stored.shape[:2]
    old, now = ((np.float32(v) + .5) * k - .5 for v in (old, now))
    laid = replace(_given(old, now, whole, size), vague=EN.vague(ref, small, rules))
    (a, ma), (b, mb) = B0.prepare(ref), B0.prepare(small)
    if a.shape[2] != b.shape[2]:
        raise CompareError("色の持ち方（灰・色・透け）が違います")
    if rules.tilt and not ref.loose:                          # 形の違う物どうしは、斜めの合わせで詰めない（compare と同じ）
        fine = TL.tilt(a, b, ma, mb, laid)
        q, p = (cv2.perspectiveTransform(now[None], TL._full(v.M))[0] for v in (fine, laid))
        laid = fine if np.hypot(*(q - p).T).max() < NEAR * max(whole) else laid
    return replace(ref, notes=[*ref.notes, "選んだ四つの点から、重ね方を決めた"]), laid


def _given(old, now, whole, size) -> AL.Laid:
    """四つの点の対応から決まる重ね方。使えない選び方なら CompareError。whole・size は、前の絵と今の絵の (高さ, 幅)"""
    p, q = np.float32(old), np.float32(now)
    if p.shape != (4, 2) or q.shape != (4, 2) or not np.isfinite([p, q]).all():
        raise CompareError("四つの点は、前の画像と今の画像で、四つずつ要ります")
    for name, at, (h, w) in (("前の画像", p, whole), ("今の画像", q, size)):
        if (at < -.5).any() or (at > np.float32([w, h]) - .5).any():
            raise CompareError(phrase("{0}の点が、画像の外にあります", name))
        hull = cv2.convexHull(at)
        if len(hull) < 4 or cv2.contourArea(hull) < FLAT * h * w:
            raise CompareError(phrase("{0}の四つの点が、近過ぎるか、一直線に近い。離れた四隅を選んでください", name))
    H = cv2.getPerspectiveTransform(q, p).astype(np.float64)
    if not TL._fair(H, whole, size):
        raise CompareError("四つの点の対応が、写真の撮り方としてありえません。順番が前と今で違っていないか見てください")
    return AL.Laid(H, "重ねた", 0., 1., lean=TL.lean(H, size, whole))


def by_itself(ref: Picture, test: Picture, rules: Rules | None = None) -> Picture:
    """斜めに撮った分があれば直した前の絵。無ければ、もらった絵をそのまま返す"""
    (a, ma), (b, mb) = B0.prepare(ref), B0.prepare(test)
    if a.shape[2] != b.shape[2]:
        raise CompareError("色の持ち方（灰・色・透け）が違います")
    laid = TL.tilt(a, b, ma, mb, AL.align(a, b, ma, mb, vague=EN.vague(ref, test, rules or Rules())))
    if laid.lean is None or "tilt_deg" not in laid.lean:
        return ref
    return _put(ref, test, laid, phrase("撮った向きの違い（およそ {0:g} 度）を先に直した。物が一方向に伸びた・広く傾いた変化も、一緒に消えている事がある", laid.lean["tilt_deg"]))
