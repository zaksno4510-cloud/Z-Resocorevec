"""前の絵を、撮った向き・遠さの違う今の絵の見え方へ、先に置き直す。

自動の位置合わせが外れる絵のために、人が同じ四つの点を両方の絵で選ぶ道（by_points）と、
動き・階層・間隔のように、自分では斜めを直さない測り方のために、自動で斜めだけを直す道（by_itself）。
斜めを直すと、物が一方向に伸びた・広く傾いた変化も一緒に消える。だから黙って直さず、頼まれた時だけ直し、直した事を答えに書く。"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import align as AL, base as B0, ends as EN, tilt as TL
from .base import CompareError, Rules
from .read import Picture
from .say import phrase

FLAT = .02               # 四つの点が作る形の広さが、絵のこれより狭いと、少しの選び間違いが絵の端で大きくなる


def _lean(H, shape, size) -> AL.Laid:
    h, w = shape
    c = np.float64([(w - 1) / 2, (h - 1) / 2, 1])
    q = H @ c
    J = (H[:2, :2] - np.outer(q[:2] / q[2], H[2, :2])) / q[2]
    return AL.Laid(H, "重ねた", 0., 1., lean={"size": round(float(np.sqrt(abs(np.linalg.det(J)))), 5), "turn": round(float(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))), 3), "tilt_deg": round(TL.degrees(H, shape, size), 1)})


def _put(ref: Picture, test: Picture, laid: AL.Laid, note: str) -> Picture:
    """前の絵を、laid で今の絵の場所へ置いた絵"""
    v, miss = B0.prepare(ref)
    size = test.stored.shape[:2]
    if "色と透け" in (ref.colours, test.colours):               # 透けは読む時に色へ掛けてあり、もう一度読むと二重に掛かる
        raise CompareError("四つの点は、色と透けのある絵には使えません。透けを外した絵で比べてください")
    on, gone = AL.lay(v, miss, laid, size)
    if (~gone).sum() < 400:
        raise CompareError("重なる所が、ほとんどありません")
    on = np.where(gone[..., None], 0, on.reshape(*size, -1)).astype(np.float32)
    ends = AL.lay(np.atleast_3d(ref.ends).astype(np.float32), np.zeros(miss.shape, bool), laid, size, cv2.INTER_LINEAR)[0].reshape(on.shape)
    return replace(ref, stored=on if on.shape[2] > 1 else on[..., 0], slope=1., intercept=0., limits=None, spacing=test.spacing, missing=gone, edges=ends, notes=[*ref.notes, note])


def by_points(ref: Picture, test: Picture, old, now) -> Picture:
    """old・now：同じ四つの物の角などの、前の絵での場所と、今の絵での場所（(右, 下) を同じ順に四つ）"""
    if ref.goods is not None or ref.count > 1:
        raise CompareError("四つの点は、前の絵にだけ使えます（良品の台帳には、まだ使えません）")
    p, q = np.float32(old), np.float32(now)
    if p.shape != (4, 2) or q.shape != (4, 2) or not np.isfinite([p, q]).all():
        raise CompareError("四つの点は、前の絵と今の絵で、四つずつ要ります")
    for name, at, size in (("前の絵", p, ref.stored.shape), ("今の絵", q, test.stored.shape)):
        if (at < -.5).any() or (at > np.float32([size[1], size[0]]) - .5).any():
            raise CompareError(phrase("{0}の点が、絵の外にあります", name))
        hull = cv2.convexHull(at)
        if len(hull) < 4 or cv2.contourArea(hull) < FLAT * size[0] * size[1]:
            raise CompareError(phrase("{0}の四つの点が、近過ぎるか、一直線に近い。離れた四隅を選んでください", name))
    H = cv2.getPerspectiveTransform(q, p).astype(np.float64)
    if not TL._fair(H, ref.stored.shape[:2], test.stored.shape[:2]):
        raise CompareError("四つの点の対応が、写真の撮り方としてありえません。順番が前と今で違っていないか見てください")
    return _put(ref, test, _lean(H, test.stored.shape[:2], ref.stored.shape[:2]), "前の絵を、選んだ四つの点で、今の絵の見え方へ置き直してから比べた")


def by_itself(ref: Picture, test: Picture, rules: Rules | None = None) -> Picture:
    """斜めに撮った分があれば直した前の絵。無ければ、もらった絵をそのまま返す"""
    (a, ma), (b, mb) = B0.prepare(ref), B0.prepare(test)
    if a.shape[2] != b.shape[2]:
        raise CompareError("色の持ち方（灰・色・透け）が違います")
    laid = TL.tilt(a, b, ma, mb, AL.align(a, b, ma, mb, vague=EN.vague(ref, test, rules or Rules())))
    if laid.lean is None or "tilt_deg" not in laid.lean:
        return ref
    return _put(ref, test, laid, phrase("撮った向きの違い（およそ {0:g} 度）を先に直した。物が一方向に伸びた・広く傾いた変化も、一緒に消えている事がある", laid.lean["tilt_deg"]))
