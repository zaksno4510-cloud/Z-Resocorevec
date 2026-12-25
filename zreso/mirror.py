"""左右の比較：一枚の絵を左右に返して元の絵に重ね、左右で違う所を見つける。過去の絵が無い時でも使える。

  軸を探す      真ん中の線は、絵の真ん中にあるとは限らず、傾いてもいる。返した絵を元の絵に重ねると、軸が決まる
  なだらかに直す  右と左の形は、ぴったり同じではない。なだらかな違い（幅・高さ）は直してから比べ、直した量を書く
  組で言う      左右で違う所は、右と左の両方に出る。一つの組にまとめ、両方の場所と値を書く
  どちらとは言わない  左右を比べただけでは、濃い側と薄い側のどちらが「いつもと違う」のかは決まらない
  正常の左右差   心臓のように、正常でも左右で違う所がある。正常な人たちの台帳（normal の people=True）を渡せば、その人たちの左右差の範囲に入る所は、違いと数えず灰色で見せる

「絵の左・絵の右」で言う。体の左右とは限らない（胸の絵は、向かって左が体の右の事が多い）。
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import align as AL, base as B0, compare as C, ends as EN, light as LI, normal as N, places as PC
from .read import Picture
from .say import phrase, phrases
from .work import each, median

LIKE = .6                # 返した絵との似かたがこれより低ければ、左右がそろった物とは言わない
MATE = .3                # 向かい側の印と、これだけ重なれば、同じ組
FEW = 3                  # 正常な人の左右差は、これだけの人数から


def flip(p: Picture) -> Picture:
    turn = lambda v: None if v is None else v[:, ::-1].copy()                              # noqa: E731
    return replace(p, stored=turn(p.stored), missing=turn(p.missing), edges=turn(p.edges), spread=None, goods=None, gaps=None, uneven=None, loose=False, count=1, name=phrase("{0}（左右を返した画像）", p.name), notes=[])


def _axis(p: Picture, leave=None) -> AL.Laid:
    """返した絵を元の絵へ重ねる置き方。2 回返すと元に戻る（本当の「鏡」になる）ようにそろえる"""
    (a, ma), (b, mb) = B0.prepare(flip(p)), B0.prepare(p)
    off = mb if leave is None else mb | leave
    laid = AL.align(a, b, ma | (False if leave is None else leave[:, ::-1]), off, loose=True)
    if laid.how in ("確かめられない", "動かさない") or laid.agree < LIKE:
        raise C.CompareError("左右に返しても、元の画像と重なりません。左右がそろった物（体の正面・左右対称の部品）の画像だけが比べられます")
    w = b.shape[1]
    F = np.float64([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]])
    R = F @ np.vstack([laid.M, [0, 0, 1]])
    return replace(laid, M=(F @ (R + np.linalg.inv(R)) / 2)[:2], how="重ねた")


def _line(laid: AL.Laid, h: int, w: int) -> list:
    """鏡の軸：絵の一番上と一番下での場所"""
    R = np.float64([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]]) @ np.vstack([laid.M, [0, 0, 1]])
    c = np.float64([(w - 1) / 2, (h - 1) / 2, 1])
    on = (c[:2] + (R @ c)[:2]) / 2                            # 点と、その鏡の点の真ん中は、軸の上
    way = np.float64([R[0, 1], 1 - R[0, 0]])                  # 軸の向き（鏡で変わらない向き）
    way = way / way[1] if abs(way[1]) > 1e-6 else np.float64([0, 1])
    return [[round(float(v), 1) for v in on + way * (y - on[1])] for y in (0, h - 1)]


def _over(laid: AL.Laid, h: int, w: int):
    """画素ごとの、向かい側の場所（右, 下）"""
    u, v = AL.where(laid, h, w)
    return w - 1 - u, v


def _gaps(p: Picture, rules) -> tuple[np.ndarray, np.ndarray]:
    """(左右差：この側 − 向かい側, 見えない所)"""
    laid = _axis(p)
    f = flip(p)
    (a, ma), (b, mb) = B0.prepare(f), B0.prepare(p)
    laid = AL.bend(a, C._for_bend(a, b, ma, mb, laid, f, p, rules), ma, mb, laid, True)
    A, gone = AL.lay(a, ma, laid, mb.shape)
    A, gone = A.reshape(b.shape), gone | mb
    out = [np.where(gone, 0, b[..., c] - LI.match(np.where(gone, median(A[..., c][~gone]), A[..., c]), np.where(mb, 0, b[..., c]), ~gone)[0]) for c in range(b.shape[2])]
    return np.dstack(out).astype(np.float32), gone


def learn(book: Picture, pictures: list[Picture], laids: list | None = None) -> None:
    """正常な人たちの台帳 book（normal.build の people=True が作る）に、一人ずつの左右差（この側 − 向かい側）を足す。左右がそろった絵でなければ、足さずに、わけを書く。
    laids：もう分かっている、一人ずつの重ね方"""
    rules = C.Rules(loose=True, tilt=False)
    aim, off = B0.prepare(book)

    def one(k):
        """一人の左右差を、台帳の場所と明るさで。左右に返すと重ならない絵なら None"""
        p = pictures[k]
        v, m = B0.prepare(p)
        try:
            d, gone = _gaps(p, rules)
        except C.CompareError:
            return None
        laid = laids[k] if laids else (N.onto(v, m, aim, off, p, book, rules) or [None, None])[1]
        if laid is None:
            return None
        times = _times(v, m, aim, off, laid, p, book)
        d, hole = AL.lay(d, gone, laid, off.shape)
        d = d.reshape(aim.shape) * times
        d[hole | off] = 0
        return d
    got = each(one, range(len(pictures)), off.size)
    out, odd = [d for d in got if d is not None], [p.name for p, d in zip(pictures, got) if d is None]
    if len(out) < FEW:
        book.notes.append("左右に返しても重ならない画像なので、左右の比較（mirror）の良品データには使えない")
        return
    if odd:
        book.notes.append(phrase("{0} 枚（{1}{2}）は、左右に返すと重ならないので、左右差の範囲には使っていない", len(odd), phrases('、', odd[:3]), ' など' if len(odd) > 3 else ''))
    book.gaps = np.float32(out)


def _times(v, m, aim, off, laid, one, goal) -> np.ndarray:
    """色ごとの、明るさの倍（絵 one の差を、絵 goal の差に直す）"""
    A, gone = AL.lay(v, m, laid, off.shape)
    A, lost = A.reshape(aim.shape), EN.blown(one, goal, laid, m, off.shape)
    see = [q if (q := ~(gone | off | lost[..., c])).sum() >= 400 else ~(gone | off) for c in range(aim.shape[2])]
    return np.float32([LI.match(np.where(s, A[..., c], median(A[..., c][s])), np.where(off, 0, aim[..., c]), s)[1]["times"] for c, s in enumerate(see)])


def compare(p: Picture, rules: C.Rules | None = None, leave: np.ndarray | None = None, normals: Picture | None = None) -> dict:
    """左右で違う所。戻り値は compare と同じ形で、changes の一つが一組。at・box は差のはっきりした側、mirror はその向かい側。was は向かい側の値、now はこの側の値"""
    rules = replace(rules or C.Rules(), loose=True, tilt=False, turned=False)
    h, w = p.stored.shape[:2]
    laid = _axis(p, leave)
    if leave is not None:                                     # 比べない範囲は、向かい側も比べない
        x, y = _over(laid, h, w)
        leave = leave | (cv2.remap(leave.astype(np.float32), np.float32(x), np.float32(y), cv2.INTER_LINEAR) > 0)
    goods = None
    if normals is not None:
        if normals.gaps is None:
            raise C.CompareError("このデータには、正常な人の左右差が入っていません。normal --people で作った良品データを渡してください")
        (v, m), (b, mb) = B0.prepare(normals), B0.prepare(p)
        if v.shape[2] != b.shape[2]:
            raise C.CompareError("正常な人たちの画像と、色の持ち方（灰・色）が違います")
        on = N.onto(v, m, b, mb, normals, p, rules)
        if on is None:
            raise C.CompareError("正常な人たちの画像と、位置を合わせられません")
        times = _times(v, m, b, mb, on[1], normals, p)
        goods = np.stack([AL.lay(g, m, on[1], mb.shape)[0].reshape(b.shape) * times for g in normals.gaps])
    got = C.compare(flip(p), p, rules, leave, laid, goods)
    got["axis"] = _line(laid, h, w)
    if normals is not None:
        got["people"] = len(normals.gaps)
    if got["_"].get("numbers") is not None:
        _pairs(got, h, w)
    got["verdict"] = {"違う所がある": "左右で違う所がある", "違いは見つからない": "左右の違いは見つからない"}.get(got["verdict"], got["verdict"])
    got.pop("eased", None)
    return got


def _pairs(got, h, w) -> None:
    """右と左の両方に出た同じ違いを、一つの組にまとめて、番号を振り直す"""
    x, y = _over(got["_"]["laid"], h, w)
    mid = (np.mgrid[:h, :w][1] - x) > 0                       # この画素は、軸より絵の右か
    x, y = (np.clip(np.rint(v), 0, n - 1).astype(int) for v, n in ((x, w), (y, h)))
    old, new = got["_"]["marks"].copy(), np.zeros((h, w), got["_"]["marks"].dtype)
    used, lists = set(), {}
    for key in ("changes", "maybe"):
        lists[key] = []
        for c in sorted(got[key], key=lambda c: -c["strength"]):
            if c["no"] in used:
                continue
            used.add(c["no"])
            on = old == c["no"]
            if not on.any():
                continue
            far = np.zeros((h, w), np.uint8)
            far[y[on], x[on]] = 1
            wide = cv2.dilate(far, np.ones((5, 5), np.uint8)) > 0
            far = cv2.morphologyEx(far, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            here, all_ = (np.bincount(v.ravel(), minlength=old.max() + 1) for v in (old[wide], old))
            mates = [int(k) for k in np.flatnonzero(here) if k and k not in used and here[k] >= MATE * min(all_[k], on.sum())]
            used.update(mates)
            c["_on"], c["_mates"] = on, mates
            c["side"] = "画像の右" if mid[on].mean() > .5 else "画像の左"
            ys, xs = np.nonzero(far)
            c["mirror"] = {"at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": PC.box(far)}
            c["kind"] = "左右で違う"
            for k in ("to", "came_from", "move"):
                c.pop(k, None)
            if "move" in c.get("size", {}):
                c["size"] = {"why": "縁の場所が、左右で違う"}
            lists[key].append(c)
    no = 0
    numbers = np.zeros((h, w), got["_"]["numbers"].dtype)
    for key in ("changes", "maybe"):
        for c in lists[key]:
            no += 1
            on = c.pop("_on") | np.isin(old, c.pop("_mates"))
            new[on & (new == 0)] = no
            if key == "changes":
                numbers[on & (numbers == 0)] = no
            c["no"] = no
        got[key] = lists[key]
    got["_"].update(marks=new, numbers=numbers)
