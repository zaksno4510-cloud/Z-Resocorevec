"""左右の比較：一枚の絵を左右に返して元の絵に重ね、左右で違う所を見つける。過去の絵が無い時でも使える。

  軸を探す      真ん中の線は、絵の真ん中にあるとは限らず、傾いてもいる。返した絵を元の絵に重ねると、軸が決まる
  なだらかに直す  右と左の形は、ぴったり同じではない。なだらかな違い（幅・高さ）は直してから比べ、直した量を書く
  組で言う      左右で違う所は、右と左の両方に出る。一つの組にまとめ、両方の場所と値を書く
  どちらとは言わない  左右を比べただけでは、濃い側と薄い側のどちらが「いつもと違う」のかは決まらない
  正常の左右差   心臓のように、正常でも左右で違う所がある。正常な人たちの絵を渡せば（build）、その人たちの左右差の範囲に入る所は、違いと数えず灰色で見せる

「絵の左・絵の右」で言う。体の左右とは限らない（胸の絵は、向かって左が体の右の事が多い）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from . import align as AL, compare as C, normal as N
from .read import Picture, ReadError

LIKE = .6                # 返した絵との似かたがこれより低ければ、左右がそろった物とは言わない
MATE = .3                # 向かい側の印と、これだけ重なれば、同じ組


def flip(p: Picture) -> Picture:
    turn = lambda v: None if v is None else v[:, ::-1].copy()                              # noqa: E731
    return replace(p, stored=turn(p.stored), missing=turn(p.missing), edges=turn(p.edges), spread=None, goods=None, count=1, name=f"{p.name}（左右を返した絵）", notes=[])


def _axis(p: Picture, leave=None) -> AL.Laid:
    """返した絵を元の絵へ重ねる置き方。2 回返すと元に戻る（本当の「鏡」になる）ようにそろえる"""
    (a, ma), (b, mb) = C._prepare(flip(p)), C._prepare(p)
    off = mb if leave is None else mb | leave
    laid = AL.align(a, b, ma | (False if leave is None else leave[:, ::-1]), off, loose=True)
    if laid.how in ("確かめられない", "動かさない") or laid.agree < LIKE:
        raise C.CompareError("左右に返しても、元の絵と重なりません。左右がそろった物（体の正面・左右対称の部品）の絵だけが比べられます")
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


@dataclass
class Normals:
    """正常な人たちの左右差。place：重ねるための、真ん中の絵　gaps：一人ずつの左右差（人, 高さ, 幅, 色）"""
    place: Picture
    gaps: np.ndarray
    count: int


def _gaps(p: Picture, rules) -> tuple[np.ndarray, np.ndarray]:
    """(左右差：この側 − 向かい側, 見えない所)"""
    laid = _axis(p)
    f = flip(p)
    (a, ma), (b, mb) = C._prepare(f), C._prepare(p)
    laid = AL.bend(a, C._for_bend(a, b, ma, mb, laid, f, p, rules), ma, mb, laid, True)
    A, gone = AL.lay(a, ma, laid, mb.shape)
    A, gone = A.reshape(b.shape), gone | mb
    out = [np.where(gone, 0, b[..., c] - C._match_light(np.where(gone, np.median(A[..., c][~gone]), A[..., c]), np.where(mb, 0, b[..., c]), ~gone)[0]) for c in range(b.shape[2])]
    return np.dstack(out).astype(np.float32), gone


def build(pictures: list[Picture]) -> Normals:
    """正常な人たちの絵から、左右差の範囲を作る（8 人以上がおすすめ）"""
    if len(pictures) < 3:
        raise C.CompareError("正常な人の絵は、3 枚以上要ります（8 枚以上がおすすめ）")
    rules = C.Rules(loose=True, tilt=False)
    mean = N.build(pictures, people=True)                     # 全員を、一つの形へ重ねた真ん中の絵
    aim, off = C._prepare(mean)
    out = []
    for p in pictures:
        d, gone = _gaps(p, rules)
        v, m = C._prepare(p)
        got = N.onto(v, m, aim, off, p, mean, rules)
        if got is None:
            continue
        times = _times(v, m, aim, off, got[1])
        d, hole = AL.lay(d, gone, got[1], off.shape)
        d = d.reshape(aim.shape) * times
        d[hole | off] = 0
        out.append(d)
    return Normals(replace(mean, spread=None, goods=None), np.float32(out), len(out))


def _times(v, m, aim, off, laid) -> np.ndarray:
    """色ごとの、明るさの倍（v の差を、aim の差に直す）"""
    A, gone = AL.lay(v, m, laid, off.shape)
    A, see = A.reshape(aim.shape), ~(gone | off)
    return np.float32([C._match_light(np.where(see, A[..., c], np.median(A[..., c][see])), np.where(off, 0, aim[..., c]), see)[1]["times"] for c in range(aim.shape[2])])


def save(n: Normals, path) -> None:
    most = float(np.abs(n.gaps).max()) + 1e-30
    with open(path, "wb") as f:
        np.savez_compressed(f, kind="zreso-mirror-1", place=n.place.stored, missing=np.zeros(n.place.stored.shape[:2], bool) if n.place.missing is None else n.place.missing,
                            gaps=np.int16(np.rint(n.gaps * (32000 / most))), most=most, count=n.count, unit=n.place.unit or "", colours=n.place.colours)


def load(path) -> Normals:
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["kind"]) != "zreso-mirror-1":
                raise KeyError
            place = Picture(z["place"], unit=str(z["unit"]) or None, missing=z["missing"] if z["missing"].any() else None, colours=str(z["colours"]), name=path.name)
            return Normals(place, z["gaps"].astype(np.float32) * (float(z["most"]) / 32000), int(z["count"]))
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise ReadError(f"{path.name}：左右差の台帳として読めません") from error


def compare(p: Picture, rules: C.Rules | None = None, leave: np.ndarray | None = None, normals: Normals | None = None) -> dict:
    """左右で違う所。戻り値は compare と同じ形で、changes の一つが一組。at・box は差のはっきりした側、mirror はその向かい側。was は向かい側の値、now はこの側の値"""
    rules = replace(rules or C.Rules(), loose=True, tilt=False, turned=False)
    h, w = p.stored.shape[:2]
    laid = _axis(p, leave)
    if leave is not None:                                     # 比べない範囲は、向かい側も比べない
        x, y = _over(laid, h, w)
        leave = leave | (cv2.remap(leave.astype(np.float32), np.float32(x), np.float32(y), cv2.INTER_LINEAR) > 0)
    goods = None
    if normals is not None:
        (v, m), (b, mb) = C._prepare(normals.place), C._prepare(p)
        if v.shape[2] != b.shape[2]:
            raise C.CompareError("正常な人たちの絵と、色の持ち方（灰・色）が違います")
        on = N.onto(v, m, b, mb, normals.place, p, rules)
        if on is None:
            raise C.CompareError("正常な人たちの絵と、位置を合わせられません")
        times = _times(v, m, b, mb, on[1])
        goods = np.stack([AL.lay(g, m, on[1], mb.shape)[0].reshape(b.shape) * times for g in normals.gaps])
    got = C.compare(flip(p), p, rules, leave, laid, goods)
    got["axis"] = _line(laid, h, w)
    if normals is not None:
        got["people"] = normals.count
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
            c["side"] = "絵の右" if mid[on].mean() > .5 else "絵の左"
            ys, xs = np.nonzero(far)
            c["mirror"] = {"at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": C._box(far)}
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
