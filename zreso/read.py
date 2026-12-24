"""絵を、値を変えずに読む。

元のソフトの入り口は、何でも 8 bit に直していた。CT の 512 段階は 17 段階になり、16 bit の連番は真っ白になった。
ここでは、保存されたままの値・単位・画素の間隔・読めなかった所を、分けて持つ。分からない物は「無い」と持つ。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import dicom
from .say import phrase, phrases

FLAT = (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".webp", ".npy", ".dcm")
ENOUGH = 20              # 画素：いちばん上（下）の値が、これだけ並べば、振り切れとみなす


class ReadError(ValueError):
    pass


@dataclass
class Picture:
    stored: np.ndarray                       # 保存されたままの値。(高さ, 幅) か (高さ, 幅, 色)
    slope: float = 1.0
    intercept: float = 0.0
    unit: str | None = None                  # HU・℃ など。None は「分からない」
    spacing: tuple | None = None             # mm（たて, よこ）。None は「分からない」
    limits: tuple | None = None              # 入れ物の下と上。小数は None
    missing: np.ndarray | None = None        # 読めなかった所
    colours: str = "灰"                       # 灰・色・色と透け
    inverted: bool = False                   # 見せる時に白黒を逆にする決まりの絵
    name: str = ""
    notes: list = field(default_factory=list)
    spread: np.ndarray | None = None         # 正常の台帳の時だけ：場所ごとの揺れ（高さ, 幅, 色）と、もとの枚数
    count: float = 1
    goods: np.ndarray | None = None          # 正常の台帳の時だけ：1 枚ごとの、真ん中からの外れ（枚, 高さ, 幅, 色）。見えない所は 0
    gaps: np.ndarray | None = None           # 正常な人たちの台帳の時だけ：一人ずつの左右差（この側 − 向かい側。人, 高さ, 幅, 色）
    loose: bool = False                      # 正常の台帳の時だけ：別の物どうし（別の人たち）を、形のなだらかな違いを直して重ねた物か
    sharp: float = 0.                        # 良品の台帳の時だけ：平均の絵と一枚ずつの絵との、いつもの細かさの違い（px²。focus.read）
    uneven: np.ndarray | None = None         # 良品の台帳の時だけ：1 枚ごとの、照明のむらとみなして引いた、広くゆるい濃さの違い（%）
    edges: np.ndarray | None = None          # 何枚かをまとめた絵の時だけ：振り切れていた所（ends と同じ形）。台帳では、何割の絵で振り切れていたか

    whole: np.ndarray | None = None          # 縮めた絵の時だけ：元の大きさの写真（0〜255 の色）
    ratio: float = 1.                        # 縮めた絵の時だけ：元の大きさの何倍か
    fine: np.ndarray | None = None           # 良品の台帳の時だけ：元の大きさの良品を、台帳の場所へ置いた物（枚, 高さ, 幅, 色）
    fine_gone: np.ndarray | None = None      # 同：どれかの良品が写っていない所
    fine_most: np.ndarray | None = None      # 同：良品を一枚ずつ抜いて近くで見た時の、質問ごとの一番大きい値（枚, 質問）

    @property
    def values(self) -> np.ndarray:
        """意味のある値（単位つき）。読めなかった所は NaN。"""
        v = self.stored.astype(np.float32 if self.stored.dtype.itemsize <= 2 or self.stored.dtype == np.float32 else np.float64)
        if (self.slope, self.intercept) != (1., 0.):
            v = v * self.slope + self.intercept
        if self.missing is not None and self.missing.any():
            v[self.missing] = np.nan
        return v

    @property
    def step(self) -> float:
        """隣どうしの値の、いちばん小さい差（整数の入れ物の時）。"""
        return abs(self.slope) if self.stored.dtype.kind in "iu" else 0.

    @property
    def ends(self) -> np.ndarray:
        """振り切れて、本当の値が分からない所。上の端は 1、下の端は -1、ほかは 0（色ごと）。

        端を分けて返す：白く飛んだ所が黒くつぶれたら「分からない」のでなく、一番大きい変化"""
        if self.edges is not None:
            return self.edges
        s, out = self.stored, np.zeros(self.stored.shape, np.int8)
        if self.limits is None or self.colours == "色と透け":
            return out
        lo, hi = int(s.min()), int(s.max())
        tops = {self.limits[1], *((1 << b) - 1 for b in (8, 10, 12, 14, 16))} if self.limits[0] == 0 else {self.limits[1]}      # 12 bit を 16 bit の入れ物に入れた物も
        for edge, mark in ([(hi, 1)] if hi in tops else []) + ([(lo, -1)] if lo == self.limits[0] and lo < hi else []):
            at = s == edge
            if (at if s.ndim == 2 else at.any(-1)).sum() >= ENOUGH:
                out[at] = mark
        return out

    @property
    def clipped(self) -> np.ndarray:
        """どれかの色が振り切れている所"""
        e = self.ends != 0
        return e if e.ndim == 2 else e.any(-1)


def shrink(p: Picture, ratio: float) -> Picture:
    """縮めた絵。色の写真（0〜255）なら、元の大きさの写真も持たせておき、怪しい所を後で近くから見られるようにする。値は小数のまま持つ"""
    if not .1 <= ratio < 1:
        raise ReadError("縮める大きさは、0.1 以上 1 未満です")
    small = replace(p, stored=cv2.resize(p.stored.astype(np.float32), None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA), limits=p.limits, notes=list(p.notes),
                    spacing=tuple(v / ratio for v in p.spacing) if p.spacing else None, missing=None)
    if p.missing is not None and p.missing.any():
        small.missing = cv2.resize(np.float32(p.missing), small.stored.shape[1::-1], interpolation=cv2.INTER_AREA) > .01
    small.ratio, small.whole = ratio, p.stored if p.stored.dtype == np.uint8 and p.stored.ndim == 3 and p.stored.shape[2] == 3 else None
    return small


def _tiff_pages(raw: bytes) -> int:
    """TIFF に入っている枚数。絵は開かず、目次だけをたどる。"""
    end = {b"II": "<", b"MM": ">"}.get(raw[:2])
    if end is None:
        return 1
    big = struct.unpack_from(end + "H", raw, 2)[0] == 43
    at, n, seen = struct.unpack_from(end + ("Q" if big else "I"), raw, 8 if big else 4)[0], 0, set()
    while at and at not in seen and at + 2 < len(raw):
        seen.add(at)
        n += 1
        rows = struct.unpack_from(end + ("Q" if big else "H"), raw, at)[0]
        at = struct.unpack_from(end + ("Q" if big else "I"), raw, at + (8 + 20 * rows if big else 2 + 12 * rows))[0]
    return max(n, 1)


def _dicom(raw: bytes, page: int | None) -> Picture:
    got = dicom.read(raw)
    a = got["stored"]
    if len(a) > 1 and page is None:
        raise ReadError(phrase("一つのファイルに {0} 枚入っています。何枚目かを page（0 から）で選んでください", len(a)))
    if not 0 <= (page or 0) < len(a):
        raise ReadError(phrase("{0} 枚目はありません（0〜{1}）", page, len(a) - 1))
    a = a[page or 0]
    lo, hi = got["padding"]
    miss = None
    if lo is not None and a.ndim == 2:
        lo, hi = sorted((lo, lo if hi is None else hi))
        miss = (a >= lo) & (a <= hi)
    signed, bits = a.dtype.kind == "i", got["bits"]
    limits = None if bits is None else (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)
    return Picture(a, got["slope"], got["intercept"], got["unit"], got["spacing"], limits, miss, "色" if a.ndim == 3 else "灰", got["inverted"], notes=got["notes"])


def read(path, page: int | None = None, spacing: float | tuple | None = None, unit: str | None = None) -> Picture:
    """spacing（mm）と unit は、ファイルに書いていない時に、人が知っている値を渡す。"""
    path = Path(path)
    try:
        raw = np.fromfile(path, np.uint8)
    except OSError as error:
        raise ReadError(phrase("{0}：開けません（{1}）", path.name, error.strerror or error)) from None
    data = raw.tobytes()
    try:
        if dicom.is_dicom(data[:132]):
            pic = _dicom(data, page)
        elif path.suffix.lower() not in FLAT:
            raise ReadError(phrase("読める形は {0} です", phrases('・', (s[1:] for s in FLAT))))
        else:
            pic = _flat(path, raw, data, page)
    except (dicom.DicomError, ReadError, struct.error, IndexError) as error:
        raise ReadError(phrase("{0}：{1}", path.name, error)) from None
    pic.name = path.name
    if spacing is not None:
        said = tuple(float(v) for v in np.broadcast_to(spacing, 2))
        if min(said) <= 0:
            raise ReadError("画素の間隔は、0 より大きい数（mm）です")
        if pic.spacing and not np.allclose(said, pic.spacing, rtol=.001):
            pic.notes.append(phrase("画素の間隔は、ファイルでは {0:g} mm。渡された {1:g} mm を使う", pic.spacing[0], said[0]))
        pic.spacing = said
    pic.unit = unit or pic.unit
    return pic


def _flat(path: Path, raw: np.ndarray, data: bytes, page: int | None) -> Picture:
    end, notes = path.suffix.lower(), []
    if end == ".npy":
        import io
        try:
            a = np.load(io.BytesIO(data), allow_pickle=False)
        except (ValueError, OSError):
            raise ReadError("npy として読めません") from None
        count = len(a) if a.ndim == 3 and a.shape[-1] not in (3, 4) else 1
        many = a if count > 1 else [a]
    elif end in (".tif", ".tiff") and (count := _tiff_pages(data)) > 1:
        many = None
    else:
        count, many = 1, None
    if count > 1 and page is None:
        raise ReadError(phrase("一つのファイルに {0} 枚入っています。何枚目かを page（0 から）で選んでください", count))
    if not 0 <= (page or 0) < count:
        raise ReadError(phrase("{0} 枚目はありません（0〜{1}）", page, count - 1))
    if many is not None:
        a = np.asarray(many[page or 0])
    elif count > 1:
        ok, got = cv2.imdecodemulti(raw, cv2.IMREAD_UNCHANGED)
        if not ok or len(got) != count:
            raise ReadError(phrase("{0} 枚のはずが、全部は開けません", count))
        a = got[page or 0]
    else:
        a = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if len(raw) else None
        if a is None:
            raise ReadError("開けません（壊れているか、まだ読めない形です）")
    if a.dtype.kind not in "iuf" or a.ndim not in (2, 3) or min(a.shape[:2]) < 1:
        raise ReadError(phrase("値の種類 {0}・形 {1} は、絵として読めません", a.dtype, a.shape))
    colours = "灰"
    if a.ndim == 3:
        n = a.shape[2]
        if n not in (1, 2, 3, 4):
            raise ReadError(phrase("1 画素に {0} 種の値がある絵は、まだ読めません", n))
        if end != ".npy" and n >= 3:
            a = a[..., [2, 1, 0, 3][:n]]                     # 青緑赤の順で来る
        if n in (2, 4):
            if (a[..., -1] == a[..., -1].flat[0]).all():
                a = a[..., :-1]                              # 全部同じ透け方なら、何も言っていない
            else:
                colours = "色と透け"
        if a.shape[2] == 1 or (colours == "灰" and a.shape[2] == 3 and (a[..., :1] == a).all()):
            a = a[..., 0]                                    # 三つとも同じ値の、灰の絵
        elif colours == "灰":
            colours = "色"
    if end in (".jpg", ".jpeg", ".webp"):
        notes.append("圧縮で値が変わっている形式。弱い差は、圧縮の跡かもしれない")
    miss = None
    if a.dtype.kind == "f":
        bad = ~np.isfinite(a)
        bad = bad.any(-1) if bad.ndim == 3 else bad
        miss = bad if bad.any() else None
    limits = None if a.dtype.kind == "f" else (int(np.iinfo(a.dtype).min), int(np.iinfo(a.dtype).max))
    return Picture(np.ascontiguousarray(a), limits=limits, missing=miss, colours=colours, notes=notes)
