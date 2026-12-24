"""DICOM を読む（自作。DICOM 規格 PS3.5 の、並び方の決まりだけに沿う）。

読める物：圧縮なし（Implicit / Explicit Little Endian・Explicit Big Endian・Deflated）と、RLE。
JPEG の仲間で圧縮された物は、読めないと言う。
名前・生年月日・患者番号は読まないし、返さない。
"""
from __future__ import annotations

import struct
import zlib

import numpy as np
from .say import phrase, phrases

LONG = {b"OB", b"OW", b"OF", b"OD", b"OL", b"OV", b"SQ", b"UC", b"UR", b"UT", b"UN", b"SV", b"UV"}
IMPLICIT, EXPLICIT, BIG, DEFLATED, RLE = ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99", "1.2.840.10008.1.2.5")
NAMES = {(0x0008, 0x0060): "modality", (0x0018, 0x1164): "detector_spacing", (0x0028, 0x0002): "samples", (0x0028, 0x0004): "photometric", (0x0028, 0x0006): "planar",
         (0x0028, 0x0008): "frames", (0x0028, 0x0010): "rows", (0x0028, 0x0011): "cols", (0x0028, 0x0030): "spacing", (0x0028, 0x0100): "allocated",
         (0x0028, 0x0101): "stored", (0x0028, 0x0102): "high", (0x0028, 0x0103): "signed", (0x0028, 0x0120): "padding", (0x0028, 0x0121): "padding_to", (0x0028, 0x1052): "intercept",
         (0x0028, 0x1053): "slope", (0x0028, 0x1054): "unit", (0x0018, 0x0050): "thickness", (0x0018, 0x0088): "between", (0x0020, 0x0032): "position",
         (0x0020, 0x0037): "orientation", (0x5200, 0x9229): "per_frame_rules", (0x7FE0, 0x0008): "float", (0x7FE0, 0x0009): "double", (0x7FE0, 0x0010): "pixels"}
WORDS = {"samples", "planar", "rows", "cols", "allocated", "stored", "high", "signed"}


class DicomError(ValueError):
    pass


def is_dicom(raw: bytes) -> bool:
    return raw[128:132] == b"DICM"


def _element(b: bytes, at: int, explicit: bool, end: str):
    """(番地, 型, 中身の始まり, 長さか None（終わりの印まで）)"""
    if at + 8 > len(b):
        raise DicomError("途中で切れています")
    group, number = struct.unpack_from(end + "HH", b, at)
    if group == 0xFFFE or not explicit:
        n, start, kind = struct.unpack_from(end + "I", b, at + 4)[0], at + 8, b""
    else:
        kind = b[at + 4:at + 6]
        if kind in LONG:
            if at + 12 > len(b):
                raise DicomError("途中で切れています")
            n, start = struct.unpack_from(end + "I", b, at + 8)[0], at + 12
        else:
            n, start = struct.unpack_from(end + "H", b, at + 6)[0], at + 8
    return (group, number), kind, start, None if n == 0xFFFFFFFF else n


def _skip(b: bytes, at: int, explicit: bool, end: str) -> int:
    """終わりの印まで読み飛ばした、次の番地（入れ子も）。"""
    while True:
        tag, _, start, n = _element(b, at, explicit, end)
        if tag in ((0xFFFE, 0xE0DD), (0xFFFE, 0xE00D)):
            return start
        at = _skip(b, start, explicit, end) if n is None else start + n


def _pieces(b: bytes, at: int, end: str) -> list[bytes]:
    out = []
    while True:
        tag, _, start, n = _element(b, at, True, end)
        if tag != (0xFFFE, 0xE000):
            return out[1:]                                   # 一つ目は、番地の表
        out.append(b[start:start + (n or 0)])
        at = start + (n or 0)


def _packed(b: bytes, size: int) -> np.ndarray:
    out, at, got = [], 0, 0
    while at < len(b) and got < size:
        n = b[at]
        if n < 128:
            out.append(b[at + 1:at + 2 + n])
            at += n + 2
        elif n > 128:
            out.append(b[at + 1:at + 2] * (257 - n))
            at += 2
        else:
            at += 1
            continue
        got += len(out[-1])
    a = np.frombuffer(b"".join(out), np.uint8)[:size]
    if len(a) != size:
        raise DicomError("RLE の中身が足りません")
    return a


def _rle(pieces: list[bytes], frames: int, pixels: int, samples: int, wide: int) -> np.ndarray:
    if len(pieces) != frames:
        raise DicomError(phrase("{0} 枚のはずが、{1} 枚分しかありません", frames, len(pieces)))
    out = np.zeros((frames, pixels, samples, wide), np.uint8)
    for f, p in enumerate(pieces):
        head = struct.unpack_from("<16I", p, 0)
        if head[0] != samples * wide:
            raise DicomError("RLE の段の数が合いません")
        ends = [*head[2:1 + head[0]], len(p)]
        for k in range(head[0]):
            s, w = divmod(k, wide)
            out[f, :, s, wide - 1 - w] = _packed(p[head[1 + k]:ends[k]], pixels)       # 大きい桁から並んでいる
    return out


def read(raw: bytes) -> dict:
    """{"stored": (枚, 高さ, 幅[, 色]) 保存されたままの値, "slope", "intercept", "unit", "spacing", "padding", …}"""
    if not is_dicom(raw):
        raise DicomError("DICOM の印（DICM）がありません")
    at, syntax = 132, EXPLICIT
    while at < len(raw) and raw[at:at + 2] == b"\x02\x00":
        tag, _, start, n = _element(raw, at, True, "<")
        if tag == (2, 0x10):
            syntax = raw[start:start + n].rstrip(b"\0 ").decode("ascii")
        at = start + n
    if syntax not in (IMPLICIT, EXPLICIT, BIG, DEFLATED, RLE):
        raise DicomError(phrase("この圧縮（{0}）は、まだ読めません。圧縮なしの DICOM に変えて渡してください", syntax))
    if syntax == DEFLATED:
        raw, at = zlib.decompress(raw[at:], -15), 0
    explicit, end = syntax != IMPLICIT, ">" if syntax == BIG else "<"
    got: dict = {}
    while at + 8 <= len(raw):
        tag, kind, start, n = _element(raw, at, explicit, end)
        name = NAMES.get(tag)
        if name == "pixels" and n is None:
            got[name] = _pieces(raw, start, end)
            break
        at = _skip(raw, start, explicit, end) if n is None else start + n
        if at > len(raw):
            raise DicomError("途中で切れています")
        if name == "per_frame_rules":
            got[name] = True
        elif name and n:
            v = raw[start:start + n]
            if name == "pixels":
                got["by_word"] = kind == b"OW"
            got[name] = (v if name in ("pixels", "float", "double") else struct.unpack(end + "H", v[:2])[0] if name in WORDS else v if name.startswith("padding")
                         else v.decode("latin-1").strip("\0 "))
    lost = [k for k in ("rows", "cols") if k not in got] + ([] if any(k in got for k in ("pixels", "float", "double")) else ["絵"])
    if lost:
        raise DicomError("絵の入っていない DICOM です（無い物：" + phrases("・", lost) + "）")

    def numbers(k):
        try:
            return [float(v) for v in got[k].split("\\") if v.strip()] if got.get(k) else None
        except ValueError:
            raise DicomError(phrase("{0} が数ではありません（{1}）", k, got[k][:16])) from None
    one = lambda k, other: (numbers(k) or [other])[0]                                                                                # noqa: E731
    frames, samples, bits = int(one("frames", 1)), got.get("samples", 1), got.get("allocated", 16)
    size = frames * got["rows"] * got["cols"]
    if "pixels" in got:
        if bits not in (8, 16, 32):
            raise DicomError(phrase("1 画素 {0} bit の並び方は、まだ読めません", bits))
        if syntax == RLE:
            if not isinstance(got["pixels"], list):
                raise DicomError("RLE の並びが壊れています")
            a = _rle(got["pixels"], frames, got["rows"] * got["cols"], samples, bits // 8).reshape(-1).view(phrase("<u{0}", bits // 8)).astype(phrase("u{0}", bits // 8))
        else:
            if end == ">" and bits == 8 and got.get("by_word"):                               # 8 bit の値が、二つずつ逆に入っている
                got["pixels"] = np.frombuffer(got["pixels"][:len(got["pixels"]) // 2 * 2], "<u2").astype(">u2").tobytes()
            a = np.frombuffer(got["pixels"], phrase("{0}u{1}", end, bits // 8), count=min(size * samples, len(got["pixels"]) * 8 // bits)).astype(phrase("u{0}", bits // 8))
        keep, high = got.get("stored", bits), got.get("high", got.get("stored", bits) - 1)
        if not 0 < keep <= bits or not keep - 1 <= high < bits:
            raise DicomError("bit の数の書き方が合いません")
        a = a >> (high + 1 - keep) & np.array((1 << keep) - 1, a.dtype)                       # 使っていない bit に、別の印が入っている事がある
        if got.get("signed"):
            wide = a.astype(np.int64)
            a = np.where(wide >= 1 << (keep - 1), wide - (1 << keep), wide).astype(phrase("i{0}", bits // 8))
    else:
        kind = "f4" if "float" in got else "f8"
        a, keep = np.frombuffer(got.get("float") or got["double"], end + kind).astype(kind), None
    if a.size != size * samples:
        raise DicomError(phrase("絵の大きさが合いません（{0} 画素のはずが {1}）", size * samples, a.size))
    photo = got.get("photometric", "MONOCHROME2")
    if photo not in ("MONOCHROME1", "MONOCHROME2", "RGB", "YBR_FULL"):
        raise DicomError(phrase("色の持ち方 {0} は、まだ読めません", photo))
    if samples > 1:
        flat = got.get("planar") and syntax != RLE
        a = np.moveaxis(a.reshape(frames, samples, got["rows"], got["cols"]), 1, -1) if flat else a.reshape(frames, got["rows"], got["cols"], samples)
        if photo == "YBR_FULL":
            y, b, r = (a[..., k].astype(np.float32) - (128 if k else 0) for k in range(3))
            a = np.clip(np.rint(np.stack([y + 1.402 * r, y - .344136 * b - .714136 * r, y + 1.772 * b], -1)), 0, 255).astype(np.uint8)
    else:
        a = a.reshape(frames, got["rows"], got["cols"])
    notes = []
    spacing = numbers("spacing")
    if not spacing and numbers("detector_spacing"):
        spacing = numbers("detector_spacing")
        notes.append("画素の間隔は受像面での値。物の実寸は、拡大の分だけこれより小さい")
    if got.get("per_frame_rules") and "slope" not in got:
        notes.append("値の換算・間隔が枚ごとに入っている形式で、そこはまだ読んでいない。値は保存されたままの物")
    pad = lambda k: struct.unpack(end + ("h" if got.get("signed") else "H"), got[k][:2])[0] if k in got else None          # noqa: E731
    unit = got.get("unit") or ("HU" if got.get("modality") == "CT" and "slope" in got else None)
    return {"stored": a, "bits": keep, "slope": one("slope", 1.), "intercept": one("intercept", 0.), "unit": unit, "spacing": tuple(spacing[:2]) if spacing else None,
            "between": one("between", None), "position": numbers("position"), "orientation": numbers("orientation"), "padding": (pad("padding"), pad("padding_to")),
            "inverted": photo == "MONOCHROME1", "modality": got.get("modality"), "notes": notes}
