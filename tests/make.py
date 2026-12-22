"""試験の素材。答え（位置・大きさ・値）の分かっている絵を、ここで作る。"""
from __future__ import annotations

import struct

import numpy as np


def balls(shape, items, back=100., fine=4):
    """円（立体なら球）。境の画素は、中に入っている割合で混ぜる。items＝(真ん中, 半径, 値)"""
    grid = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    v = np.full(shape, float(back))
    off = (np.arange(fine) + .5) / fine - .5
    steps = np.stack(np.meshgrid(*[off] * len(shape), indexing="ij")).reshape(len(shape), -1).T
    for mid, r, value in items:
        d = np.sqrt(sum((x - m) ** 2 for x, m in zip(grid, mid)))
        part, near = (d < r).astype(float), np.abs(d - r) < 1.2
        p = np.stack([x[near] for x in grid])
        part[near] = np.mean([sum((p[k] + o[k] - mid[k]) ** 2 for k in range(len(shape))) < r * r for o in steps], 0)
        v = v * (1 - part) + value * part
    return v


def dicom(path, a, slope=1., intercept=0., spacing=None, signed=False, modality="CT", padding=None, position=None, extra=()):
    """圧縮なしの、小さい DICOM"""
    def el(g, e, kind, data):
        data = data if isinstance(data, bytes) else data.encode()
        data += b" " * (len(data) % 2) if kind != b"OW" else b""
        head = struct.pack("<HH", g, e) + kind
        return head + (struct.pack("<HI", 0, len(data)) if kind == b"OW" else struct.pack("<H", len(data))) + data
    us = lambda v: struct.pack("<H", v)                                                                         # noqa: E731
    body = [el(8, 0x60, b"CS", modality), el(0x10, 0x10, b"PN", "HIMITSU^NAMAE")]
    if position is not None:
        body += [el(0x20, 0x32, b"DS", f"0\\0\\{position:g}"), el(0x20, 0x37, b"DS", "1\\0\\0\\0\\1\\0")]
    body += [el(0x28, 2, b"US", us(1)), el(0x28, 4, b"CS", "MONOCHROME2"), el(0x28, 0x10, b"US", us(a.shape[0])), el(0x28, 0x11, b"US", us(a.shape[1]))]
    body += [el(0x28, 0x30, b"DS", f"{spacing[0]:g}\\{spacing[1]:g}")] if spacing else []
    body += [el(0x28, 0x100, b"US", us(16)), el(0x28, 0x101, b"US", us(16)), el(0x28, 0x102, b"US", us(15)), el(0x28, 0x103, b"US", us(int(signed)))]
    body += [el(0x28, 0x120, b"SS" if signed else b"US", struct.pack("<h" if signed else "<H", padding))] if padding is not None else []
    body += [el(0x28, 0x1052, b"DS", f"{intercept:g}"), el(0x28, 0x1053, b"DS", f"{slope:g}"), *extra]
    body += [el(0x7FE0, 0x10, b"OW", a.astype("<i2" if signed else "<u2").tobytes())]
    head = el(2, 0x10, b"UI", b"1.2.840.10008.1.2.1\0")
    path.write_bytes(b"\0" * 128 + b"DICM" + el(2, 0, b"UL", struct.pack("<I", len(head))) + head + b"".join(body))
