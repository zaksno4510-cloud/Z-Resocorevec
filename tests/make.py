"""試験の素材。答え（位置・大きさ・値）の分かっている絵を、ここで作る。"""
from __future__ import annotations

import struct

import cv2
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


def plate(seed, hole=None):
    """X 線に似せた、リブのある板。ぼけは 1 px。まわりの空気は振り切れる。置き方と線の量が、一枚ずつ違う。hole＝(右, 下, 半径 px, 減った厚み)"""
    r = np.random.default_rng([7, seed])
    y, x = np.mgrid[:200, :260].astype(float)
    dx, dy = r.normal(0, 1.5, 2)
    x, y = x - dx, y - dy
    inside = lambda d: 1 / (1 + np.exp(-d / .55))                                                                # noqa: E731
    t = (8 + 3 * inside(8 - abs(x - 90)) + 3 * inside(8 - abs(y - 130))) * inside(105 - abs(x - 130)) * inside(80 - abs(y - 100))
    if hole:
        a, b, size, deep = hole
        t = t - deep * cv2.GaussianBlur(np.sqrt(np.clip(1 - ((x - a) ** 2 + (y - b) ** 2) / size ** 2, 0, None)), (0, 0), 1.)
    v = 30000 * r.uniform(.85, 1.15) * np.exp(-.1 * (t - 10))
    return np.uint16(np.clip(v + r.normal(0, 250, v.shape), 0, 65535))


def strip(seed, crack=None):
    """溶接に似せた、横へ続く帯。波模様の場所・縁のうねり・太さが、一本ずつ違う。crack＝(右, 下, 長さ, 向き 度, 濃さ)、太さは標準偏差 1.2 px"""
    r = np.random.default_rng([8, seed])
    y, x = np.mgrid[:180, :360].astype(float)
    wave = lambda size: sum(size / k * np.sin(k * np.arange(360) / 57. + r.uniform(0, 6.3)) for k in (1, 2, 3, 5))      # noqa: E731
    mid, half = 90 + r.normal(0, 3) + wave(1.), 36 + r.normal(0, 2) + wave(1.2)
    u = (y - mid) / half
    v = 1000 - 200 * np.sqrt(np.clip(1 - u * u, 0, None))
    at = r.uniform(-10, 0)
    while at < 380:
        v -= r.normal(9, 3) * np.exp(-((x + 14 * u * u - at) / 4) ** 2 / 2) * np.clip(1 - u ** 4, 0, None)
        at += r.uniform(9, 17)
    if crack:
        a, b, long, way, high = crack
        c, s = np.cos(np.radians(way)), np.sin(np.radians(way))
        t, n = (x - a) * c + (y - b) * s, -(x - a) * s + (y - b) * c
        v += high * np.exp(-(n / 1.2) ** 2 / 2) / (1 + np.exp((abs(t) - long / 2) / .8))
    return (v + r.normal(0, 6, v.shape)).astype(np.float32)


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
