"""断面を重ねた立体（CT・MRI など）を、値と間隔を保ったまま読む。

一枚のレントゲンは投影なので、奥行きは戻せない。ここで立体にするのは、断面が本当に積まれている物だけ。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dicom
from .read import ReadError, npy, pages, read as flat_read
from .say import phrase
from .work import median


@dataclass
class Volume:
    values: np.ndarray                       # (奥, たて, よこ)
    spacing: tuple | None = None             # mm（奥, たて, よこ）
    unit: str | None = None
    missing: np.ndarray | None = None
    name: str = ""
    notes: list = field(default_factory=list)


def _place(got):
    """断面の並ぶ向きに沿った位置（mm）"""
    if len(got["position"] or ()) != 3 or len(got["orientation"] or ()) != 6:
        return None
    o = np.float64(got["orientation"])
    at = float(np.dot(np.cross(o[:3], o[3:]), got["position"]))
    return at if np.isfinite(at) else None


def read(path, spacing=None) -> Volume:
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".npy":
        try:
            v = npy(path)
        except ReadError as error:
            raise ReadError(phrase("{0}：{1}", path.name, error.args[0])) from None
        if v.ndim != 3 or v.dtype.kind not in "iuf":
            raise ReadError(phrase("{0}：立体は（奥, たて, よこ）の数の並びです", path.name))
        v = v.astype(np.float32)
        bad = ~np.isfinite(v)
        out = Volume(np.where(bad, 0, v), missing=bad if bad.any() else None)
    elif path.is_file() and path.suffix.lower() in (".tif", ".tiff"):      # 断面を順に入れた tif
        got = [flat_read(path, k) for k in range(pages(path))]
        if len(got) < 2:
            raise ReadError(phrase("{0}：断面が 1 枚だけです", path.name))
        if len({g.stored.shape for g in got}) > 1 or got[0].stored.ndim != 2:
            raise ReadError(phrase("{0}：立体にできるのは、同じ大きさの白黒の断面だけです", path.name))
        miss = np.stack([np.zeros(g.stored.shape, bool) if g.missing is None else g.missing for g in got])
        out = Volume(np.stack([g.values for g in got]).astype(np.float32), unit=got[0].unit, missing=miss if miss.any() else None)
    else:
        files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path] if path.is_file() else []
        got = []
        for p in files:
            raw = p.read_bytes()
            if dicom.is_dicom(raw):
                try:
                    got.append(dicom.read(raw))
                except dicom.DicomError as error:
                    raise ReadError(phrase("{0}：{1}", p.name, error)) from None
        if not got:
            raise ReadError(phrase("{0}：断面の DICOM も npy もありません", path.name))
        shapes = {g["stored"].shape[1:] for g in got}
        if len(shapes) > 1 or len(next(iter(shapes))) != 2:
            raise ReadError(phrase("{0}：大きさや向きの違う断面が混ざっています。一つの撮影だけにしてください", path.name))
        if any((g["spacing"] is None) != (got[0]["spacing"] is None) or g["spacing"] and not np.allclose(g["spacing"], got[0]["spacing"], rtol=.001) for g in got):
            raise ReadError(phrase("{0}：1 画素の大きさの違う断面が混ざっています。一つの撮影だけにしてください", path.name))
        notes, gap = list(got[0]["notes"]), abs(got[0]["between"] or 0.) or None
        if len(got) > 1:
            at = [_place(g) for g in got]
            if None in at:
                raise ReadError(phrase("{0}：断面の位置が書いていないので、並べる順番が決まりません", path.name))
            if any(not np.allclose(g["orientation"], got[0]["orientation"], atol=1e-3) for g in got):
                raise ReadError(phrase("{0}：向きの違う断面が混ざっています", path.name))
            order = np.argsort(at)
            got, at = [got[k] for k in order], np.float64(at)[order]
            step = np.diff(at)
            if step.min() < .01 * max(step.max(), 1e-9):
                raise ReadError(phrase("{0}：同じ位置の断面が 2 枚あります。別の撮影が混ざっていないか見てください", path.name))
            if step.max() > 1.05 * step.min():
                raise ReadError(phrase("{0}：断面の間隔がそろっていません（{1:g}〜{2:g} mm）。抜けた断面があるかもしれません", path.name, step.min(), step.max()))
            gap = float(step.mean())
        elif got[0]["stored"].shape[0] < 2:
            raise ReadError(phrase("{0}：断面が 1 枚だけです", path.name))
        v = np.concatenate([g["stored"].astype(np.float32) * g["slope"] + g["intercept"] for g in got]).astype(np.float32)
        miss = np.concatenate([np.zeros(g["stored"].shape, bool) if g["padding"][0] is None else (g["stored"] >= min(q for q in g["padding"] if q is not None))
                               & (g["stored"] <= max(q for q in g["padding"] if q is not None)) for g in got])
        flat = got[0]["spacing"]
        out = Volume(v, (gap, *flat) if gap and flat else None, got[0]["unit"], miss if miss.any() else None, notes=notes)
    if spacing is not None:
        out.spacing = tuple(float(q) for q in np.broadcast_to(spacing, 3))
        if min(out.spacing) <= 0:
            raise ReadError("1 画素の大きさは、0 より大きい数（mm）です")
    out.name = path.name
    return out


def shift(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """(b の場所 + ずれ = a の場所, 誤差 px)。立体は、まだ平行のずれだけ（回りと拡大は合わせない）。"""
    if a.shape != b.shape:
        raise ReadError(phrase("立体の大きさが違います（{0} と {1}）", a.shape, b.shape))
    w = 1.
    for k, n in enumerate(a.shape):
        w = w * np.hanning(n + 2)[1:-1].reshape([-1 if j == k else 1 for j in range(3)])
    p, q = (np.float32((v - median(v)) * w) for v in (a, b))
    c = np.fft.rfftn(p) * np.conj(np.fft.rfftn(q))
    r = np.fft.irfftn(c / (np.abs(c) + 1e-3 * np.abs(c).max() + 1e-30), a.shape, axes=(0, 1, 2))
    top = np.unravel_index(int(r.argmax()), r.shape)
    s = np.float64([t - n if t > n / 2 else t for t, n in zip(top, a.shape)])
    if (np.abs(s) > .5 * np.float64(a.shape)).any() or not np.ptp(a) or not np.ptp(b):
        return np.zeros(3), np.inf
    from scipy import ndimage
    g = ndimage.gaussian_filter(a, 1.)
    h = ndimage.gaussian_filter(b, 1.)
    err = np.inf
    for turn in range(25):
        m = ndimage.shift(g, -s, order=3, mode="nearest")
        cut = tuple(slice(int(np.ceil(abs(t))) + 2, n - int(np.ceil(abs(t))) - 2) for t, n in zip(s, a.shape))
        if min(c.stop - c.start for c in cut) < 4:
            return np.zeros(3), np.inf
        J = np.stack([d[cut].ravel() for d in np.gradient(m)] + [m[cut].ravel(), np.ones(m[cut].size)], 1).astype(np.float64)
        t = h[cut].ravel().astype(np.float64)
        base = np.linalg.lstsq(J[:, 3:], t, rcond=None)[0]
        e = t - J[:, 3:] @ base
        sd = 1.4826 * median(np.abs(e - median(e))) + 1e-9
        slack = max(.1, .6 ** turn)                                                       # px：縁のずれを、どこまで「まだ合っていないだけ」とみなすか
        wt = 1 / (1 + e * e / (9 * sd * sd + (3 * slack * base[0]) ** 2 * (J[:, :3] ** 2).sum(1))) ** 2     # 変わった所には、引っぱられない
        K = np.column_stack([J[:, :3] * base[0], J[:, 3:]])
        A = (K * wt[:, None]).T @ K
        inv = np.linalg.pinv(A)
        d = inv @ ((K * wt[:, None]).T @ e)
        s = s + d[:3]
        err = 6 * float(np.sqrt(np.trace(inv[:3, :3]) * (wt * e * e).sum() / wt.sum()))    # 雑音のつながりの分を見こむ
        if slack == .1 and np.abs(d[:3]).max() < .002:
            break
    return s, err
