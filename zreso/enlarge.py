"""縮めて比べた答えを、元の大きさの絵の画素に直す。

大きな写真は、縮めて比べる方が速い（normal --shrink）。けれど、見る人が開くのは元の写真なので、場所・大きさ・色を付ける絵は、いつも元の写真の画素で返す。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL

LONG = ("diameter", "width", "length")                        # px
WIDE = ("area", "area_change", "area_before")                 # px²


def answer(got: dict, test, ref) -> dict:
    """got：縮めた絵 test（full に元の大きさ）と、基準 ref を比べた答え。項目の名前と形は変えない"""
    k, (H, W) = test.zoom, test.full
    out = {**got, "size": [W, H], "spacing_mm": got["spacing_mm"] and tuple(v / k for v in got["spacing_mm"])}
    for key in ("changes", "maybe", "eased"):
        if key in got:
            out[key] = [_row(r, k, H, W) for r in got[key]]
    px = {"place": ("error_px", "bend_px", "tilt_px"), "focus": ("was_px", "now_px"), "waver": ("px",)}
    for key, many in px.items():
        if got.get(key):
            out[key] = {q: round(v * k, 3) if q in many and v is not None else v for q, v in got[key].items()}
    if "shift" in got.get("place", {}):
        out["place"]["shift"] = [round(v * k, 3) for v in got["place"]["shift"]]
    if got.get("light"):
        out["light"] = [t and {**t, **({"uneven_at": [int(v * k) for v in t["uneven_at"]]} if "uneven_at" in t else {})} for t in got["light"]]
    if got.get("peers", {}).get("pitch_px"):
        out["peers"] = {**got["peers"], "pitch_px": round(got["peers"]["pitch_px"] * k, 1)}
    if got.get("limit"):
        out["limit"] = [{**r, "diameter_px": round(r["diameter_px"] * k, 1)} for r in got["limit"]]
    out["_"] = _maps(got["_"], ref, k, H, W)
    return out


def _row(r: dict, k: float, H: int, W: int) -> dict:
    """一つの所：場所・枠・広さ・大きさ。近くで見た値（close）は、初めから元の大きさで測ってある"""
    out = dict(r)
    if "at" in r:
        out["at"] = [round((v + .5) * k - .5, 1) for v in r["at"]]
    x, y, w, h = r["box"]
    x0, y0, x1, y1 = int(x * k), int(y * k), min(W, int(np.ceil((x + w) * k))), min(H, int(np.ceil((y + h) * k)))
    out.update(box=[x0, y0, x1 - x0, y1 - y0], px=int(round(r["px"] * k * k)))
    if "move" in r:
        out["move"] = [round(v * k, 2) for v in r["move"]]
    out.update({q: round(r[q] * k, 2) for q in ("off_px", "usual_px") if q in r})
    for key in ("trait", "shape"):
        if key in r:
            out[key] = {q: round(v * k, 1) if q.endswith("_px") else v for q, v in r[key].items()}
    if "size" in r:
        s = out["size"] = dict(r["size"])
        for many, n in ((LONG, 1), (WIDE, 2)):
            s.update({q: [round(v * k ** n, 3) for v in s[q]] for q in many if q in s})
        if "move" in s:
            s["move"] = [[round(v * k, 3) for v in s["move"][0]], round(s["move"][1] * k, 3)]
        s.update({q: round(s[q] * k ** n, 3) for q, n in (("width_most", 1), ("most", 2)) if q in s})
    return out


def _maps(x: dict, ref, k: float, H: int, W: int) -> dict:
    """絵を、元の大きさに"""
    if "see" not in x:
        return x
    h, w = x["see"].shape
    M = np.float32([[1 / k, 0, .5 / k - .5], [0, 1 / k, .5 / k - .5]])            # 元の画素 → 縮めた絵の画素
    iy, ix = (np.minimum(((np.arange(n) + .5) / k).astype(int), m - 1) for n, m in ((H, h), (W, w)))
    near = lambda v: v[iy[:, None], ix]                                             # noqa: E731
    soft = lambda v: cv2.warpAffine(np.float32(v), M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).reshape(H, W, *v.shape[2:])          # noqa: E731

    def numbers(v):
        """番号の絵。縁が階段にならないように、番号ごとに、なめらかに広げて半分より濃い所"""
        out = np.zeros((H, W), v.dtype)
        for no, box in enumerate(ndimage.find_objects(v), 1):
            if box is not None:
                (y0, y1), (x0, x1) = ((max(0, int((s.start - 1) * k)), min(n, int((s.stop + 1) * k) + 1)) for s, n in zip(box, (H, W)))
                part = cv2.warpAffine(np.float32(v == no), M @ np.float32([[1, 0, x0], [0, 1, y0], [0, 0, 1]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                here = out[y0:y1, x0:x1]
                here[(part > .5) & (here == 0)] = no
        return out
    out = {key: near(v) if v.dtype.kind in "bui" else soft(v) for key, v in x.items() if isinstance(v, np.ndarray) and v.shape[:2] == (h, w)}
    if "marks" in x:
        out["marks"] = numbers(x["marks"])
        out["numbers"] = np.where(out["marks"] <= x["numbers"].max(initial=0), out["marks"], 0)
        out["why"] = np.where(out["marks"] > 0, 0, out["why"]).astype(np.uint8)
        out["picked"] = near(x["picked"])
        for key in ("usual", "eased"):
            out[key] = (soft(x[key]) > .5) & (out["marks"] == 0)
    if x.get("bend") is not None:
        out["bend"] = out["bend"] * k
    if x.get("alike") is not None:
        out["alike"] = (near(x["alike"][0]), x["alike"][1])
    if getattr(ref, "fine", None) is not None and "laid" in x:                    # 良品の元の大きさの写真があれば、広げた絵でなく、それを置く
        u, v = ((soft(q) + .5) * k - .5 for q in AL.where(x["laid"], h, w))
        whole = np.mean(ref.fine, 0, dtype=np.float32)
        gone = cv2.remap(np.float32(ref.fine_gone), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.) > 0
        out["ref"] = np.where(gone[..., None], out["ref"], cv2.remap(whole, u, v, cv2.INTER_LINEAR))
    return {**x, **out, "small": x, "scale": k}
