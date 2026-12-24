"""見る画面：一つの HTML ファイル。ネットにつながなくても、ブラウザで開くだけで動く（絵は中に入っている）。

過去・今・重ねた差を切り替え、感度のつまみで弱い候補まで出し、場所を選ぶと数値と根拠が出る。
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from . import cause as CA
from .report import DULL, EASED, MARK, SHADE, TRUST, USUAL, look, tell_cells, tell_goods, tell_views, tell_volume, tell_when
from .size import tell

GROUP = {"増えた": "new", "消えた": "gone", "動いた（元の所）": "shape", "動いた（来た所）": "shape", "形が変わった": "shape", "変わった": "tone", "左右で違う": "side", "丸い影": "round", "範囲の外": "round"}


def _png(a) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _webp(a) -> str:
    return "data:image/webp;base64," + base64.b64encode(cv2.imencode(".webp", a, [cv2.IMWRITE_WEBP_QUALITY, 85])[1].tobytes()).decode()


def _ids(marks, why) -> str:
    """赤＋緑：違う所の番号　青：灰色・斜線の理由の番号（cause.WHY）"""
    return _png(np.dstack([why.astype(np.uint8), (marks >> 8).astype(np.uint8), (marks & 255).astype(np.uint8)]))


def _veil(dull) -> str:
    """見えにくさの層：濃さ（透け）が、ふつうの所の何倍か（1 倍で透明、4 倍で一番濃い）"""
    small = max(1., max(dull.shape) / 700)
    v = cv2.resize(dull, None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA) if small > 1 else dull
    return _png(np.dstack([np.full((*v.shape, 3), DULL, np.uint8), np.uint8(np.clip((v - 1) / 3, 0, 1) * 255)]))


def _write(got, names, size, slices, looks, path) -> None:
    rows = []
    for sure, many in ((True, got["changes"]), (False, got["maybe"])):
        for c in many:
            r = {k: c.get(k) for k in ("no", "kind", "at", "box", "px", "mm2", "mm3", "diameter_mm", "difference", "was", "now", "move", "to", "came_from", "trust")}
            if len(c["box"]) == 6:                                                 # 立体：平面の枠と、断面の範囲（始まり, 枚数）に分ける
                x, y, z, w, h, d = c["box"]
                r.update(box=[x, y, w, h], deep=[z, d])
            rows.append({**r, "fine": [*([tell_cells(c).split("：", 1)] if c.get("cells") else []), *tell_when(c, got.get("times", []), got.get("dated", False), f" {got['unit']}" if got.get("unit") else ""), *tell(c.get("size")), *tell_volume(c.get("volume")), *tell_goods(c, f" {got['unit']}" if got.get("unit") else "")], "ratio": round(c["strength"] / got["threshold"], 3), "sure": sure, "group": GROUP[c["kind"]], "views": tell_views(c, got["threshold"])})
    words = ["左右を返した絵", "元の絵", "向かい側の値", "この側の値"] if got.get("axis") else ["正常の平均", "今", "正常の値", "今の値"] if got.get("normals") else ["過去", "今", "過去の値", "今の値"]
    data = {"size": size, "rows": rows, "words": words, "unit": got.get("unit") or "", "place": got.get("place"), "light": got.get("light"), "limit": got.get("limit"), "seen": got.get("seen"), "focus": got.get("focus"), "why": ["", *(CA.WHY[k] for k in sorted(CA.WHY))],
            "clipped": got.get("clipped"), "notes": got["notes"], "names": names, "normals": got.get("normals"),
            "colours": {**{GROUP[k]: list(c[::-1]) for k, c in MARK.items()}, **{k: list(c[::-1]) for k, c in TRUST.items()}, "usual": list(USUAL[::-1]), "eased": list(EASED[::-1]), "shade": list(SHADE[::-1]), "dull": list(DULL[::-1])}, "slices": slices, "looks": looks}
    page = (Path(__file__).parent / "view.html").read_text(encoding="utf-8")
    Path(path).write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")


def save(got: dict, ref, test, path) -> None:
    x = got["_"]
    see, marks = x["see"], x["marks"]
    v = np.nan_to_num(test.values, nan=0.)
    lo, hi = np.percentile(v[see] if see.any() else v, (.5, 99.5))
    hi = hi if hi > lo else lo + 1
    d = x["diff"].mean(-1)
    far = max(float(np.percentile(np.abs(d[see]), 99.8)), 1e-9) if see.any() else 1.
    one = {"now": _png(look(v, lo, hi, test.inverted)), "old": _png(look(x["ref"], lo, hi, test.inverted)), "diff": _png(look(d, -far, far)), "ids": _ids(marks, x["why"]), "dull": _veil(x["dull"])}
    if x.get("before") is not None:                          # 直す前：位置だけを合わせた基準
        raw = np.where(see, v.reshape(*see.shape, -1).mean(-1) - x["before"].mean(-1), 0)
        mid = float(np.median(raw[see])) if see.any() else 0.
        one.update(old0=_png(look(x["before"], lo, hi, test.inverted)), diff0=_png(look(np.where(see, raw, mid), mid - far, mid + far)))
    _write(got, [ref.name, test.name], [marks.shape[1], marks.shape[0]], [one], ["ふつう"], path)


def save_solid(got: dict, ref, test, path) -> None:
    """立体：断面を送って見る。CT（HU）は、見やすい値の幅を切り替えられる"""
    x, v = got["_"], test.values
    see, marks = x["see"], x["marks"]
    lo, hi = np.percentile(v[see][:: max(1, int(see.sum()) // 500000)], (.5, 99.5))
    looks = [("やわらかい所", -160, 240), ("肺", -1200, 200), ("骨", -400, 1400)] if test.unit == "HU" else [("ふつう", lo, max(hi, lo + 1e-6))]
    far = max(float(np.percentile(np.abs(x["diff"][see][:: max(1, int(see.sum()) // 500000)]), 99.8)), 1e-9)
    slices = [{"now": [_webp(look(v[k], a, b)) for _, a, b in looks], "old": [_webp(look(x["ref"][k], a, b)) for _, a, b in looks],
               "diff": _webp(look(x["diff"][k], -far, far)), "ids": _ids(marks[k], np.where(~see[k], CA.UNSEEN, np.where(x["usual"][k], CA.EDGE, 0)))} for k in range(len(v))]
    _write(got, [ref.name, test.name], [marks.shape[2], marks.shape[1]], slices, [n for n, _, _ in looks], path)
