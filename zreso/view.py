"""見る画面：一つの HTML ファイル。ネットにつながなくても、ブラウザで開くだけで動く（絵は中に入っている）。

過去・今・重ねた差を切り替え、感度のつまみで弱い候補まで出し、場所を選ぶと数値と根拠が出る。
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .report import EASED, MARK, USUAL, look

GROUP = {"増えた": "new", "消えた": "gone", "動いた（元の所）": "shape", "動いた（来た所）": "shape", "形が変わった": "shape", "変わった": "tone"}


def _png(a) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def save(got: dict, ref, test, path) -> None:
    x = got["_"]
    see, marks = x["see"], x["marks"]
    v = np.nan_to_num(test.values, nan=0.)
    lo, hi = np.percentile(v[see] if see.any() else v, (.5, 99.5))
    hi = hi if hi > lo else lo + 1
    d = x["diff"].mean(-1)
    far = max(float(np.percentile(np.abs(d[see]), 99.8)), 1e-9) if see.any() else 1.
    ids = np.zeros((*marks.shape, 3), np.uint8)                                    # 赤＋緑：番号　青：1 ふだんの揺れ、2 比べていない、3 ずれを直したら合った所
    ids[..., 2], ids[..., 1] = marks & 255, marks >> 8
    ids[..., 0] = np.where(~see | x["blind"], 2, np.where(x["eased"], 3, np.where(x["usual"], 1, 0)))
    rows = [{**{k: c.get(k) for k in ("no", "kind", "at", "box", "px", "mm2", "difference", "was", "now", "move", "to", "came_from")}, "ratio": round(c["strength"] / got["threshold"], 3), "sure": sure, "group": GROUP[c["kind"]]}
            for sure, many in ((True, got["changes"]), (False, got["maybe"])) for c in many]
    data = {"size": [marks.shape[1], marks.shape[0]], "rows": rows, "unit": got.get("unit") or "", "place": got.get("place"), "light": got.get("light"), "limit": got.get("limit"), "seen": got.get("seen"),
            "clipped": got.get("clipped"), "notes": got["notes"], "names": [ref.name, test.name], "normals": got.get("normals"),
            "colours": {**{GROUP[k]: list(c[::-1]) for k, c in MARK.items()}, "usual": list(USUAL[::-1]), "eased": list(EASED[::-1])}, "eased": len(got["eased"]),
            "pics": {"now": _png(look(v, lo, hi, test.inverted)), "old": _png(look(x["ref"], lo, hi, test.inverted)), "diff": _png(look(d, -far, far)), "ids": _png(ids)}}
    page = (Path(__file__).parent / "view.html").read_text(encoding="utf-8")
    Path(path).write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
