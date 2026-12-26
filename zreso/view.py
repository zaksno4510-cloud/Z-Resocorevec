"""見る画面：一つの HTML ファイル。ネットにつながなくても、ブラウザで開くだけで動く（絵は中に入っている）。

左に前の画像、右に検出結果。同じ所の検出は一つにまとめ、選ぶと大きさと理由が出る。見た人の答えを覚え、まだ見ていない所へ案内する。
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from . import bundle as BU, cause as CA, groups as GR, lift as LF, say as W
from .draw import MARK, look
from .report import DULL, EASED, FAINT, SHADE, SORTS, USUAL, heading, sort_of, sorts, tell_cells, tell_goods, tell_names, tell_views, tell_volume, tell_when, title
from .size import tell
from .say import phrase
from .work import median

GROUP = {"増えた": "new", "消えた": "gone", "動いた（元の所）": "shape", "動いた（来た所）": "shape", "形が変わった": "shape", "変わった": "tone", "左右で違う": "side", "丸い影": "round", "範囲の外": "round",
         "ここだけ小さい": "shape", "ここだけ大きい": "shape", "並びから外れている": "shape", "並びの中で、ここだけ無い": "gone", "ここだけ、様子が違う": "tone", "ここだけ、全体の濃さが違う": "tone"}

BRIEF = {"clear": "明確", "place": "位置・形", "split": "原因不明", "faint": "弱い", "usual": "正常"}          # 種類の短い名前
LEAST, MOST = 6, 60                       # 正常変動の範囲の一覧に出す、一番小さい広さ（px）と、数の上限（絵の上の灰色は、全部残る）


def _png(a) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _webp(a) -> str:
    return "data:image/webp;base64," + base64.b64encode(cv2.imencode(".webp", a, [cv2.IMWRITE_WEBP_QUALITY, 85])[1].tobytes()).decode()


def _glow(d, see, far) -> np.ndarray:
    """差の画像：同じ所は黒く、残った違いだけを光らせる。ふだんの雑音の大きさまでは黒、弱い違いも見えるように、弱い方を持ち上げる"""
    d = np.abs(np.nan_to_num(d))
    low = 3 * float(median(d[see][:: max(1, int(see.sum()) // 500000)])) if see.any() else 0.
    return np.uint8(255 * np.sqrt(np.clip((d - low) / max(far - low, 1e-9), 0, 1)) * see)


def _ids(marks, why) -> str:
    """赤＋緑：違う所の番号　青：灰色・斜線の理由の番号（cause.WHY）"""
    return _png(np.dstack([why.astype(np.uint8), (marks >> 8).astype(np.uint8), (marks & 255).astype(np.uint8)]))


def _veil(dull) -> str:
    """見えにくさの層：濃さ（透け）が、ふつうの所の何倍か（1 倍で透明、4 倍で一番濃い）"""
    small = max(1., max(dull.shape) / 700)
    v = cv2.resize(dull, None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA) if small > 1 else dull
    return _png(np.dstack([np.full((*v.shape, 3), DULL, np.uint8), np.uint8(np.clip((v - 1) / 3, 0, 1) * 255)]))


def _calm(why, picked, alike=None) -> tuple:
    """正常変動の範囲（色を付けなかったが、直す前なら違いに見えた所）を、ひとかたまりずつに。(並び, 全部の数)。
    picked：一度は取り出した差の強さ。並びは、強い順（無い物は後ろで、広い順）に MOST 個まで。
    alike：(似た違いのある良品の枚数の絵, 良品の枚数)"""
    lab, n = ndimage.label((why > 0) & (why < CA.FAINT), np.ones((3, 3)))
    if not n:
        return [], 0
    px, boxes = np.bincount(lab.ravel(), minlength=n + 1), ndimage.find_objects(lab)
    loud = np.r_[0, ndimage.maximum(picked, lab, np.arange(1, n + 1))]
    many = [int(k) for k in np.lexsort((-px[1:], -loud[1:])) + 1 if px[k] >= LEAST or loud[k] > 0]
    out = []
    for k in many[:MOST]:
        y, x = boxes[k - 1]
        here = lab[y, x] == k
        ys, xs = np.nonzero(here)
        mid = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))                # かたまりの中の、真ん中に一番近い画素
        out.append({"at": [int(xs[mid]) + x.start, int(ys[mid]) + y.start], "box": [x.start, y.start, x.stop - x.start, y.stop - y.start], "px": int(px[k]), "ratio": round(float(loud[k]), 2), "why": int(np.bincount(why[y, x][here & (picked[y, x] == loud[k])]).argmax())})
    if alike is not None:
        for r in out:
            x, y = r["at"]
            if r["why"] == CA.GOODS and alike[0][y, x]:
                r["alike"] = [int(alike[0][y, x]), alike[1]]
    return out, len(many)


def _even(ref, see, light) -> np.ndarray | None:
    """交互に見る時の、基準の絵：全体の倍と足しだけを、検査した画像に合わせる（そのままだと、露出の違いで全体がちらつく）。場所ごとの直しは入れない。直した所のちらつきまで消えるので"""
    q = ref.reshape(*see.shape, -1)
    if not light or len(light) != q.shape[2] or not see.any():
        return None
    mid = np.float32([median(q[..., c][see]) for c in range(q.shape[2])])
    times, plus = (np.float32([t[k] for t in light]) for k in ("times", "plus"))
    return (mid + plus + times * (q - mid)).reshape(ref.shape).astype(np.float32)


def _write(got, names, size, slices, looks, path, calm=((), None), lang="ja", faint=None) -> None:
    rows = []
    for sure, many in ((True, got["changes"]), (False, got["maybe"])):
        for c in many:
            r = {k: c.get(k) for k in ("no", "kind", "at", "box", "px", "mm2", "mm3", "diameter_mm", "difference", "was", "now", "move", "to", "came_from", "trust")}
            r["name"] = heading(c, short=True)
            r["sort"], r["often"] = sort_of(c, sure, got["threshold"]), (c.get("views") or {}).get("rarity") is False
            if len(c["box"]) == 6:                                                 # 立体：平面の枠と、断面の範囲（始まり, 枚数）に分ける
                x, y, z, w, h, d = c["box"]
                r.update(box=[x, y, w, h], deep=[z, d])
            unit = phrase(" {0}", got['unit']) if got.get("unit") else ""
            main = [*tell_names(c), *tell(c.get("size")), *tell_volume(c.get("volume"))]                       # はじめから見せる分。ほかは「くわしく」の中
            rest = [*(tell_cells(c) if c.get("cells") else []), *tell_when(c, got.get("times", []), got.get("dated", False), unit), *tell_goods(c, unit)]
            rows.append({**r, "fine": [*((k, v, 1) for k, v in main), *((k, v, 0) for k, v in rest)], "ratio": round(c["strength"] / got["threshold"], 3), "sure": sure, "group": GROUP[c["kind"]], "doubt": [CA.DOUBTS[k] for k, v in (c.get("views") or {}).items() if v is False and k in CA.DOUBTS], "views": tell_views(c, got["threshold"])})
    whole = {c["no"]: c for c in got["changes"]}
    bundles = [{**b, "name": title(whole[b["lead"]], any("to" in whole[n] for n in b["rows"]), [whole[n] for n in b["rows"]])} for b in got.get("bundles") or BU.add(got, sorts(got))]
    words = ["左右を返した画像", "元の画像", "向かい側の値", "この側の値"] if got.get("axis") else ["検査した画像", "検査した画像", "まわりから見た手本の値", "今の値"] if got.get("by") else ["良品の平均", "検査した画像", "良品の値", "今の値"] if got.get("normals") else ["前の画像", "検査した画像", "前の値", "今の値"]
    data = {"size": size, "rows": rows, "calm": list(calm[0]), "calm_all": calm[1], "faint_all": faint, "bundles": bundles, "alone": bool(got.get("by")), "sorts": {k: [*v[:3], BRIEF[k]] for k, v in SORTS.items()}, "words": words, "unit": got.get("unit") or "", "place": got.get("place"), "light": got.get("light"), "limit": got.get("limit"), "seen": got.get("seen"), "focus": got.get("focus"), "why": ["", *(CA.WHY[k] for k in sorted(CA.WHY))],
            "clipped": got.get("clipped"), "notes": got["notes"], "names": names, "normals": got.get("normals"), "more": bool(got.get("more")),
            "colours": {**{GROUP[k]: list(c[::-1]) for k, c in MARK.items()}, **{k: list(v[3][::-1]) for k, v in SORTS.items()}, "usual": list(USUAL[::-1]), "faint": list(FAINT[::-1]), "eased": list(EASED[::-1]), "shade": list(SHADE[::-1]), "dull": list(DULL[::-1])}, "looks": looks, "lifted": got.get("lifted", 0), "lift": {k: list(c[::-1]) for k, c in (("up", LF.UP), ("down", LF.DOWN), ("hue", LF.HUE))}}
    page = (Path(__file__).parent / "view.html").read_text(encoding="utf-8")
    whole = {"lang": lang, "say": {k: W.to(k, data) for k in W.languages()}, "page": {k: {a: b for a, b in W.words(k).items() if a in page} for k in W.languages()}, "slices": slices}
    Path(path).write_text(page.replace("/*DATA*/null", json.dumps(whole, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")


def save(got: dict, ref, test, path, lang: str = "ja") -> None:
    x = got["_"]
    see, marks = x["see"], x["marks"]
    v = np.nan_to_num(test.values, nan=0.)
    lo, hi = np.percentile(v[see] if see.any() else v, (.5, 99.5))
    hi = hi if hi > lo else lo + 1
    d = x["diff"].mean(-1)
    far = max(float(np.percentile(np.abs(d[see]), 99.8)), 1e-9) if see.any() else 1.
    one = {"now": _png(look(v, lo, hi, test.inverted)), "old": _png(look(x["ref"], lo, hi, test.inverted)), "diff": _png(_glow(d, see, far)), "ids": _ids(marks, x["why"]), "dull": _veil(x["dull"])}
    was, now = (np.nan_to_num(np.float32(q)) for q in (x["ref"], test.values))
    was, now = (q[..., 0] if q.ndim == 3 and q.shape[2] < 3 else q[..., :3] if q.ndim == 3 else q for q in (was, now))
    if was.ndim == now.ndim:
        one.update(zip(("old_g", "now_g"), (_png(q[..., ::-1]) for q in GR.view([was, now], [see, None]))))
    if x.get("before") is not None:                          # 直す前：位置だけを合わせた基準
        raw = np.where(see, v.reshape(*see.shape, -1).mean(-1) - x["before"].mean(-1), 0)
        mid = float(median(raw[see])) if see.any() else 0.
        one.update(old0=_png(look(x["before"], lo, hi, test.inverted)), diff0=_png(_glow(np.where(see, raw, mid) - mid, see, far)))
    even = _even(x["ref"], see, got.get("light"))
    if even is not None and (even := _png(look(even, lo, hi, test.inverted))) != one["old"]:
        one["even"] = even
    if not got.get("by") and not got.get("axis") and (up := LF.layer(x, v, lo, hi, test.inverted)):          # 影を浮かせる。1枚だけ・左右どうしは、効くかどうかを確かめていないので出さない
        one.update(lift=_png(look(up[0], lo, hi, test.inverted)), lift_c=_png(up[1]))
        got = {**got, "lifted": up[2]}
    _write(got, [ref.name, test.name], [marks.shape[1], marks.shape[0]], [one], ["ふつう"], path, _calm(x["why"], x["picked"], x.get("alike")), lang, int(ndimage.label(x["why"] == CA.FAINT, np.ones((3, 3)))[1]))


def save_solid(got: dict, ref, test, path, lang: str = "ja") -> None:
    """立体：断面を送って見る。CT（HU）は、見やすい値の幅を切り替えられる"""
    x, v = got["_"], test.values
    see, marks = x["see"], x["marks"]
    lo, hi = np.percentile(v[see][:: max(1, int(see.sum()) // 500000)], (.5, 99.5))
    looks = [("やわらかい所", -160, 240), ("肺", -1200, 200), ("骨", -400, 1400)] if test.unit == "HU" else [("ふつう", lo, max(hi, lo + 1e-6))]
    far = max(float(np.percentile(np.abs(x["diff"][see][:: max(1, int(see.sum()) // 500000)]), 99.8)), 1e-9)
    slices = [{"now": [_webp(look(v[k], a, b)) for _, a, b in looks], "old": [_webp(look(x["ref"][k], a, b)) for _, a, b in looks],
               "diff": _webp(_glow(x["diff"][k], see[k], far)), "ids": _ids(marks[k], np.where(~see[k], CA.UNSEEN, np.where(x["usual"][k], CA.EDGE, 0)))} for k in range(len(v))]
    _write(got, [ref.name, test.name], [marks.shape[2], marks.shape[1]], slices, [n for n, _, _ in looks], path, lang=lang)
