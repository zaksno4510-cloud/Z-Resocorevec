"""一つの入口から、いくつもの見方（モード）で調べる。

落とす理由は傷ごとに違うので、一つの方法では済まない。見方を並べて動かし、見つけた物ごとに「どの見方で見えたか」を付ける。
  二つ以上の見方で見えた物を上に。一つでしか見えない物も、消さずに残す。
  見方を足すほど、余計な知らせも足し算で増える。混ぜて隠さず、見方ごとの数を必ず出す。
"""
from __future__ import annotations

import cv2
import numpy as np

from . import alone as ON, compare as C, mirror as MI, palette as PL, parts as PT, past as PA
from .read import Picture
from .say import phrase

MODES = {                         # 名前：(呼び名, 要る物, 図の色 BGR)
    "before": ("前の画像との差", "前の画像", (40, 40, 230)),
    "goods": ("良品の範囲から外れた所", "良品データ", (0, 130, 240)),
    "tint": ("良品のどの一枚にも無い色", "良品データ（色の写真）", (200, 60, 200)),
    "part": ("あるべき物が無い・無いはずの物がある", "良品データ（色の写真）", (90, 200, 90)),
    "past": ("過去の画像を全部使う", "2 枚より多い、前の画像", (160, 110, 0)),
    "line": ("線の太さの変化", "前の画像（色の写真）", (230, 120, 20)),
    "peers": ("並んだ仲間との違い", "同じ形の物が 4 個以上並んだ画像", (200, 130, 0)),
    "plain": ("面の中の、まわりと違う所", "なめらかな一つの面の画像", (120, 80, 200)),
    "mirror": ("左右の違い", "左右がそろった物", (0, 160, 60)),
    "base": ("下地と違う色", "色の写真", (0, 190, 220)),
}
ALONE = ("peers", "plain", "mirror", "base")        # 比べる絵が無くても動く見方
NEAR = 6                          # px：違う見方の印どうしが、これより近ければ同じ物とみなす


class NothingToDo(C.CompareError):
    pass


def able(now: Picture, before=(), normal=None) -> list[str]:
    """渡された物で動かせる見方"""
    colour = now.stored.ndim == 3 and now.stored.shape[2] >= 3
    out = []
    if before:
        out.append("before")
    if normal is not None:
        out.append("goods")
        if colour and normal.goods is not None and len(normal.goods) >= PL.FEW:
            out.append("tint")
        if colour and normal.goods is not None and len(normal.goods) >= PT.FEW and not normal.loose:
            out.append("part")
    if len(before) > 1:
        out.append("past")
    if before and colour:
        out.append("line")
    return out + ["peers", "plain", "mirror"] + ["base"] * colour


def choose(text: str, now: Picture, before=(), normal=None) -> list[str]:
    """auto：渡された物を使う見方。前の絵も良品も無い時だけ、一枚の中を見る　all：動かせる物を全部　名前を , で並べても選べる"""
    can = able(now, before, normal)
    if text == "all":
        return can
    if text == "auto":
        return [m for m in can if m not in ALONE] or [m for m in can if m != "mirror"]
    out = []
    for m in dict.fromkeys(q.strip() for q in text.split(",") if q.strip()):
        if m not in MODES:
            raise NothingToDo(phrase("「{0}」という調べ方はありません。使えるのは {1}", m, "・".join(MODES)))
        if m not in can:
            raise NothingToDo(phrase("調べ方「{0}」には、{1} が要ります", phrase(MODES[m][0]), phrase(MODES[m][1])))
        out.append(m)
    return out


def _from_compare(got, only=None) -> list[dict]:
    """compare と同じ形の答え → 見つけた物。only：tint・part の、その見方で見えた行だけ。rest は、どちらか一方だけで見えた行を除く"""
    rows, marks, line = [], got["_"].get("marks"), got.get("threshold") or 1.
    for sure, many in ((True, got["changes"]), (False, got["maybe"])):
        for c in many:
            if only in ("tint", "part") and only not in c or only == "rest" and (c.get("tint", {}).get("alone") or "part" in c and not c["part"]["pieces"]):
                continue
            times = c["tint"]["times_goods"] / PL.LINE if only == "tint" else c["strength"] / line
            rows.append({"at": c["at"][:2], "box": c["box"][:4], "px": c.get("px"), "times": round(float(times), 2), "sure": sure, "what": c["kind"], "_where": marks == c["no"] if marks is not None else None})
    return rows


def _patch(shape, s) -> np.ndarray:
    out = np.zeros(shape, bool)
    out[s["where"][0]] = s["where"][1]
    return out


def _lines(got, shape) -> list[dict]:
    rows = []
    for key, name in (("narrower", "細くなった"), ("wider", "太くなった"), ("gone", "見えなくなった"), ("new", "新しく見える"), ("maybe", "はっきりしない")):
        for c in got["ages"][key]:
            p = c["_path"]
            lo = p.min(0)
            rows.append({"at": c["at"], "box": [int(lo[1]), int(lo[0]), int(np.ptp(p[:, 1])) + 1, int(np.ptp(p[:, 0])) + 1], "px": None, "times": round(c["times"] / 3., 2) if "times" in c else 1., "sure": key != "maybe", "what": phrase(name),
                         **({"ratio": c["ratio"]} if "ratio" in c else {}), "_where": None})
    return rows


def _touch(a, b) -> bool:
    x, y = a["box"], b["box"]
    if x[0] - NEAR > y[0] + y[2] or y[0] - NEAR > x[0] + x[2] or x[1] - NEAR > y[1] + y[3] or y[1] - NEAR > x[1] + x[3]:
        return False
    if a["_where"] is None or b["_where"] is None:
        return True
    p, q = (r["_where"] for r in (a, b))
    y0, y1, x0, x1 = max(0, x[1] - NEAR), x[1] + x[3] + NEAR, max(0, x[0] - NEAR), x[0] + x[2] + NEAR
    return bool((cv2.dilate(np.uint8(p[y0:y1, x0:x1]), np.ones((2 * NEAR + 1,) * 2, np.uint8)) > 0)[q[y0:y1, x0:x1]].any())


def look(now: Picture, before=(), normal: Picture | None = None, mode: str = "auto", rules: C.Rules | None = None, times=None) -> dict:
    """before は古い順。戻り値の found は、見えた見方の多い順・強い順。modes は見方ごとの数（確か・候補）か、動かせなかった理由"""
    rules, before = rules or C.Rules(), list(before)
    names = choose(mode, now, before, normal)
    told, rows, whole = {}, [], {}
    for m in names:
        if m == "plain" and mode == "auto" and "sure" in told.get("peers", {}):              # 仲間が並んだ絵は、一つの面ではない。並んだ物が全部「まわりと違う所」になってしまう
            continue
        try:
            if m in ("goods", "tint", "part"):
                if "goods" not in whole:
                    whole["goods"] = C.compare(normal, now, rules)
                got, many = whole["goods"], []
                if got["verdict"] != "比べられない":
                    many = _from_compare(got, "rest" if m == "goods" else m)
            elif m == "before":
                got = whole[m] = C.compare(before[-1], now, rules)
                many = _from_compare(got) if got["verdict"] != "比べられない" else []
            elif m == "past":
                got = whole[m] = PA.compare([*before, now], times, rules)
                many = _from_compare(got) if got["verdict"] != "比べられない" else []
            elif m == "mirror":
                got = whole[m] = MI.compare(now, rules)
                many = _from_compare(got) if got["verdict"] != "比べられない" else []
            elif m in ON.WAYS:
                got = whole[m] = ON.compare(now, rules, m)
                many = _from_compare(got) if got["verdict"] != "比べられない" else []
            elif m == "line":
                got = whole[m] = PL.together(before[-1], now)
                many = _lines(got, now.stored.shape[:2])
                if "all" not in got["ages"]:
                    got = {"verdict": "比べられない", "why": got["ages"]["notes"][0]}
            else:
                got = whole[m] = PL.answer(now)
                many = [{"at": [round(s["box"][0] + s["box"][2] / 2, 1), round(s["box"][1] + s["box"][3] / 2, 1)], "box": s["box"], "px": s["px"], "times": round(s["times"] / PL.ALONE, 2), "sure": True, "what": phrase("{0}の上に{1}", s["base"], s["over"]),
                         "_where": _patch(now.stored.shape[:2], w)} for s, w in zip(got["spots"], got["_"]["wide"]["spots"])]
        except C.CompareError as error:
            got, many = {"verdict": "比べられない", "why": error.args[0]}, []
        if got.get("verdict") == "比べられない":
            told[m] = {"name": MODES[m][0], "why_not": got.get("why", "")}
            continue
        if m in ALONE and set(names) - set(ALONE):             # 一枚の中だけを見る見方は、元からある模様も拾う。比べる絵がある時は、参考として下に置く
            many = [{**r, "sure": False} for r in many]
        told[m] = {"name": MODES[m][0], "sure": sum(r["sure"] for r in many), "maybe": sum(not r["sure"] for r in many)}
        rows += [{**r, "mode": m} for r in many]
    found: list[dict] = []
    for r in sorted(rows, key=lambda r: (-r["sure"], -r["times"])):                                           # 強い物から順に、同じ所の物を集める
        home = next((f for f in found if any(_touch(q, r) for q in f["_rows"])), None)
        if home:
            home["_rows"].append(r)
        else:
            found.append({"_rows": [r]})
    for f in found:
        by = {}
        for r in f["_rows"]:
            by.setdefault(r["mode"], []).append(r)
        top = f["_rows"][0]
        f.update(at=top["at"], box=top["box"], px=top["px"], times=top["times"], sure=top["sure"], what=top["what"], seen_by={m: {"times": q[0]["times"], "sure": q[0]["sure"], "what": q[0]["what"]} for m, q in by.items()})
    found.sort(key=lambda f: (-f["sure"], -len(f["seen_by"]), -f["times"]))
    for n, f in enumerate(found, 1):
        f["no"] = n
    failed = [m for m in told if "why_not" in told[m]]
    verdict = "比べられない" if len(failed) == len(told) else "違う所がある" if any(f["sure"] for f in found) else "違いは見つからない"
    notes = [phrase("調べ方「{0}」では調べられなかった：{1}", phrase(MODES[m][0]), told[m]["why_not"]) for m in failed]
    if len(told) - len(failed) > 1:
        if set(told) & set(ALONE) and set(told) - set(ALONE):
            notes.append(phrase("{0} は、一枚の中だけを見るので、元からある模様も拾う。比べる画像がある時は、候補として下に並べた", "・".join(phrase(MODES[m][0]) for m in told if m in ALONE)))
        notes.append(phrase("調べ方を足すほど、余計な知らせも増える。一つの調べ方でしか見えない物は、弱いという意味ではない（色だけ・太さだけが変わる傷もある）"))
    return {"name": now.name, "verdict": verdict, "modes": told, "found": found, "notes": notes, "_": whole}
