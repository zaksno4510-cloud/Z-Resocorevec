"""変化の台帳：同じ物に同じ番号を付け、いつ・何が・どれだけ変わったかを残す。平面にも立体にも。

  * 測るのは、いつも元の絵。位置合わせは「どれが同じ物か」と「どれだけ動いたか」を言うためだけに使い、別に書く
    （合わせた絵で測ると、合わせ方が大きさの変化を消したり作ったりする）
  * 一つ前からの変わり方と、最初からの変わり方の、両方を書く（少しずつの変化は、一つ前だけ見ても分からない）
  * 大きさ・位置・値は別々に言い、誤差の 3 倍を超えなければ「変わったとは言えない」
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL, things as T
from .base import digits
from .read import Picture
from .volume import Volume, shift
from .say import phrase
from .work import median

HOLD = 200                   # 一度に測る物の上限

EDGE = "境の分かれ方だけの違い（物の出入りに数えない）"


class LedgerError(ValueError):
    pass


def _grey(p):
    if isinstance(p, Volume):
        return p.values, np.zeros(p.values.shape, bool) if p.missing is None else p.missing
    if p.colours == "色と透け":
        raise LedgerError(phrase("{0}：透けのある画像の番号付けは、まだできません", p.name))
    v = p.values
    miss = ~np.isfinite(v) if v.ndim == 2 else ~np.isfinite(v).all(-1)
    v = v if v.ndim == 2 else v.mean(-1)
    return np.where(miss, 0, v).astype(np.float32), miss


def things_in(p: Picture | Volume, apart: float = 5., least_px: int = T.LEAST) -> dict:
    """一枚（一つの立体）の中の物を、全部測る。"""
    v, miss = _grey(p)
    see = ~miss
    if not see.any():
        raise LedgerError(phrase("{0}：値のある画素がありません", p.name))
    sigma = T.noise_of(v, see)
    lab = T.split(v, miss if miss.any() else None, sigma, apart)
    count = np.bincount(lab.ravel())
    ids = [n for n in range(1, len(count)) if count[n] >= least_px]
    rows = [T.measure(v, lab, n, sigma, p.spacing) for n in ids[:HOLD]]
    return {"rows": rows, "labels": lab, "noise": sigma, "left_out": len(count) - 1 - len(rows), "values": v, "missing": miss}


def _same_light(old: list, now: list, pairs: dict) -> tuple[float, float, bool, float]:
    """露出などの全体の違い（倍, 足し, 言い切れるか, 合わせ方の誤差）。同じ物どうしの値のうち、一番多くが乗る一本の線。乗らない物は、その物が変わった。"""
    a, b = {r["no"]: r for r in old}, {r["no"]: r for r in now}
    x, y = (np.float64([d[k]["value"] for k in ks]) for d, ks in ((b, list(pairs)), (a, list(pairs.values()))))
    if len(x) < 2:
        return 1., 0., False, 0.
    near = 4 * np.float64([np.hypot(b[i]["value_error"], a[j]["value_error"]) for i, j in pairs.items()]) + .004 * max(float(np.ptp(y)), 1e-9)
    lines = [(1., 0.)]
    for i in range(min(len(x), 40)):
        for j in range(i):
            if abs(x[i] - x[j]) > 5 * (near[i] + near[j]):
                k = (y[i] - y[j]) / (x[i] - x[j])
                if .2 < k < 5:
                    lines.append((k, y[i] - k * x[i]))
    on = [(np.abs(k * x + c - y) < near) for k, c in lines]
    hits = [int(o.sum()) for o in on]
    best = int(np.argmax(hits))                               # 同点なら「違いなし」が先
    if best == 0:
        return 1., 0., hits[0] >= 3 or hits[0] == len(x), 0.
    if hits[best] < 3 or hits[best] <= hits[0]:
        return 1., 0., False, 0.
    k, c = np.polyfit(x[on[best]], y[on[best]], 1)
    return float(k), float(c), True, max(float(np.sqrt(np.mean((k * x[on[best]] + c - y[on[best]]) ** 2))), .001 * float(np.ptp(y)))


class _Laid:
    """一枚を、最初の絵の場所へ重ねた物：labels 物の番号・values 値（どちらも最初の場所で）・told 答えに書く重ね方・err 誤差 px・size 写りの大きさの倍・M 重ね方"""

    def __init__(self, got, first, before, late: bool, name):
        self.labels, self.values, self.told, self.err, self.size, self.M, self.shift = got["labels"], got["values"], None, 0., 1., np.eye(2, 3), None
        if first is None:
            return
        if got["labels"].ndim == 3:
            self._solid(got, first)
        else:
            self._flat(got, first, before, late, name)

    def _solid(self, got, first) -> None:
        s, err = shift(first["values"], got["values"])
        sure = np.isfinite(err) and err < 1
        if not sure or np.linalg.norm(s) < max(4 * err, .03):
            s, how = np.zeros(3), "そのまま" if sure else "確かめられない"
        else:
            how = "重ねた"
        self.told = {"how": how, "shift": [round(float(q), 3) for q in s], "error_px": round(err, 3) if np.isfinite(err) else None}
        self.err, self.shift = min(err, 1.), s
        self.labels = ndimage.shift(got["labels"], s, order=0, mode="constant")
        self.values = ndimage.shift(got["values"], s, order=1, mode="nearest") if s.any() else got["values"]

    def _flat(self, got, first, before, late, name) -> None:
        laid = AL.align(first["values"], got["values"], first["missing"], got["missing"])
        M, err, told = laid.M, min(laid.error, 1.), {**laid.told, "with": "最初"}
        if laid.how == "確かめられない" and first["values"].shape != got["values"].shape:
            raise LedgerError(phrase("{0}：最初の画像と位置を合わせられません", name))
        if late and before["raw"]["values"].shape == got["values"].shape:                 # 最初から変わり過ぎた時は、一つ前の方がよく合う
            near = AL.align(before["raw"]["values"], got["values"], before["raw"]["missing"], got["missing"])
            if near.how != "確かめられない" and (laid.how == "確かめられない" or near.agree > laid.agree + .005):
                M = (np.vstack([before["laid"].M, [0, 0, 1]]) @ np.vstack([near.M, [0, 0, 1]]))[:2]
                err = float(np.hypot(near.error, before["err"]))
                told = {**AL.Laid(M, "そのまま" if np.allclose(M, np.eye(2, 3)) else "重ねた", err, near.agree).told, "with": "一つ前"}
        self.M, self.err, self.told, self.size = M, err, told, float(np.hypot(M[0, 0], M[1, 0]))
        h, w = first["labels"].shape
        self.labels = cv2.warpAffine(got["labels"].astype(np.float32), M, (w, h), flags=cv2.INTER_NEAREST).astype(np.int32)
        self.values = cv2.warpAffine(got["values"].astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def at(self, p):
        """この絵の場所 p が、最初の絵のどこか"""
        if self.labels.ndim == 3:
            return np.float64(p) if self.shift is None else np.float64(p) + self.shift
        return np.float64(p) if self.told is None else (self.M[:, :2] @ np.float64(p)[::-1] + self.M[:, 2])[::-1]


def _rows(rows, laid, spacing) -> list[dict]:
    """測った物を、最初の絵の場所で言い直す。実寸が分からない時は、写りの大きさの違いも、最初の絵の画素に直す"""
    dim, k, now = laid.labels.ndim, laid.size, []
    for r in rows:
        q = {**r, "at": [round(float(c), 3) for c in laid.at(r["at"])]}
        if k != 1. and spacing is None:
            q.update(size=r["size"] * k ** dim, size_error=r["size_error"] * k ** dim, diameter=r["diameter"] * k, diameter_error=r["diameter_error"] * k)
        now.append(q)
    return now


def _drift(now, old, same, err) -> float:
    """物の半分以上がそろって動いて見える時は、位置合わせのずれかもしれない。その分を足した誤差（px）"""
    old, new = {r["no"]: r for r in old}, {q["no"]: q for q in now}
    ways = [float(np.linalg.norm(np.subtract(new[i]["at"], old[j]["at"]))) for i, j in same.items() if not new[i]["edge"] and not old[j]["edge"]]
    return float(np.hypot(err, min(median(ways), 1.))) if len(ways) >= 3 else err


class _Book:
    """台帳：things 番号 → その物の行と出来事"""

    def __init__(self):
        self.things: dict = {}
        self.last_no = 0

    def _again(self, r, t, taken):
        """前に消えた物が、同じ所・同じような値で戻って来たなら、その番号"""
        far = abs(r["value"] - (r["around"] if r["around"] is not None else 0))
        return next((n for n, e in self.things.items() if (e["last"] < t - 1 or e["state"] in ("消えた", "境に入った")) and n not in taken
                     and np.linalg.norm(np.subtract(e["rows"][-1]["at"], r["at"])) < .5 * r["diameter"] and abs(e["rows"][-1]["value"] - r["value"]) < .3 * far), None)

    def number(self, now, links, before, t) -> dict:
        """この絵の中の番号 → 台帳の番号。続いている物は同じ番号、戻って来た物も前の番号、ほかは新しい番号"""
        own = {b: before["own"][a] for b, a in links["pairs"].items()}
        for b in links["new"] + links["edge_new"] + list(links["parted"]):
            back = self._again(next(q for q in now if q["no"] == b), t, own.values()) if t else None
            if back is None:
                self.last_no += 1
            own[b] = back or self.last_no
        return own

    def write(self, now, own, links, before, t, time, err) -> None:
        """一枚の分の、行と出来事を書き足す"""
        say = lambda n, what: self.things[n]["events"].append({"time": time, "say": [what]})                  # noqa: E731
        for q in now:
            n = own[q["no"]]
            if n not in self.things:
                self.things[n] = {"no": n, "since": t, "last": t, "state": "ある", "rows": [], "events": []}
                if t:
                    whose = links["parted"].get(q["no"])
                    say(n, phrase("{0} 番から分かれた", before["own"][whose]) if whose else EDGE if q["no"] in links["edge_new"] else "新しく現れた")
            else:
                e = self.things[n]
                back = {"消えた": ["また現れた"], "境に入った": [EDGE]}.get(e["state"], [])
                step, whole = T.changed(e["rows"][-1], q, err), T.changed(e["rows"][0], q, err)
                e["events"].append({"time": time, "from_before": step, "from_first": whole, "say": back + step["say"], "say_from_first": whole["say"]})
            e = self.things[n]
            e["rows"].append({"time": time, **{k: v for k, v in q.items() if k != "no"}})
            e["last"], e["state"] = t, "ある"
        for how, what, state in (("gone", "消えた", "消えた"), ("edge_gone", EDGE, "境に入った")):
            for a in links[how]:
                n = before["own"][a]
                self.things[n]["state"] = state
                say(n, what)
        for a, b in links["joined"].items():
            n = before["own"][a]
            self.things[n]["state"] = "くっついた"
            say(n, phrase("{0} 番にくっついた", own[b]))


def _check(series) -> bool:
    """混ぜられない組み合わせを断る。→ 立体か"""
    if len(series) < 2:
        raise LedgerError("比べるには、2 つ以上要ります")
    solid = [isinstance(p, Volume) for p in series]
    if any(solid) != all(solid):
        raise LedgerError("平面と立体は、混ぜられません")
    if len({p.unit for p in series if p.unit}) > 1:
        raise LedgerError("値の単位が違う物が混ざっています")
    return solid[0]


def follow(series: list, names: list | None = None, apart: float = 5., light: str = "auto") -> dict:
    """古い順に並べた絵（または立体）の台帳。light：auto は、単位の分かる絵の値を合わせない。"""
    solid, names = _check(series), names or [p.name for p in series]
    book, first, times, before = _Book(), None, [], None
    for t, p in enumerate(series):
        got = things_in(p, apart)
        laid = _Laid(got, first, before, t > 1, names[t])
        first, err, seen, lab = first or got, laid.err, laid.values, got["labels"]
        now = _rows(got["rows"], laid, p.spacing)
        k, plus, sure = 1., 0., True                          # 全体の明るさの違い（倍・足し）と、言い切れるか
        links = {"pairs": {}, "parted": {}, "joined": {}, "gone": [], "edge_gone": [], "edge_new": [], "new": [r["no"] for r in now]}
        if t:
            same = T.match(before["labels"], laid.labels, before["rows"], now)["pairs"]
            err = _drift(now, before["rows"], same, err)
            if laid.size != 1. and p.spacing is None:
                for q in now:
                    q["size_error"] = float(np.hypot(q["size_error"], lab.ndim * err / (.5 * float(np.hypot(*lab.shape))) * q["size"]))
            if light != "keep" and not (light == "auto" and p.unit):
                k, plus, sure, off = _same_light(before["rows"], now, same)
                for q in now:
                    q.update(value=digits(q["value"] * k + plus), value_error=float(np.hypot(q["value_error"] * k, off)), around=None if q["around"] is None else q["around"] * k + plus)
            seen = seen * k + plus if (k, plus) != (1., 0.) else seen
            links = T.match(before["labels"], laid.labels, before["rows"], now, (before["values"], seen) if before["values"].shape == seen.shape else None)
        own = book.number(now, links, before or {"own": {}}, t)
        book.write(now, own, links, before, t, names[t], err)
        times.append({"time": names[t], "place": laid.told, "light": {"times": round(k, 5), "plus": digits(plus), "sure": sure}, "noise": digits(got["noise"], 5), "things": len(now), "left_out": got["left_out"],
                      "_labels": np.asarray([0] + [own.get(n, 0) for n in range(1, int(lab.max()) + 1)], np.int32)[lab]})
        before = {"labels": laid.labels, "values": seen, "rows": now, "own": own, "raw": got, "laid": laid, "err": err}
    notes = [phrase("{0}：{1}", n, x) for n, p in zip(names, series) for x in p.notes]
    notes += [phrase("{0}：全体の明るさの違いか、物の値の変化か、分けられない", x["time"]) for x in times if not x["light"]["sure"]]
    if solid:
        notes.append("立体は、平行のずれだけを合わせている。回った時の位置は当てにならない")
    return {"dimensions": 3 if solid else 2, "unit": next((p.unit for p in series if p.unit), None), "spacing_mm": series[0].spacing, "times": times, "things": list(book.things.values()), "notes": notes}
