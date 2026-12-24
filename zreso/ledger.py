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
from .read import Picture
from .volume import Volume, shift
from .say import phrase

HOLD = 200                   # 一度に測る物の上限

EDGE = "境の分かれ方だけの違い（物の出入りに数えない）"


class LedgerError(ValueError):
    pass


def _grey(p):
    if isinstance(p, Volume):
        return p.values, np.zeros(p.values.shape, bool) if p.missing is None else p.missing
    if p.colours == "色と透け":
        raise LedgerError(phrase("{0}：透けのある絵の番号付けは、まだできません", p.name))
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


def follow(series: list, names: list | None = None, apart: float = 5., light: str = "auto") -> dict:
    """古い順に並べた絵（または立体）の台帳。light：auto は、単位の分かる絵の値を合わせない。"""
    if len(series) < 2:
        raise LedgerError("比べるには、2 つ以上要ります")
    solid = [isinstance(p, Volume) for p in series]
    if any(solid) != all(solid):
        raise LedgerError("平面と立体は、混ぜられません")
    if len({p.unit for p in series if p.unit}) > 1:
        raise LedgerError("値の単位が違う物が混ざっています")
    names = names or [p.name for p in series]
    book: dict = {}
    first, last_no, times, before = None, 0, [], None
    for t, p in enumerate(series):
        got = things_in(p, apart)
        lab, rows = got["labels"], got["rows"]
        dim, told, err, size = lab.ndim, None, 0., 1.
        to_first = lambda at: np.float64(at)                                              # noqa: E731
        if first is None:
            first = got
            seen, seen_values = lab, got["values"]
        elif all(solid):
            s, err = shift(first["values"], got["values"])
            sure = np.isfinite(err) and err < 1
            if not sure or np.linalg.norm(s) < max(4 * err, .03):
                s, how = np.zeros(3), "そのまま" if sure else "確かめられない"
            else:
                how = "重ねた"
            told = {"how": how, "shift": [round(float(q), 3) for q in s], "error_px": round(err, 3) if np.isfinite(err) else None}
            err = min(err, 1.)
            to_first = lambda at, s=s: np.float64(at) + s                                 # noqa: E731
            seen = ndimage.shift(lab, s, order=0, mode="constant")                        # 番号の絵を、最初の場所へ
            seen_values = ndimage.shift(got["values"], s, order=1, mode="nearest") if s.any() else got["values"]
        else:
            laid = AL.align(first["values"], got["values"], first["missing"], got["missing"])
            told, err = laid.told, min(laid.error, 1.)
            if laid.how == "確かめられない" and first["values"].shape != got["values"].shape:
                raise LedgerError(phrase("{0}：最初の絵と位置を合わせられません", names[t]))
            M, told["with"] = laid.M, "最初"
            if t > 1 and before["raw"]["values"].shape == got["values"].shape:            # 最初から変わり過ぎた時は、一つ前の方がよく合う
                near = AL.align(before["raw"]["values"], got["values"], before["raw"]["missing"], got["missing"])
                if near.how != "確かめられない" and (laid.how == "確かめられない" or near.agree > laid.agree + .005):
                    M = (np.vstack([before["M"], [0, 0, 1]]) @ np.vstack([near.M, [0, 0, 1]]))[:2]
                    err = float(np.hypot(near.error, before["err"]))
                    told = {**AL.Laid(M, "そのまま" if np.allclose(M, np.eye(2, 3)) else "重ねた", err, near.agree).told, "with": "一つ前"}
            size = float(np.hypot(M[0, 0], M[1, 0]))
            to_first = lambda at, M=M: (M[:, :2] @ np.float64(at)[::-1] + M[:, 2])[::-1]  # noqa: E731
            h, w = first["labels"].shape
            seen = cv2.warpAffine(lab.astype(np.float32), M, (w, h), flags=cv2.INTER_NEAREST).astype(np.int32)
            seen_values = cv2.warpAffine(got["values"].astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        now = []
        for r in rows:
            q = {**r, "at": [round(float(c), 3) for c in to_first(r["at"])]}
            if size != 1. and p.spacing is None:                                          # 実寸が分からない時は、写りの大きさの違いを最初の絵の画素に直す
                q.update(size=r["size"] * size ** dim, size_error=r["size_error"] * size ** dim, diameter=r["diameter"] * size, diameter_error=r["diameter_error"] * size)
            now.append(q)
        times_, plus, sure_light = 1., 0., True
        same = T.match(before["labels"], seen, before["rows"], now)["pairs"] if t else {}
        if t:                                                 # 物の半分以上がそろって動いて見える時は、位置合わせのずれかもしれない。その分を誤差に足す
            old, new = {r["no"]: r for r in before["rows"]}, {q["no"]: q for q in now}
            ways = [float(np.linalg.norm(np.subtract(new[i]["at"], old[j]["at"]))) for i, j in same.items() if not new[i]["edge"] and not old[j]["edge"]]
            if len(ways) >= 3:
                err = float(np.hypot(err, min(np.median(ways), 1.)))
            if size != 1. and p.spacing is None:
                for q in now:
                    q["size_error"] = float(np.hypot(q["size_error"], dim * err / (.5 * float(np.hypot(*lab.shape))) * q["size"]))
        if t and light != "keep" and not (light == "auto" and p.unit):
            times_, plus, sure_light, off = _same_light(before["rows"], now, same)
            for q in now:
                q.update(value=round(q["value"] * times_ + plus, 4), value_error=float(np.hypot(q["value_error"] * times_, off)), around=None if q["around"] is None else q["around"] * times_ + plus)
        if t == 0:
            links = {"pairs": {}, "parted": {}, "joined": {}, "gone": [], "new": [r["no"] for r in rows]}
            own = {r["no"]: k + 1 for k, r in enumerate(rows)}
            last_no = len(rows)
        else:
            seen_values = seen_values * times_ + plus if (times_, plus) != (1., 0.) else seen_values
            links = T.match(before["labels"], seen, before["rows"], now, (before["values"], seen_values) if before["values"].shape == seen_values.shape else None)
            own = {b: before["own"][a] for b, a in links["pairs"].items()}
            for b in links["new"] + links["edge_new"] + list(links["parted"]):
                r = next(q for q in now if q["no"] == b)
                back = [n for n, e in book.items() if e["last"] < t - 1 or e["state"] in ("消えた", "境に入った")
                        if n not in own.values() and np.linalg.norm(np.subtract(e["rows"][-1]["at"], r["at"])) < .5 * r["diameter"]
                        and abs(e["rows"][-1]["value"] - r["value"]) < .3 * abs(r["value"] - (r["around"] if r["around"] is not None else 0))]
                if back:
                    own[b] = back[0]
                else:
                    last_no += 1
                    own[b] = last_no
        for q in now:
            n = own[q["no"]]
            event = []
            if n not in book:
                book[n] = {"no": n, "since": t, "last": t, "state": "ある", "rows": [], "events": []}
                if t:
                    whose = links["parted"].get(q["no"])
                    event = [phrase("{0} 番から分かれた", before['own'][whose]) if whose else EDGE if q["no"] in links["edge_new"] else "新しく現れた"]
            else:
                e = book[n]
                if e["state"] in ("消えた", "境に入った"):
                    event = ["また現れた" if e["state"] == "消えた" else EDGE]
                step, whole = T.changed(e["rows"][-1], q, err), T.changed(e["rows"][0], q, err)
                e["events"].append({"time": names[t], "from_before": step, "from_first": whole, "say": event + step["say"], "say_from_first": whole["say"]})
                event = []
            e = book[n]
            if event:
                e["events"].append({"time": names[t], "say": event})
            e["rows"].append({"time": names[t], **{k: v for k, v in q.items() if k != "no"}})
            e["last"], e["state"] = t, "ある"
        if t:
            for a in links["gone"] + links["edge_gone"]:
                n = before["own"][a]
                book[n]["state"] = "消えた" if a in links["gone"] else "境に入った"
                book[n]["events"].append({"time": names[t], "say": ["消えた" if a in links["gone"] else EDGE]})
            for a, b in links["joined"].items():
                n = before["own"][a]
                book[n]["state"] = "くっついた"
                book[n]["events"].append({"time": names[t], "say": [phrase("{0} 番にくっついた", own[b])]})
        times.append({"time": names[t], "place": told, "light": {"times": round(times_, 5), "plus": round(plus, 4), "sure": sure_light}, "noise": round(got["noise"], 5), "things": len(rows), "left_out": got["left_out"]})
        before = {"labels": seen, "values": seen_values, "rows": now, "own": own, "raw": got, "M": np.eye(2, 3) if t == 0 or all(solid) else M, "err": err}
        times[-1]["_labels"] = np.asarray([0] + [own.get(n, 0) for n in range(1, int(lab.max()) + 1)], np.int32)[lab]
    dims = 3 if solid[0] else 2
    return {"dimensions": dims, "unit": next((p.unit for p in series if p.unit), None), "spacing_mm": series[0].spacing, "times": times, "things": list(book.values()),
            "notes": [phrase("{0}：{1}", n, x) for n, p in zip(names, series) for x in p.notes] + [phrase("{0}：全体の明るさの違いか、物の値の変化か、分けられない", x['time']) for x in times if not x["light"]["sure"]] + (["立体は、平行のずれだけを合わせている。回った時の位置は当てにならない"] if dims == 3 else [])}
