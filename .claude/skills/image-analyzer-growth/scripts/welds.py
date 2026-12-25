"""溶接と鋳物の X 線写真に似せた絵で、「良品の範囲から外れた傷」を見つける・長さと幅と面積を測る、を確かめる台。

    python welds.py make <素材フォルダ> [--seed 1] [--goods 10] [--count 16] [--clean 6]
    python welds.py learn <素材フォルダ> <zreso の場所>               良品の台帳を、種類ごとに作る
    python welds.py run  <素材フォルダ> <zreso の場所> [-o 結果.json]

値は、線の強さ（薄い所・穴ほど大きい）。画素の間隔 .1 mm、16 bit。
溶接（一本ずつ違う）：帯の幅と盛り上がり・波模様（うろこ）・縁のうねり・裏の盛り・飛び散った粒・傾き ±1 度・線の量 ±10 %。
　傷：気孔（丸）・気孔の群れ・割れ（細く曲がった線、縦と横）・溶け込み不足（まっすぐな線）・スラグ（いびつな細長）・アンダーカット（帯の縁の溝）
鋳物（同じ設計、出来が少しずつ違う）：板・リブ・穴・ボス、厚みのゆるいむら・肌の粗さ・置き方のずれ。
　傷：ガスの泡（丸）・引け巣（枝分かれした、いびつな穴の集まり）・混ざり物（濃い）
強さ peak は、傷の明るさの差 ÷ その場所の雑音（1 画素）。強さ・大きさ・場所は、いつもの作りの揺れの中に置く。
本物の写真の代わりにはならない。仕組みが働くかを見るための、最初のふるい。
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HIGH, WIDE, PX = 400, 640, .1                                # 画素、画素、mm
FINE = 4                                                     # 傷を描く細かさ（1 画素を何分割）
MU = .1                                                      # 1 mm 厚くなると、線がこの割合だけ弱まる
FULL, NOISE = 30000., .007                                   # 板の所の値と、雑音（値の割合）
SOFT = 1.15                                                  # px：線源と受け側のぼけ
NEAR = 5
KINDS = {"溶接": ("気孔", "気孔の群れ", "割れ", "溶け込み不足", "スラグ", "アンダーカット"), "鋳物": ("ガスの泡", "引け巣", "混ざり物")}


def _smooth(rng, n, far, size):
    """なだらかに揺れる線（n 点）"""
    v = cv2.GaussianBlur(rng.normal(0, 1, (1, n + 8 * int(far))).astype(np.float32), (0, 0), far)[0, 4 * int(far):4 * int(far) + n]
    return size * (v - v.mean()) / (v.std() + 1e-9)


def _field(rng, far, size):
    v = cv2.GaussianBlur(rng.normal(0, 1, (HIGH, WIDE)).astype(np.float32), (0, 0), far)
    return size * v / (v.std() + 1e-9)


def weld(rng):
    """(厚み mm, 場所を言うための物)。帯は横向き"""
    y, x = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    turn = np.radians(rng.normal(0, .6))
    mid = HIGH / 2 + rng.normal(0, 6) + (x - WIDE / 2) * np.tan(turn) + _smooth(rng, WIDE, 60, 2.)[None]
    half = np.stack([rng.normal(66, 5) + _smooth(rng, WIDE, 30, 2.5) + _smooth(rng, WIDE, 7, .8) for _ in range(2)])
    d = y - mid
    u = np.where(d < 0, -d / half[0][None], d / half[1][None])                      # 帯の縁で 1
    crown = rng.normal(2., .25) * np.sqrt(np.clip(1 - u ** 2, 0, None)) * (1 + .05 * _smooth(rng, WIDE, 40, 1.)[None])
    # うろこ：ならぶ間隔も深さも、一つずつ違う弓形
    at, wave, line = rng.uniform(-20, 0), np.zeros_like(crown), x + 26 * u ** 2
    while at < WIDE + 40:
        wide = rng.uniform(3., 5.)
        wave += rng.normal(.1, .035) * np.exp(-((line - at) / wide) ** 2 / 2)
        at += rng.uniform(9, 17)
    root = rng.normal(.9, .15) * np.exp(-((d - rng.normal(0, 4)) / (rng.normal(22, 2) * (1 + .1 * _smooth(rng, WIDE, 12, 1.)[None]))) ** 4)
    t = 10 + .03 * _field(rng, 90, 1.) + np.where(u < 1, crown + wave * (1 - u ** 4), 0) + root
    for _ in range(rng.poisson(5)):                          # 飛び散った粒（厚い）
        cx, cy, r = rng.uniform(10, WIDE - 10), mid[0].mean() + rng.choice([-1, 1]) * rng.uniform(85, 170), rng.uniform(3, 7)
        q = 1 - ((x - cx) ** 2 + (y - cy) ** 2) / r ** 2
        t += .9 * PX * r * np.sqrt(np.clip(q, 0, None))
    return t, {"mid": mid[0], "half": half}


def casting(rng):
    """同じ設計。置き方 ±3 px・±.8 度、厚みのゆるいむら、肌の粗さ"""
    y, x = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    a = np.radians(rng.normal(0, .5))
    p, q = x - WIDE / 2 - rng.normal(0, 2), y - HIGH / 2 - rng.normal(0, 2)
    u, v = np.cos(a) * p + np.sin(a) * q, -np.sin(a) * p + np.cos(a) * q
    edge = lambda s, w=1.6: 1 / (1 + np.exp(-s / w * 2.2))                                 # noqa: E731
    body = edge(275 - np.abs(u)) * edge(165 - np.abs(v))
    t = 8. * body
    for c in (-150, 0, 150):
        t += 3. * edge(9 - np.abs(u - c), 2.5) * body                                      # リブ
    t += 2.5 * edge(8 - np.abs(v - 60), 2.5) * body
    for cx, cy in ((-215, -110), (215, -110), (-215, 115), (215, 115)):
        r = np.hypot(u - cx, v - cy)
        t += 5. * edge(30 - r, 2.) - (t + 5. * edge(30 - r, 2.)) * edge(13 - r)            # ボスと、その穴
    t += 4. * edge(38 - np.hypot(u - 70, v + 60), 3.)
    skin = _field(rng, 2.2, .045) + _field(rng, 9, .05) + _field(rng, 60, .12)
    return t + skin * body, {"body": (body > .98).astype(np.uint8)}


# ───────── 傷：細かい網（1 画素を FINE 分割）に、減った厚み mm を描く

def _pore(L, cx, cy, r):
    """球の穴。r は px"""
    f = FINE
    y0, y1, x0, x1 = (int(v) for v in (max(0, (cy - r) * f - 2), (cy + r) * f + 3, max(0, (cx - r) * f - 2), (cx + r) * f + 3))
    y, x = np.mgrid[y0:min(y1, L.shape[0]), x0:min(x1, L.shape[1])].astype(np.float32)
    s = 1 - (((x + .5) / f - .5 - cx) ** 2 + ((y + .5) / f - .5 - cy) ** 2) / r ** 2
    L[y0:y1, x0:x1] = np.maximum(L[y0:y1, x0:x1], 2 * r * PX * np.sqrt(np.clip(s, 0, None)))


def _stroke(L, xy, wide, deep):
    """点の列に沿った溝。wide は px、deep は点ごとの深さ mm"""
    P = np.int32(np.round((np.float64(xy) + .5) * FINE * 16 - 8))
    for a, b, d in zip(P[:-1], P[1:], deep):
        lo, hi = np.minimum(a, b) // 16 - int(wide * FINE) - 3, np.maximum(a, b) // 16 + int(wide * FINE) + 4
        x0, y0 = np.maximum(lo, 0)
        x1, y1 = np.minimum(hi, (L.shape[1], L.shape[0]))
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.line(m, (int(a[0]) - x0 * 16, int(a[1]) - y0 * 16), (int(b[0]) - x0 * 16, int(b[1]) - y0 * 16), 255, max(1, int(round(wide * FINE))), cv2.LINE_8, 4)
        L[y0:y1, x0:x1] = np.maximum(L[y0:y1, x0:x1], m / 255. * float(d))


def _path(rng, cx, cy, way, long, shake):
    """長さ long px の、少し曲がった線（1 px おき）"""
    n = max(6, int(long))
    way = way + np.cumsum(rng.normal(0, shake, n)) * .5
    s = np.stack([np.cumsum(np.cos(way)), np.cumsum(np.sin(way))], 1)
    return s - s.mean(0) + (cx, cy)


def flaw(rng, kind, info, base):
    """一つの傷：(減った厚み mm の絵（細かい網）, 答え)。強さは後で合わせる"""
    L = np.zeros((HIGH * FINE, WIDE * FINE), np.float32)
    told = {"kind": kind}
    if kind in KINDS["溶接"]:
        cx = rng.uniform(60, WIDE - 60)
        k = int(cx)
        mid, up, low = info["mid"][k], info["half"][0][k], info["half"][1][k]
        cy = mid + rng.uniform(-.75 * up, .75 * low)
    else:
        room = np.uint8(cv2.erode(info["body"], np.ones((41, 41), np.uint8)))
        ys, xs = np.nonzero(room)
        i = int(rng.integers(0, len(ys)))
        cx, cy = float(xs[i]) + rng.uniform(0, 1), float(ys[i]) + rng.uniform(0, 1)
    if kind in ("気孔", "ガスの泡"):
        _pore(L, cx, cy, rng.uniform(2., 8.))
    elif kind == "混ざり物":
        _pore(L, cx, cy, rng.uniform(2., 6.))
    elif kind == "気孔の群れ":
        for _ in range(int(rng.integers(5, 10))):
            _pore(L, cx + rng.normal(0, 11), cy + rng.normal(0, 9), rng.uniform(1.5, 3.2))
    elif kind == "割れ":
        long, wide = rng.uniform(35, 150), rng.uniform(.4, 1.8)
        P = _path(rng, cx, cy, 0. if rng.random() < .65 else np.pi / 2, long, .22)
        P = P[(P[:, 0] > 5) & (P[:, 0] < WIDE - 6)]
        t = np.linspace(0, 1, len(P))
        _stroke(L, P, wide, np.clip(4 * np.minimum(t, 1 - t) + .35, 0, 1) * (1 + .15 * _smooth(rng, len(P), 5, 1.)))
        told.update(length=float((1 - 2 * .0375) * np.hypot(*np.diff(P, axis=0).T).sum() + wide), width=float(wide))      # 端は薄い。濃さが半分になる所から所まで
    elif kind == "溶け込み不足":
        long, wide = rng.uniform(80, 260), rng.uniform(2., 6.)
        x = np.arange(max(8, cx - long / 2), min(WIDE - 9, cx + long / 2))
        P = np.stack([x, np.interp(x, np.arange(WIDE), info["mid"]) + rng.normal(0, 3) + _smooth(rng, len(x), 20, .5)], 1)
        _stroke(L, P, wide, np.ones(len(P)))
        told.update(length=float(np.hypot(*np.diff(P, axis=0).T).sum() + wide), width=float(wide))
    elif kind == "アンダーカット":
        long, wide, side = rng.uniform(40, 160), rng.uniform(3., 7.), int(rng.integers(0, 2))
        x = np.arange(max(8, cx - long / 2), min(WIDE - 9, cx + long / 2))
        P = np.stack([x, np.interp(x, np.arange(WIDE), info["mid"] + (-1, 1)[side] * (info["half"][side] + wide * .3))], 1)
        t = np.linspace(0, 1, len(P))
        _stroke(L, P, wide, np.clip(5 * np.minimum(t, 1 - t) + .4, 0, 1))
        told.update(length=float((1 - 2 * .02) * np.hypot(*np.diff(P, axis=0).T).sum() + wide), width=float(wide))
    elif kind == "スラグ":
        P = _path(rng, cx, cy, rng.normal(0, .3), rng.uniform(14, 55), .3)
        w = rng.uniform(3., 7.)
        for p, q in zip(P, w * (1 + .3 * _smooth(rng, len(P), 3, 1.))):
            _pore(L, *p, max(1., q / 2))
        L = np.float32(L > 0) * (.7 + .3 * L / (L.max() + 1e-9))
    elif kind == "引け巣":
        for _ in range(int(rng.integers(3, 6))):
            P = _path(rng, cx + rng.normal(0, 5), cy + rng.normal(0, 5), rng.uniform(0, 6.3), rng.uniform(10, 28), .5)
            _stroke(L, P, rng.uniform(1.5, 4.), np.clip(.5 + .3 * _smooth(rng, len(P), 4, 1.), .2, 1))
    return L, told


def picture(rng, what, kinds=(), strength=(2., 14.)):
    """(16 bit の絵, 答え)"""
    t, info = (weld if what == "溶接" else casting)(rng)
    soft = lambda v: cv2.GaussianBlur(np.float32(v), (0, 0), SOFT)                         # noqa: E731
    clean = FULL * np.exp(-MU * (t - 10))
    truth, L = [], np.zeros_like(t)
    for kind in kinds:
        for _ in range(60):
            fine, told = flaw(rng, kind, info, t)
            one = cv2.resize(fine, (WIDE, HIGH), interpolation=cv2.INTER_AREA)
            m = one > 0
            if not m.any() or any((cv2.dilate(np.uint8(m), np.ones((31, 31), np.uint8)) > 0)[q["_m"]].any() for q in truth):
                continue
            change = soft(clean * (np.exp(MU * one) - 1))
            top = float(np.quantile(change[change > .5 * change.max()], .5))
            peak = float(np.exp(rng.uniform(*np.log(strength))))
            here = float(clean[m].mean()) * NOISE
            k = min(peak * here / top, 6. / max(float(one.max()), 1e-6))                    # 抜ける厚みは 6 mm まで
            one = one * k * (-1 if kind == "混ざり物" else 1)
            ys, xs = np.nonzero(m)
            solid = np.float32(fine > 0).reshape(HIGH, FINE, WIDE, FINE).mean((1, 3))
            told.update(at=[float((xs * solid[m]).sum() / solid[m].sum()), float((ys * solid[m]).sum() / solid[m].sum())], box=[int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], area=float(solid.sum()), peak=float(k * top / here), _m=m)
            truth.append(told)
            L += one
            break
    v = soft(clean * np.exp(MU * L))
    v = v * (1 + .04 * _field(rng, 150, 1.)) * rng.uniform(.9, 1.1)                         # まわり込んだ線のむらと、線の量
    v = v + rng.normal(0, 1, v.shape) * NOISE * np.sqrt(np.maximum(v, 1) * FULL)
    for q in truth:
        q.pop("_m")
    return np.uint16(np.clip(np.rint(v), 0, 65535)), truth


def make(folder, seed, goods, count, clean):
    folder.mkdir(parents=True)
    rows, good = [], {}
    for w, what in enumerate(KINDS):
        good[what] = []
        for i in range(goods):
            good[what].append(f"good_{w}_{i:02d}.png")
            cv2.imencode(".png", picture(np.random.default_rng([seed, w, 0, i]), what)[0])[1].tofile(folder / good[what][-1])
        for i in range(count + clean):
            rng = np.random.default_rng([seed, w, 1, i])
            many = KINDS[what]
            kinds = [many[(i + k * (1 + i // len(many))) % len(many)] for k in range(2 if what == "溶接" else 1 + i % 2)] if i < count else []
            v, truth = picture(rng, what, kinds)
            name = f"test_{w}_{i:02d}.png"
            cv2.imencode(".png", v)[1].tofile(folder / name)
            rows.append({"no": len(rows), "what": what, "test": name, "truth": truth})
    (folder / "truth.json").write_text(json.dumps({"goods": good, "rows": rows, "spacing_mm": PX}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{folder}：{'・'.join(f'{k} 良品 {len(v)}' for k, v in good.items())}・調べる絵 {len(rows)}（傷 {sum(len(r['truth']) for r in rows)} 個）")


# ───────── 測る

def _learn(job):
    folder, zreso, what, names = job
    sys.path.insert(0, zreso)
    cv2.setNumThreads(1)
    from zreso import normal
    from zreso.read import read
    t = time.perf_counter()
    book = normal.build([read(Path(folder) / n, spacing=PX) for n in names], **({"people": True} if what == "溶接" else {}))
    normal.save(book, Path(folder) / f"goods_{what}_{Path(zreso).name}.npz")
    return f"{what} 良品 {book.count} 枚・{time.perf_counter() - t:.0f} 秒", book.notes


def _one(job):
    folder, zreso, r = job
    sys.path.insert(0, zreso)
    cv2.setNumThreads(1)
    from zreso import normal
    from zreso import fields
    from zreso.compare import compare
    from zreso.read import read
    folder, t = Path(folder), time.perf_counter()
    rules = fields.rules("xray")                                                 # 透かして見た絵の決まり
    try:
        got = compare(normal.load(folder / f"goods_{r['what']}_{Path(zreso).name}.npz"), read(folder / r["test"], spacing=PX), rules)
    except Exception as e:
        got = {"verdict": "比べられない", "why": f"落ちた {type(e).__name__}: {e}", "changes": [], "maybe": []}
    hits, extra = [None] * len(r["truth"]), []
    for sure, many in ((True, got["changes"]), (False, got.get("maybe", []))):
        for c in many:
            x, y, w, h = c["box"]
            on = [k for k, q in enumerate(r["truth"]) if x - NEAR < q["box"][0] + q["box"][2] and q["box"][0] < x + w + NEAR and y - NEAR < q["box"][1] + q["box"][3] and q["box"][1] < y + h + NEAR
                  and w * h <= 6 * (q["box"][2] + 12) * (q["box"][3] + 12)]
            row = {"sure": sure, "kind": c["kind"], "box": c["box"], "strength": round(c["strength"] / got["threshold"], 2), "times_goods": c.get("times_goods"), "size": {k: v for k, v in c.get("size", {}).items() if k in ("area", "width", "length", "diameter", "why", "most", "width_most")},
                   "px": c["px"], "shape": c.get("shape")}
            for k in on:
                if hits[k] is None or (sure, row["strength"]) > (hits[k]["sure"], hits[k]["strength"]):
                    hits[k] = row
            if not on:
                extra.append(row)
    return {**{k: r[k] for k in ("no", "what", "truth")}, "hits": hits, "extra": extra, "error": got.get("why") if got["verdict"] == "比べられない" else None, "place": got.get("place"), "seconds": round(time.perf_counter() - t, 1)}


def tell(rows):
    for what in KINDS:
        mine = [r for r in rows if r["what"] == what]
        if not mine:
            continue
        print(what, "　".join(f"{kind} {sum(bool(h and h['sure']) for t, h in g)}({sum(bool(h) for t, h in g)})/{len(g)}" for kind in KINDS[what] if (g := [(t, h) for r in mine for t, h in zip(r["truth"], r["hits"]) if t["kind"] == kind])),
              "　余計/枚", "・".join(f"{n} {np.mean([sum(e['sure'] for e in r['extra']) for r in q]):.2f}(候補 {np.mean([sum(not e['sure'] for e in r['extra']) for r in q]):.2f})" for n, q in (("傷あり", [r for r in mine if r["truth"]]), ("傷なし", [r for r in mine if not r["truth"]])) if q),
              f"　比べられない {sum(bool(r['error']) for r in mine)}　{np.median([r['seconds'] for r in mine]):.0f} 秒/枚", {r["error"] for r in mine if r["error"]} or "")
        for name in ("area", "length", "width"):
            q = [(t[name], *h["size"][name]) for r in mine for t, h in zip(r["truth"], r["hits"]) if h and name in t and name in h["size"]]
            if q:
                a = np.float64(q)
                e = a[:, 1] / a[:, 0] - 1
                print(f"   {name}：測れた {len(q)}　間違いの中央 {100 * np.median(np.abs(e)):.0f} %（かたより {100 * np.median(e):+.0f} %）　±2 倍に入る {100 * np.mean(np.abs(a[:, 1] - a[:, 0]) <= 2 * a[:, 2]):.0f} %")


def run(folder, zreso, out, jobs, only):
    T = [r for r in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["rows"] if only is None or r["what"] == only]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_one, [(str(folder), str(zreso.resolve()), r) for r in T]))
    tell(rows)
    if out:
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--goods", type=int, default=10); q.add_argument("--count", type=int, default=16); q.add_argument("--clean", type=int, default=6)
    q = s.add_parser("learn"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path); q.add_argument("-o", "--out", type=Path); q.add_argument("--jobs", type=int, default=4); q.add_argument("--only", choices=tuple(KINDS))
    a = p.parse_args()
    if a.do == "make":
        make(a.folder, a.seed, a.goods, a.count, a.clean)
    elif a.do == "learn":
        with ProcessPoolExecutor(2) as ex:
            for line in ex.map(_learn, [(str(a.folder), str(a.zreso.resolve()), k, v) for k, v in json.loads((a.folder / "truth.json").read_text(encoding="utf-8"))["goods"].items()]):
                print(*line)
    else:
        run(a.folder, a.zreso, a.out, a.jobs, a.only)
