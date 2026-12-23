"""間隔の素材と測り方：物どうしの縁から縁まで（things）と、絵の端まで続く二つの縁の間（joint。人が線で場所を言う）

  python gaps.py make <フォルダ> --seed 1 --count 16        things と joint を、それぞれ count 組
  python gaps.py run <フォルダ> <zreso のあるフォルダ> [--by pixels]     pixels：比べる相手（画素を数えるだけ）
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

FINE, SD = 5, 5.
STEPS = (0., 0., 0., .3, .6, 1.2, 2.5)                       # px：間隔をどれだけ変えるか。0 が 4 割


def _field(r, side, wide, high):
    g = cv2.GaussianBlur(np.float32(r.normal(0, 1, (side + 160, side + 160))), (0, 0), wide)
    return high * g / g.std()


def _shot(r, scale=True):
    """撮り方：物の世界 → 絵"""
    k, t = (float(r.uniform(.98, 1.02)) if scale else 1.), float(np.radians(r.uniform(-1.5, 1.5)) if scale else 0.)
    return {"k": k, "t": t, "d": [float(v) for v in r.uniform(-4, 4, 2)], "light": float(r.uniform(.9, 1.1))}


def _world(shape, shot):
    """絵の、細かく割った点ごとの、物の世界での場所"""
    h, w = shape
    y, x = np.meshgrid((np.arange(h * FINE) + .5) / FINE - .5, (np.arange(w * FINE) + .5) / FINE - .5, indexing="ij")
    c = np.float64([w, h]) / 2
    x, y = x - c[0] - shot["d"][0], y - c[1] - shot["d"][1]
    a, b = np.cos(shot["t"]) / shot["k"], np.sin(shot["t"]) / shot["k"]
    return np.float32(a * x + b * y + c[0]), np.float32(-b * x + a * y + c[1])


def _to(p, shot, shape):
    c = np.float64(shape[::-1]) / 2
    q = np.float64(p) - c
    a, b = np.cos(shot["t"]) * shot["k"], np.sin(shot["t"]) * shot["k"]
    return np.stack([a * q[..., 0] - b * q[..., 1], b * q[..., 0] + a * q[..., 1]], -1) + c + shot["d"]


def _cover(d):
    """縁までの距離（内側が正）→ 細かい点の中で、中身が占める割合。点で切ると、水平に近い縁が 1/FINE px の階段になり、答えの方がずれる"""
    return np.clip(d * FINE + .5, 0, 1)


def _finish(v, blur, light, r):
    v = cv2.resize(v, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA)
    return light * (cv2.GaussianBlur(v, (0, 0), blur) + r.normal(0, SD, v.shape))


# ── 物どうし ─────────────────────────────

def _rim(o, t):
    a, p, b, q = o["form"]
    return o["R"] * (1 + a * np.cos(2 * t + p) + b * np.cos(3 * t + q))


def _curve(o):
    t = np.linspace(0, 2 * np.pi, 6000, endpoint=False)
    return np.stack([o["at"][0] + _rim(o, t) * np.cos(t), o["at"][1] + _rim(o, t) * np.sin(t)], 1)


def _near(p, q):
    d, i = cKDTree(q).query(p)
    k = int(d.argmin())
    return float(d[k]), p[k], q[i[k]]


def _apart(a, b, want):
    """b を a から want px 離す（二つの真ん中を結ぶ線にそって）"""
    way = np.subtract(b["at"], a["at"]) / np.hypot(*np.subtract(b["at"], a["at"]))
    lo, hi = 0., 2 * (a["R"] + b["R"]) + want
    for _ in range(26):
        mid = (lo + hi) / 2
        b["at"] = [float(v) for v in np.add(a["at"], way * mid)]
        d = np.subtract(b["at"], a["at"])
        t = np.arctan2(*(_curve(b) - a["at"]).T[::-1])
        cross = (np.hypot(*(_curve(b) - a["at"]).T) < _rim(a, t)).any() or np.hypot(*d) < .5 * (a["R"] + b["R"])
        if cross or _near(_curve(b), _curve(a))[0] < want:
            lo = mid
        else:
            hi = mid
    return b


def _draw(shape, shot, things, ground, blur, r):
    x, y = _world(shape, shot)
    v = cv2.remap(ground, x + 80, y + 80, cv2.INTER_LINEAR)
    for o in things:
        u, w = x - o["at"][0], y - o["at"][1]
        cover = _cover(_rim(o, np.arctan2(w, u)) - np.hypot(u, w))
        inside = cover > 0
        body = np.full(int(inside.sum()), o["tone"], np.float32)
        for gx, gy, wide, high in o["grain"]:
            body += high * np.exp(-((u[inside] - gx) ** 2 + (w[inside] - gy) ** 2) / 2 / wide ** 2)
        v[inside] += body * cover[inside]
    return _finish(v, blur, shot["light"], r)


def things(seed):
    r, shape = np.random.default_rng([91, seed]), (420, 420)
    ground, blur = 1000 + _field(r, 420, 18, 12), float(r.uniform(.6, 1.5))
    shots = [{"k": 1., "t": 0., "d": [0., 0.], "light": 1.}, _shot(r)]
    old, now, rows = [], [], []
    for cy in (108, 312):
        for cx in (108, 312):
            way = float(r.uniform(0, 7))
            pair = [{"at": [cx - s * 26 * np.cos(way), cy - s * 26 * np.sin(way)], "R": float(r.uniform(17, 27)), "tone": float(r.choice([-1, 1]) * r.uniform(60, 150)),
                     "form": [float(r.uniform(.03, .14)), float(r.uniform(0, 7)), float(r.uniform(.02, .06)), float(r.uniform(0, 7))],
                     "grain": [[float(q) for q in (*r.uniform(-18, 18, 2), r.uniform(5, 9), r.normal(0, 8))] for _ in range(4)]} for s in (1, -1)]
            want, step = float(np.exp(r.uniform(np.log(1.2), np.log(25)))), float(r.choice(STEPS) * r.choice([-1, 1]))
            if want + step < 1.:
                step = abs(step)
            before = [dict(o) for o in pair]
            _apart(*before, want)
            after = [dict(o) for o in before]
            if step and r.random() < .4:                      # 片方が太る・痩せる
                after[1]["R"] -= step
            _apart(*after, want + step)
            row = {"step": step, "tones": [o["tone"] for o in pair]}
            for key, group, shot in (("was", before, shots[0]), ("now", after, shots[1])):
                g, p, q = _near(_curve(group[0]), _curve(group[1]))
                row[key] = {"gap": g * shot["k"], "from": _to(p, shot, shape).tolist(), "to": _to(q, shot, shape).tolist(), "at": [_to(o["at"], shot, shape).tolist() for o in group]}
            old, now = old + before, now + after
            rows.append(row)
    return _draw(shape, shots[0], old, ground, blur, r), _draw(shape, shots[1], now, ground, blur, r), {"kind": "things", "blur": blur, "scale": shots[1]["k"], "rows": rows}


# ── 端まで続く縁 ─────────────────────────────

def joint(seed):
    r, shape = np.random.default_rng([92, seed]), (260, 340)
    ground, blur = 1000 + _field(r, 340, 18, 12), float(r.uniform(.6, 1.5))
    shots = [{"k": 1., "t": 0., "d": [0., 0.], "light": 1.}, _shot(r, False)]
    lean, want = float(np.radians(r.uniform(-25, 25))), float(np.exp(r.uniform(np.log(2), np.log(16))))
    step, wedge, tones = float(r.choice(STEPS) * r.choice([-1, 1])), bool(r.random() < .4), [float(v) for v in r.uniform(70, 150, 2)]
    if want + step < 1.:
        step = abs(step)
    waves = [[[float(r.uniform(.4, 2.5)), float(r.uniform(35, 90)), float(r.uniform(0, 7))] for _ in range(2)] for _ in range(2)]
    dots = [[float(r.uniform(20, 320)), float(r.uniform(15, 245)), float(r.uniform(4, 7)), float(r.choice([-1, 1]) * r.uniform(40, 90))] for _ in range(26)]
    c, k, s = np.float64([170, 130]), np.cos(lean), np.sin(lean)
    dots = [d for d in dots if abs(-(d[0] - c[0]) * s + (d[1] - c[1]) * k) > 28]                                                   # 目印は、すき間から離す
    band = 12.

    def edge(which, t, wide, turned):
        q = sum(a * np.sin(t / w + p) for a, w, p in waves[which])
        return -wide / 2 + q if which == 0 else wide / 2 + q + turned * t

    # 人が引いた線：少し斜めで、長さもまちまち。答えは、この線の幅の中の、いちばん狭い所
    slant, far = float(np.radians(r.uniform(-6, 6))), want / 2 + r.uniform(7, 12, 2)
    along = np.float64([np.cos(slant), np.sin(slant)])
    middle = (far[1] - far[0]) / 2 * np.float64([-along[1], along[0]])

    def narrowest(wide, turned):
        t = np.linspace(-band - 8, band + 8, 9000)
        sides = [np.stack([t, edge(j, t, wide, turned)], 1) for j in (0, 1)]
        return _near(*(p[np.abs((p - middle) @ along) <= band] for p in sides))
    row = {"step": step, "wedge": wedge}
    pictures = []
    base = want - narrowest(want, 0)[0] + want
    turned = step / 30 if wedge else 0.
    moved = base + (0 if wedge else step)
    for key, wide, tilt, shot in (("was", base, 0., shots[0]), ("now", moved, turned, shots[1])):
        x, y = _world(shape, shot)
        t, n = (x - c[0]) * k + (y - c[1]) * s, -(x - c[0]) * s + (y - c[1]) * k
        v = cv2.remap(ground, x + 80, y + 80, cv2.INTER_LINEAR)
        for px, py, wide_, high in dots:
            v += high * _cover(wide_ - np.hypot(x - px, y - py))
        v += tones[0] * _cover(edge(0, t, wide, tilt) - n) + tones[1] * _cover(n - edge(1, t, wide, tilt))
        pictures.append(_finish(np.float32(v), blur, shot["light"], r))
        g, p, q = narrowest(wide, tilt)
        back = lambda p: _to(np.float64([c[0] + k * p[0] - s * p[1], c[1] + s * p[0] + k * p[1]]), shot, shape).tolist()      # noqa: E731
        row[key] = {"gap": g, "from": back(p), "to": back(q)}
    way = np.float64([-np.sin(lean + slant), np.cos(lean + slant)])
    row["line"] = [*map(float, c - far[0] * way), *map(float, c + far[1] * way)]
    row["band"] = 2 * band
    return *pictures, {"kind": "joint", "blur": blur, "rows": [row]}


def make(a):
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, a.seed * 1000 + n) for kind in ("things", "joint") for n in range(a.count)]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for (kind, seed), (old, now, truth) in zip(jobs, ex.map(_one, jobs)):
            name = f"{kind}_{seed % 1000:02d}"
            for tag, v in (("old", old), ("now", now)):
                cv2.imencode(".png", np.uint16(np.clip(np.rint(10 * v), 0, 65535)))[1].tofile(a.out / f"{name}_{tag}.png")
            rows.append({"ref": f"{name}_old.png", "test": f"{name}_now.png", **truth})
    (a.out / "truth.json").write_text(json.dumps({"seed": a.seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組、間隔 {sum(len(r['rows']) for r in rows)} か所")


def _one(job):
    return {"things": things, "joint": joint}[job[0]](job[1])


# ── 測る ─────────────────────────────────

def _pixels(folder, row):
    """比べる相手：物を画素で切り分け、画素の真ん中から真ん中までの、一番近い所"""
    from zreso.read import read
    from zreso import tree as E
    found = [E.find(read(folder / row[k]).stored.astype(np.float32), np.ones(read(folder / row[k]).stored.shape[:2], bool)) for k in ("ref", "test")]
    out = []
    for t in row["rows"]:
        gaps = []
        for key, group in zip(("was", "now"), found):
            pick = [min(group, key=lambda g: np.hypot(*np.subtract(np.argwhere(g["m"]).mean(0)[::-1], at)) if g["px"] > 300 else 99) for at in t[key]["at"]]
            if pick[0] is pick[1]:
                gaps.append(None)
                continue
            p, q = (np.argwhere(g["m"]).astype(float) for g in pick)
            gaps.append([float(cKDTree(q).query(p)[0].min()) - 1, .5])
        out.append({"was": gaps[0], "now": gaps[1], "change": None if None in gaps else [gaps[1][0] - gaps[0][0], .7], "history": "" if None in gaps else "同じ" if abs(gaps[1][0] - gaps[0][0]) < 1.5 else "変わった"})
    return out


def _zreso(folder, row):
    from zreso.read import read
    from zreso import gap as G
    ref, test = read(folder / row["ref"]), read(folder / row["test"])
    if row["kind"] == "joint":
        got = G.measure(ref, test, lines=[r["line"] for r in row["rows"]], band=row["rows"][0]["band"])["gaps"]
    else:
        every = G.measure(ref, test)["gaps"]
        got = []
        for t in row["rows"]:
            mid = np.add(t["now"]["from"], t["now"]["to"]) / 2
            near = [g for g in every if g["now"] and np.hypot(*(np.add(g["now"]["from"], g["now"]["to"]) / 2 - mid)) < 9]
            got.append(min(near, key=lambda g: g["now"]["gap"][0]) if near else None)
    flat = lambda q: q and q["gap"]                                                                              # noqa: E731
    return [g and {"was": flat(g["was"]), "now": flat(g["now"]), "change": g["change"], "history": g["history"], "under": [q and q.get("under") for q in (g["was"], g["now"])]} for g in got]


def _job(job):
    root, folder, row, by = job
    sys.path.insert(0, str(root))
    cv2.setNumThreads(1)
    try:
        return (_pixels if by == "pixels" else _zreso)(folder, row)
    except Exception as e:                                    # 落ちた組も数える
        return f"{type(e).__name__}: {e}"


def run(a):
    rows = json.loads((a.folder / "truth.json").read_text(encoding="utf-8"))["rows"]
    rows = [r for r in rows if a.by != "pixels" or r["kind"] == "things"]
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(_job, [(a.root.resolve(), a.folder, r, a.by) for r in rows]))
    for kind in ("things", "joint"):
        flat = [(r, t, g) for r, gs in zip(rows, got) if r["kind"] == kind and not isinstance(gs, str) for t, g in zip(r["rows"], gs)]
        fell = [gs for r, gs in zip(rows, got) if r["kind"] == kind and isinstance(gs, str)]
        if fell:
            print(kind, "落ちた", len(fell), fell[0][:160])
        if not flat:
            continue
        print(f"■ {'物どうし' if kind == 'things' else '端まで続く縁（線で指定）'}　{len(flat)} か所")
        for name, lo, hi in (("〜2 px", 0, 2), ("2〜4", 2, 4), ("4〜10", 4, 10), ("10〜", 10, 99)):
            q = [(t[k]["gap"] * (r.get("scale", 1) if k == "was" and a.by != "pixels" else 1), g and g[k]) for r, t, g in flat for k in ("was", "now") if lo <= t[k]["gap"] < hi]       # 前の絵の間隔は、今の絵の倍率にそろえた値で答える決まり
            told = np.float64([(w[0] - v, w[1]) for v, w in q if w]).reshape(-1, 2)
            if len(told):
                e = np.abs(told[:, 0])
                print(f"  間隔 {name}：測れた {len(told)}/{len(q)}　誤差 px 中央 {np.median(e):.3f}・9割 {np.quantile(e, .9):.3f}　かたより {np.median(told[:, 0]):+.3f}　±2倍に入る {100 * (e < 2 * told[:, 1]).mean():.0f}%　± の中央 {np.median(told[:, 1]):.3f}")
            elif q:
                print(f"  間隔 {name}：測れた 0/{len(q)}")
        for name, lo, hi in (("変えていない", 0, .001), (".3 px", .001, .45), (".6 px", .45, .9), ("1.2 px", .9, 1.8), ("2.5 px", 1.8, 9)):
            q = [(t, g) for r, t, g in flat if lo <= abs(t["now"]["gap"] - t["was"]["gap"] * r.get("scale", 1)) < hi]
            told = [g for _, g in q if g and g["change"]]
            say = sum(g["history"] not in ("同じ", "") for g in told)
            right = sum((g["change"][0] > 0) == (t["now"]["gap"] > t["was"]["gap"] * r_["scale"] if "scale" in r_ else t["now"]["gap"] > t["was"]["gap"]) for r_, t, g in flat if g and g["change"] and g["history"] not in ("同じ", "") and lo <= abs(t["now"]["gap"] - t["was"]["gap"] * r_.get("scale", 1)) < hi)
            if q:
                print(f"  間隔の変化 {name}：比べられた {len(told)}/{len(q)}　「変わった」と言った {say}" + ("" if hi < .01 else f"（向きが合う {right}）"))
        if a.verbose:
            for r, t, g in flat:
                print(r["test"], f"{t['was']['gap']:.2f}→{t['now']['gap']:.2f}", g)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="what", required=True)
    m = s.add_parser("make")
    m.add_argument("out", type=Path)
    m.add_argument("--seed", type=int, required=True)
    m.add_argument("--count", type=int, default=16)
    q = s.add_parser("run")
    q.add_argument("folder", type=Path)
    q.add_argument("root", type=Path)
    q.add_argument("--by", default="zreso")
    q.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    make(a) if a.what == "make" else run(a)
