"""呼吸で動いた胸の CT に似せた立体で、「ずれを直して、本当の変化だけを言えるか」「体積の増え方を ± つきで言えるか」を確かめる台。

    python breaths.py make <素材フォルダ> [--seed 1] [--count 10]
    python breaths.py run  <素材フォルダ> <zreso の場所> [-o 結果.json]

組ごとに変える物：呼吸の深さ（横隔膜のそばで 0・3・6・10 mm。上へ行くほど小さい。胸の前も少し持ち上がる）・置き方のずれと 1 度までの傾き・断面の厚さ（薄い 1.5 mm／厚い 4 mm）・雑音。
肺の中のしこり：新しくできた物・太った物（前からある）・変わらない物（前からある。言ったら余計）。濃さは、淡い影（まわりとの差 120 HU）から固い影（850 HU）まで。
しこりは固い物として、肺が伸び縮みしても形を変えない（まわりの肺だけが伸び縮みする）。動きは体全体でなだらか。本物の肺は胸の壁にそってすべるが、それは入れていない（なだらかな直しでは直せない事が分かっている）。
体積の答えは、描いた影の濃さを足し合わせた物（縁のぼけも含む）。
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
from scipy.spatial.transform import Rotation

KINDS = {"薄い": ((88, 124, 132), (1.5, 1.5, 1.5)), "厚い": ((36, 148, 156), (4., 1.25, 1.25))}
DEEP = 0., 3., 6., 10.                   # mm：横隔膜のそばの動き
NEAR = 6.                                # mm


def _soft(d, w):
    return 1 / (1 + np.exp(np.clip(d / w, -40, 40)))


def _egg(P, mid, axes):
    """だ円の面までの、おおよその距離（mm。外が正）。どの向きの縁も同じ鈍さで描くため、引き伸ばしの分を割り戻す"""
    side = lambda v: np.reshape(np.float64(v), (3, *[1] * (P.ndim - 1)))                  # noqa: E731
    u = (P - side(mid)) / side(axes)
    q = np.sqrt((u ** 2).sum(0)) + 1e-9
    return (q - 1) * q / (np.sqrt(((u / side(axes)) ** 2).sum(0)) + 1e-9)


def _breath(P, deep, way):
    """今の場所 → 前の場所 の、ずれ（mm。奥＝頭から足へ, たて＝前から後ろへ, よこ）"""
    z, y, x = P
    down = _soft(-(z - 5) / 24, 1.) * (1 - .25 * (x / 90) ** 2) * (1 - .3 * _soft(-(y - 45) / 12, 1.))
    front = _soft((y + 25) / 22, 1.) * _soft(-(z + 25) / 30, 1.)
    return np.stack([way * deep * down, -way * .35 * deep * front, way * .1 * deep * down * x / 70])


def _body(rng):
    """体の中の物の置き場所（どの場所にも値を返す関数）"""
    k = lambda s: float(rng.normal(0, s))                                               # noqa: E731
    lungs = [(np.float64([-4 + k(3), -4 + k(3), s * (39 + k(2))]), np.float64([62, 46, 30]) * (1 + rng.normal(0, .05, 3))) for s in (-1, 1)]
    tubes = []
    for c, r in lungs:
        for _ in range(16):
            way = rng.normal(0, 1, 3)
            way[2] += 1.5 * np.sign(c[2]) * .4
            tubes.append((c + r * rng.uniform(-.55, .55, 3), way / np.linalg.norm(way), float(np.exp(rng.uniform(np.log(.7), np.log(2.8)))), float(rng.uniform(12, 45))))
    heart, dome = np.float64([22 + k(3), -8, 14 + k(3)]), 44 + k(3)

    def at(P):
        z, y, x = P
        rib = np.cos((z - .35 * y) / 22 * 2 * np.pi)
        skin = np.sqrt((y / 72) ** 2 + (x / 88) ** 2)
        even = skin / (np.sqrt((y / 72 ** 2) ** 2 + (x / 88 ** 2) ** 2) + 1e-9)                               # その向きの、1 あたりの長さ（mm）
        v = -1000 + 1000 * _soft((skin - 1) * even, .4) + 45 * _soft((skin - .93) * even, .4)
        v += 420 * _soft((np.abs((skin - .86) * 78) - 3.5), .4) * _soft(-(rib - .45) * 12, .4)               # あばら
        air = np.zeros_like(z)
        for c, r in lungs:
            air = np.maximum(air, _soft(_egg(P, c, r), .4))
        floor = 9 * ((np.abs(x) - 39) / 30) ** 2 + 5 * (y / 45) ** 2
        lean = np.sqrt(1 + (18 * (np.abs(x) - 39) / 900) ** 2 + (10 * y / 2025) ** 2)
        air = air * _soft((z - dome + floor) / lean, .4)                                                       # 横隔膜
        air = air * _soft(-_egg(P, heart, (34, 27, 27)), .4)
        v -= 890 * air
        for a, way, r, long in tubes:
            q = P - a.reshape(3, *[1] * (P.ndim - 1))
            along = np.tensordot(way, q, (0, 0))
            v += 850 * air * _soft(np.sqrt(np.maximum((q ** 2).sum(0) - along ** 2, 0)) - r, .35) * _soft(np.abs(along) - long, 1.)
        v += 480 * _soft(np.sqrt((x / 12) ** 2 + ((y - 46) / 11) ** 2) * 11 - 11, .4)                         # 背骨
        return v, air
    return at, lungs


def make(out: Path, seed: int, count: int) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(_pair, [(str(out), seed, f, i) for f in KINDS for i in range(count)]))
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組・しこり {sum(len(r['truth']) for r in rows)} 個 → {out}")


def _pair(job):
    out, seed, f, i = job
    shape, gap = KINDS[f]
    gap = np.float64(gap)
    rng = np.random.default_rng([seed, 700 + list(KINDS).index(f), i])
    body, lungs = _body(rng)
    deep, way, sigma = DEEP[i % len(DEEP)], float(rng.choice([-1, 1])), float(rng.uniform(14, 32))
    turn = Rotation.from_rotvec(np.radians(rng.uniform(-1, 1, 3)))
    slide = rng.uniform(-3, 3, 3)
    back = lambda P: (lambda Q: Q + _breath(Q, deep, way))((turn.as_matrix() @ P.reshape(3, -1) + slide[:, None]).reshape(P.shape))      # 今の場所 → 前の場所   # noqa: E731
    spots = []
    while len(spots) < 7:
        c, r = lungs[int(rng.integers(2))]
        at = c + r * rng.uniform(-.68, .68, 3)
        d = float(np.exp(rng.uniform(np.log(4.5), np.log(16))))
        if body(at.reshape(3, 1))[1][0] < .995 or any(np.linalg.norm(at - s["from"]) < 24 for s in spots):
            continue
        kind = ("新しい", "太った", "変わらない")[len(spots) % 3]
        h = float(np.exp(rng.uniform(np.log(120), np.log(850))))
        old = {"新しい": 0., "太った": d / float(rng.uniform(1.15, 1.6)), "変わらない": d}[kind]
        if kind == "太った" and old < 4:
            continue
        to = at.copy()                                        # 今の場所：back(to) = at を解く
        for _ in range(60):
            to = to - turn.as_matrix().T @ (back(to.reshape(3, 1))[:, 0] - at) * .8
        spots.append({"from": at, "to": to, "kind": kind, "now": d, "was": old, "h": h})

    def shoot(place, key, where):
        fine = 3 if gap[0] > 2 else 1
        total = 0.
        for sub in (np.arange(fine) - (fine - 1) / 2) / fine:
            P = np.stack(np.meshgrid(*((np.arange(n) - (n - 1) / 2) * g for n, g in zip(shape, gap)), indexing="ij")).astype(np.float64)
            P[0] += sub * gap[0]
            v, _ = body(place(P))
            for s in spots:                                   # しこりは固いので、肺が伸び縮みしても、形は変えない
                if s[key]:
                    v = v + s["h"] * _soft(np.sqrt(((P - s[where].reshape(3, 1, 1, 1)) ** 2).sum(0)) - s[key] / 2, .35)
            total = total + v / fine
        total = total.astype(np.float32)
        noise = rng.normal(0, 1, shape).astype(np.float32)
        total, noise = (np.stack([cv2.GaussianBlur(q, (0, 0), .7) for q in w]) for w in (total, noise))
        return np.rint(total + noise * (sigma / noise.std())).astype(np.int16)
    names = [f"{'thin' if f == '薄い' else 'thick'}_{i:02d}_{q}.npy" for q in ("ref", "test")]
    np.save(Path(out) / names[0], shoot(lambda P: P, "was", "from"))
    np.save(Path(out) / names[1], shoot(back, "now", "to"))
    truth = []
    r = np.arange(0, 20, .01)
    big = lambda d: float((4 * np.pi * r ** 2 * _soft(r - d / 2, .35)).sum() * .01) if d else 0.                # noqa: E731
    for s in spots:
        k = s["to"] / gap + (np.float64(shape) - 1) / 2
        if (k < 2).any() or (k > np.float64(shape) - 3).any():
            continue
        truth.append({"kind": s["kind"], "at": [round(float(q), 2) for q in k[::-1]], "now": round(s["now"], 2), "was": round(s["was"], 2), "h": round(s["h"], 1), "v_now": round(big(s["now"]), 1), "v_was": round(big(s["was"]), 1)})
    (Path(out) / f"{names[0][:-8]}.json").write_text(json.dumps({"spacing": list(map(float, gap))}))
    c = np.stack(np.meshgrid(*[np.linspace(-.8, .8, 9) * n * g / 2 for n, g in zip(shape, gap)], indexing="ij"))
    np.save(Path(out) / f"{names[0][:-8]}_moved.npy", np.stack([c, back(c)]))      # 答え：今の場所と、前の場所（mm、まん中が原点。奥, たて, よこ）
    return {"field": f, "no": i, "ref": names[0], "test": names[1], "deep": deep, "sigma": round(sigma, 1), "spacing": list(map(float, gap)), "truth": truth, "moved": f"{names[0][:-8]}_moved.npy"}


def _one(job):
    folder, zreso, r = job
    sys.path.insert(0, zreso)
    from zreso import solid as S
    from zreso.volume import read
    t, folder, gap = time.perf_counter(), Path(folder), r["spacing"]
    ref, test = (read(folder / r[k], tuple(gap)) for k in ("ref", "test"))
    ref.unit = test.unit = "HU"
    try:
        got = S.compare(ref, test)
    except Exception as e:
        got = {"verdict": "比べられない", "why": f"落ちた {type(e).__name__}: {e}", "changes": [], "maybe": [], "_": {}}
    hits, extra, same = [None] * len(r["truth"]), [], 0
    for c in got["changes"]:
        x, y, z, w, h, d = c["box"]
        near = [NEAR / g for g in gap[::-1]]
        on = [k for k, q in enumerate(r["truth"]) if all(a - n <= p <= a + s + n for a, s, p, n in zip((x, y, z), (w, h, d), q["at"], near)) and w * h * d * np.prod(gap) < 60 * max(q["v_now"], 60)]
        for k in on:
            if hits[k] is None or c["strength"] > hits[k]["strength"]:
                hits[k] = {"strength": c["strength"], "mm3": c.get("mm3"), "volume": c.get("volume")}
        if not on:
            extra.append([*c["box"], c["strength"]])
    off = None
    if "where" in got["_"]:                                   # 重ねた場所の間違い（mm）
        c, want = np.load(folder / r["moved"])
        off = np.sqrt(((got["_"]["where"](c) - want) ** 2).sum(0))[(want[1] / 72) ** 2 + (want[2] / 88) ** 2 < .9]          # 体の中だけ。外の空気には、合わせる手がかりが無い
        off = [round(float(np.quantile(off, q)), 2) for q in (.5, .95)]
    return {**{k: r[k] for k in ("field", "no", "deep", "truth")}, "hits": hits, "extra": extra, "off": off, "place": got.get("place"), "error": got.get("why") if got["verdict"] == "比べられない" else None, "seconds": round(time.perf_counter() - t, 1)}


def run(folder: Path, zreso: Path, out, jobs: int) -> None:
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_one, [(str(folder), str(zreso.resolve()), r) for r in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["rows"]]))
    tell(rows)
    if out:
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def tell(rows) -> None:
    for name, ok in [(f"呼吸 {d:g} mm", lambda r, d=d: r["deep"] == d) for d in DEEP] + [(f, lambda r, f=f: r["field"] == f) for f in KINDS] + [("全部", lambda r: True)]:
        g = [r for r in rows if ok(r)]
        p = [(q, h) for r in g for q, h in zip(r["truth"], r["hits"])]
        n = lambda k: f"{sum(h is not None for q, h in p if q['kind'] == k)}/{sum(q['kind'] == k for q, h in p)}"                  # noqa: E731
        off = [r["off"] for r in g if r["off"]]
        print(f"{name:10s} 新しい {n('新しい')}　太った {n('太った')}　変わらないのに言った {n('変わらない')}　ほかの余計/組 {np.mean([len(r['extra']) for r in g]):.1f}　"
              + (f"重ねた誤差 mm 中央 {np.median([o[0] for o in off]):.2f}・95% {np.median([o[1] for o in off]):.2f}　" if off else "") + f"比べられない {sum(bool(r['error']) for r in g)}　{np.median([r['seconds'] for r in g]):.0f} 秒")
    vol = [(q["v_now"] - q["v_was"], q["v_was"], h["volume"]) for r in rows for q, h in zip(r["truth"], r["hits"]) if h and h.get("volume") and "change" in h["volume"]]
    if vol:
        e = np.float64([(v["change"][0] - t) / max(t, 1) for t, _, v in vol])
        inside = np.mean([abs(v["change"][0] - t) <= 2 * v["change"][1] for t, _, v in vol])
        print(f"増えた体積 {len(vol)} 個：間違い 中央 {np.median(np.abs(e)):.1%}・90% {np.quantile(np.abs(e), .9):.1%}　かたより {np.median(e):+.1%}　±2倍に入る {inside:.0%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--count", type=int, default=8)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path); q.add_argument("-o", "--out", type=Path); q.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    make(a.folder, a.seed, a.count) if a.do == "make" else run(a.folder, a.zreso, a.out, a.jobs)
