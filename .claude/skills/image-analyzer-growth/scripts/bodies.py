"""胸のレントゲンに似せた絵で、「左右の比較」と「別の正常な人たちとの比較」を確かめる台。

    python bodies.py make <素材フォルダ> [--seed 1] [--normals 12] [--count 24] [--clean 8]
    python bodies.py learn <素材フォルダ> <zreso の場所>              正常な人たちの台帳（左右差も入る）を作る
    python bodies.py run  <素材フォルダ> <zreso の場所> mirror|normal|both [-o 結果.json]        左右だけ・正常な人たちとの差・正常な人の左右差も知った上での左右

人ごとに変える物：肺の幅と高さ・あばらの間隔と傾き・心臓の大きさ・体の厚み・ゆるい体のゆがみ・血管の枝（一人ずつ、左右でも別）・立ち位置と傾き（±3 度）・撮る量。
正常でも左右で違う物：心臓（絵の右寄り）・横隔膜の高さ・血管の枝。ここを「違い」と言うかどうかが、この台の要。
影は 2 種類：しこり（丸い、縁がなだらか）と、もや（広く薄い）。強さ peak は、入れた影の濃さ ÷ その場所の雑音。血管の枝の濃さは、雑音の 1〜6 倍ある。
本物の体の代わりにはならない。仕組みが働くかを見るための、最初のふるい。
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

HIGH, WIDE = 480, 520
NEAR = 4


def _branch(v, rng, x, y, way, thick, left):
    """血管の枝：進むほど細くなり、二つに分かれる"""
    while thick > .5 and left > 0:
        way += rng.normal(0, .16)
        nx, ny = x + 7 * np.cos(way), y + 7 * np.sin(way)
        cv2.line(v, (int(x * 16), int(y * 16)), (int(nx * 16), int(ny * 16)), float(thick), max(1, int(round(thick))), cv2.LINE_AA, 4)
        x, y, thick, left = nx, ny, thick * .955, left - 1
        if rng.random() < .16:
            _branch(v, rng, x, y, way + rng.choice([-1, 1]) * rng.uniform(.4, .9), thick * .75, left)
            thick *= .85


def person(rng):
    """(通った量の対数の絵, 肺の範囲)。値が大きいほど、体が厚く濃い"""
    y, x = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    u, v = (x - WIDE / 2) / 200, (y - HIGH / 2) / 200
    k = lambda s: float(rng.normal(0, s))                                               # noqa: E731
    for _ in range(3):                                       # 一人ずつの、ゆるい体のゆがみ
        p, q, a, b = rng.uniform(0, 6.3), rng.uniform(0, 6.3), rng.uniform(.8, 2.2), rng.uniform(.8, 2.2)
        u, v = u + k(.012) * np.sin(a * v * 2 + p), v + k(.012) * np.sin(b * u * 2 + q)
    body = 1.15 + k(.08) - .35 * (u / 1.25) ** 2 + .12 * v
    lung = np.zeros_like(u)
    wide, tall = .40 * (1 + k(.05)), .78 * (1 + k(.05))
    for side in (-1, 1):
        low = .62 + (.05 if side < 0 else 0.) * -1 + k(.02)                          # 横隔膜：絵の左（体の右）が少し高い
        q = ((np.abs(u - side * (.52 + k(.01))) / (wide * (1 + .25 * np.clip(v, -.8, .6)))) ** 2.4 + (np.abs(v + .05) / tall) ** 2.4)
        lung = np.maximum(lung, 1 / (1 + np.exp((q - 1) * 14)) / (1 + np.exp((v - low - .1 * (np.abs(u - side * .5) / .4) ** 2 * -1) * 40)))
    out = body - .62 * lung
    out += .5 * np.exp(-(u / (.085 * (1 + k(.06)))) ** 4)                               # 背骨と縦隔
    size = .36 * (1 + k(.08))
    heart = ((u - .17 - k(.015)) / size) ** 2 + ((v - .33) / (size * .95)) ** 2
    out += .42 / (1 + np.exp((heart - 1) * 9))
    gap, lean, start = .185 * (1 + k(.035)), .34 * (1 + k(.06)), k(.03)
    for n in range(-4, 8):                                    # あばら
        at = start + gap * n - .25
        arc = v - at - lean * np.abs(u) ** 1.3 * .8 + .18 * np.exp(-(np.abs(u) / .2) ** 2)
        out += .095 * np.exp(-(arc / .034) ** 4) * (np.abs(u) < 1.02) * (np.abs(u) > .1)
    veins = np.zeros((HIGH, WIDE), np.float32)
    for side in (-1, 1):
        for _ in range(9):
            _branch(veins, rng, WIDE / 2 + side * 42 + k(4), HIGH / 2 + rng.uniform(-30, 45), (0 if side > 0 else np.pi) + rng.uniform(-1.3, 1.3), rng.uniform(2.2, 4.2), 30)
    out += .021 * cv2.GaussianBlur(veins, (0, 0), 1.1) * (.3 + .7 * lung)
    return out.astype(np.float32), lung


def shoot(thick, rng):
    """立ち位置・傾き・撮る量を変えて、撮る。戻り値 (16 bit の絵, 体の画素 → 絵の画素 の 2×3)"""
    M = cv2.getRotationMatrix2D((WIDE / 2, HIGH / 2), float(rng.uniform(-3, 3)), float(rng.uniform(.96, 1.04)))
    M[:, 2] += rng.uniform(-14, 14, 2)
    t = cv2.warpAffine(cv2.GaussianBlur(thick, (0, 0), .8), M, (WIDE, HIGH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    dose = 2600 * float(rng.uniform(.75, 1.3))
    grains = rng.poisson(np.maximum(dose * np.exp(-1.6 * t), 1)).astype(np.float32)        # 光の粒の数
    grains = cv2.GaussianBlur(grains, (0, 0), .6)
    film = 52000 - 5200 * np.log(np.maximum(grains, 1))                                    # 濃い所ほど明るい値（骨が白い）
    return np.uint16(np.clip(film, 0, 65535)), M


def _noise_of(thick, dose=2600):
    """影の濃さを決めるための、その場所の雑音（対数の値で）"""
    return .47 / np.sqrt(np.maximum(dose * np.exp(-1.6 * thick), 1)) / 1.6


def make(out: Path, seed, normals, count, clean):
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in range(normals):
        rng = np.random.default_rng([seed, 1, n])
        cv2.imwrite(str(out / f"normal_{n:02d}.png"), shoot(person(rng)[0], rng)[0])
    for n in range(count + clean):
        rng = np.random.default_rng([seed, 2, n])
        thick, lung = person(rng)
        flaws = []
        if n < count:
            kind = "もや" if n % 4 == 3 else "しこり"
            deep = cv2.erode(np.uint8(lung > .9), np.ones((25, 25), np.uint8))
            side = -1 if n % 2 else 1
            deep[:, (slice(0, WIDE // 2) if side > 0 else slice(WIDE // 2, None))] = 0
            ys, xs = np.nonzero(deep)
            j = int(rng.integers(len(ys)))
            cx, cy = float(xs[j]), float(ys[j])
            size = float(np.exp(rng.uniform(*np.log((40, 80) if kind == "もや" else (9, 34)))))
            peak = float(np.exp(rng.uniform(*np.log((1.5, 7) if kind == "もや" else (3, 20)))))
            y, x = np.mgrid[:HIGH, :WIDE]
            r = np.hypot((x - cx), (y - cy) * float(rng.uniform(.8, 1.25))) / (size / 2)
            shade = 1 / (1 + np.exp((r - 1) * (5 if kind == "もや" else 9)))
            thick = thick + np.float32(peak * float(_noise_of(thick)[int(cy), int(cx)]) * shade)
            flaws.append([kind, cx, cy, size, peak, side])
        v, M = shoot(thick, rng)
        cv2.imwrite(str(out / f"test_{n:02d}.png"), v)
        truth = [{"kind": k, "at": [round(float(q), 1) for q in M @ [cx, cy, 1]], "size": round(s, 1), "peak": round(p, 2), "side": "絵の右" if d > 0 else "絵の左"} for k, cx, cy, s, p, d in flaws]
        axis = [[round(float(q), 2) for q in M @ [WIDE / 2, t, 1]] for t in (0, HIGH - 1)]
        rows.append({"no": n, "test": f"test_{n:02d}.png", "truth": truth, "axis": axis})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "normals": [f"normal_{n:02d}.png" for n in range(normals)], "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"正常 {normals} 人・調べる絵 {len(rows)} 枚 → {out}")


def _learn(job):
    folder, zreso = job
    sys.path.insert(0, zreso)
    cv2.setNumThreads(1)
    from zreso import normal
    from zreso.read import read
    folder, t = Path(folder), time.perf_counter()
    people = [read(folder / n) for n in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["normals"]]
    book = normal.build(people, people=True)
    normal.save(book, folder / f"normals_{Path(zreso).name}.npz")
    return f"正常 {book.count} 人・左右差 {0 if book.gaps is None else len(book.gaps)} 人・{time.perf_counter() - t:.0f} 秒", book.notes


def _one(job):
    folder, zreso, r, how = job
    sys.path.insert(0, zreso)
    cv2.setNumThreads(1)
    from zreso import mirror, normal
    from zreso.read import read
    t, folder = time.perf_counter(), Path(folder)
    test = read(folder / r["test"])
    try:
        if how == "normal":
            from zreso.compare import compare
            got = compare(normal.load(folder / f"normals_{Path(zreso).name}.npz"), test)
        else:
            got = mirror.compare(test, normals=normal.load(folder / f"normals_{Path(zreso).name}.npz") if how == "both" else None)
    except Exception as e:
        got = {"verdict": "比べられない", "why": f"落ちた {type(e).__name__}: {e}", "changes": []}
    hits, extra = [None] * len(r["truth"]), []
    for sure, many in ((1, got["changes"]), (0, got.get("maybe", []))):
        for c in many:
            on = {k for x, y, w, h in [c["box"], *([c["mirror"]["box"]] if "mirror" in c else [])] for k, t0 in enumerate(r["truth"])
                  if x - NEAR <= t0["at"][0] <= x + w + NEAR and y - NEAR <= t0["at"][1] <= y + h + NEAR and w * h <= 25 * t0["size"] ** 2}          # 左右の比べは、組のどちらかに入っていれば当たり
            for k in on:
                hits[k] = max(hits[k] or [0, 0, 0], [sure, c["strength"], c.get("times_goods") or 0])
            if not on:
                extra.append([sure, *c["box"], c["strength"], c.get("times_goods"), c["kind"]])
    return {"no": r["no"], "truth": r["truth"], "hits": hits, "extra": extra, "error": got.get("why") if got["verdict"] == "比べられない" else None, "place": got.get("place"), "axis": got.get("axis"), "seconds": round(time.perf_counter() - t, 1)}


def tell(how, rows):
    """確か（候補も入れて）/ 影の数"""
    flaws, text = [(t, h) for r in rows for t, h in zip(r["truth"], r["hits"])], []
    for name, ok in (("しこり 弱い（〜8）", lambda t: t["kind"] == "しこり" and t["peak"] < 8), ("しこり 強い（8〜）", lambda t: t["kind"] == "しこり" and t["peak"] >= 8), ("もや", lambda t: t["kind"] == "もや")):
        g = [h for t, h in flaws if ok(t)]
        text.append(f"{name} {sum(bool(h and h[0]) for h in g)}({sum(h is not None for h in g)})/{len(g)}")
    extra = lambda q: f"{np.mean([sum(e[0] for e in r['extra']) for r in q]):.2f}({np.mean([len(r['extra']) for r in q]):.2f})" if q else "―"                        # noqa: E731
    print(f"{how}：{'　'.join(text)}　余計/枚 影あり {extra([r for r in rows if r['truth']])}・影なし {extra([r for r in rows if not r['truth']])}　"
          f"比べられない {sum(bool(r['error']) for r in rows)}　{np.median([r['seconds'] for r in rows]):.0f} 秒/枚", {r["error"] for r in rows if r["error"]} or "")


def run(folder, zreso, how, out, jobs):
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_one, [(str(folder), str(zreso.resolve()), r, how) for r in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["rows"]]))
    tell(how, rows)
    if out:
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--normals", type=int, default=12); q.add_argument("--count", type=int, default=24); q.add_argument("--clean", type=int, default=8)
    q = s.add_parser("learn"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path); q.add_argument("how", choices=("mirror", "normal", "both")); q.add_argument("-o", "--out", type=Path); q.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.do == "make":
        make(a.folder, a.seed, a.normals, a.count, a.clean)
    elif a.do == "learn":
        print(*_learn((str(a.folder), str(a.zreso.resolve()))))
    else:
        run(a.folder, a.zreso, a.how, a.out, a.jobs)
