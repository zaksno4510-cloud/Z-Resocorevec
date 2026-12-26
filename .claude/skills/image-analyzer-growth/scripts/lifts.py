"""淡い影を浮かせる表示（zreso/lift.py）を測る。広くて淡い影を「今」だけに足した組を作り、色が付いた影の数と、影でない所の色の数を出す。

    python scripts/lifts.py make 素材 --seed 1        胸 32 組と、bench の 8 種類の絵を 8 組ずつ（四組に一組は影なし）
    python scripts/lifts.py run 素材 [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[4])]
import bench as B  # noqa: E402
import bodies as P  # noqa: E402


def _put(shape, x, y, size, steep, tall=1.) -> np.ndarray:
    """縁のなだらかな、丸い影（まん中が 1）"""
    Y, X = np.mgrid[:shape[0], :shape[1]]
    return np.float32(1 / (1 + np.exp((np.hypot(X - x, (Y - y) * tall) / (size / 2) - 1) * steep)))


def _chest(seed, n):
    r = np.random.default_rng([seed, 3, n])
    body, lung = P.person(r)
    before, truth, haze = P.shoot(body, r)[0], [], n % 4 == 2
    if n % 4 != 3:
        ys, xs = np.nonzero(cv2.erode(np.uint8(lung > .9), np.ones((25, 25), np.uint8)))
        j = int(r.integers(len(ys)))
        x, y = float(xs[j]), float(ys[j])
        size, peak = (float(np.exp(r.uniform(*np.log(v)))) for v in (((40, 80), (.4, 2.5)) if haze else ((9, 34), (1., 6.))))
        body = body + peak * float(P._noise_of(body)[int(y), int(x)]) * _put(body.shape, x, y, size, 5 if haze else 9, float(r.uniform(.8, 1.25)))
        truth = [(x, y, size, peak)]
    now, M = P.shoot(body, r)
    return before, now, [{"at": [float(q) for q in M @ [x, y, 1]], "size": s, "peak": p} for x, y, s, p in truth]


def _other(field, seed, i):
    r, k = np.random.default_rng([seed, 7, B.FIELDS.index(field), i]), B.FIELDS.index(field)
    if k >= 4:
        a, b, _, _ = B._general(field, i, r, True)
    else:
        s, sigma, kind, top, _ = B._scene(field, r)
        M = cv2.getRotationMatrix2D((256, 256), float(r.uniform(-.6, .6)), 1.)
        M[:, 2] += r.uniform(-4, 4, 2)
        moved = cv2.warpAffine(s, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if i % 2 else s
        a, b = (np.clip(np.rint(v + B._noise(r, sigma)), 0, top).astype(kind) for v in (moved, s))
    v, truth = np.float32(b), []
    w = np.nan_to_num(v).reshape(512, 512, -1)
    fine = np.abs(w - cv2.GaussianBlur(w, (0, 0), 1.5).reshape(w.shape))
    for _ in range(500 if i < 6 else 0):
        if len(truth) == 3:
            break
        x, y = r.uniform(60, 452, 2)
        size = float(np.exp(r.uniform(*np.log((22, 80)))))
        if any(np.hypot(x - t["at"][0], y - t["at"][1]) < 110 for t in truth) or (field == "ct" and not B._room("ct", x, y, size / 2)):
            continue
        noise = float(1.4826 * np.median(fine[int(y) - 15:int(y) + 15, int(x) - 15:int(x) + 15]) / .85)          # その場所の、一画素の雑音
        peak, sign = float(np.exp(r.uniform(*np.log((.3, 1.5))))), float(r.choice([-1, 1]))
        m = _put((512, 512), x, y, size, 6) * peak * max(noise, .6) * sign
        v = v + (m[..., None] * np.float32([-.35, -.4637, 1.]) if field == "colour" else m)
        truth.append({"at": [float(x), float(y)], "size": size, "peak": peak})
    return a, v.astype(np.float32) if b.dtype == np.float32 else np.clip(np.rint(v), 0, np.iinfo(b.dtype).max).astype(b.dtype), truth


def make(out: Path, seed: int) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for field, n in [("胸", n) for n in range(32)] + [(f, i) for f in B.USUAL for i in range(8)]:
        a, b, truth = _chest(seed, n) if field == "胸" else _other(field, seed, n)
        names = [f"{len(rows):03d}_{tag}.{'tif' if v.dtype == np.float32 else 'png'}" for tag, v in (("before", a), ("test", b))]
        for name, v in zip(names, (a, b)):
            cv2.imencode(Path(name).suffix, v)[1].tofile(str(out / name))
        rows.append({"field": field, "before": names[0], "test": names[1], "truth": truth})
    (out / "truth.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組・影 {sum(len(r['truth']) for r in rows)} 個 → {out}")


def _one(job):
    folder, r = job
    from zreso import lift as L
    from zreso.compare import compare
    from zreso.read import read
    cv2.setNumThreads(1)
    got = compare(read(folder / r["before"]), read(folder / r["test"]))
    x = got["_"]
    if "diff" not in x:
        return r["field"], None
    times = L.every(x["diff"], x["see"], x["own"])[1]
    Y, X = np.mgrid[:times.shape[0], :times.shape[1]]
    far, hits = np.ones(times.shape, bool), []
    for t in r["truth"]:
        e = np.hypot(X - t["at"][0], Y - t["at"][1])
        far &= e > t["size"] * .9
        sure = any(c["box"][0] - 4 <= t["at"][0] <= c["box"][0] + c["box"][2] + 4 and c["box"][1] - 4 <= t["at"][1] <= c["box"][1] + c["box"][3] + 4 and c["box"][2] * c["box"][3] <= 25 * t["size"] ** 2 for c in got["changes"])
        hits.append((sure, bool((times > L.FIRST)[e < .4 * t["size"]].mean() > .3)))
    return r["field"], (hits, L.count(times * far))


def run(folder: Path, workers: int) -> None:
    rows, out = json.loads((folder / "truth.json").read_text(encoding="utf-8")), {}
    with ProcessPoolExecutor(workers) as pool:
        for field, got in pool.map(_one, [(folder, r) for r in rows]):
            out.setdefault(field, []).append(got)
    for field, got in out.items():
        fine = [g for g in got if g]
        hits = [h for g in fine for h in g[0]]
        weak = [up for sure, up in hits if not sure]
        print(f"{field:8s} 色が付いた影 {sum(up for _, up in hits)}/{len(hits)}　うち検出が「確か」と言えなかった {sum(weak)}/{len(weak)}　影でない所の色 {np.mean([g[1] for g in fine] or [0]):.1f}/枚　比べられない {len(got) - len(fine)}")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("what", choices=["make", "run"])
    q.add_argument("folder", type=Path)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--workers", type=int, default=4)
    a = q.parse_args()
    make(a.folder, a.seed) if a.what == "make" else run(a.folder, a.workers)
