"""まわりが白くて細長い人の形（合成）で、位置合わせと「浮かせる」を測る。

    python scripts/figs.py same  --seed 1      同じ人物を縮めた・回した組：四隅の間違いと答え
    python scripts/figs.py other --seed 1      別の人物どうし：同じ物かを確かめるように言うか
    python scripts/figs.py line  --seed 1      線画：違いなしの時の余計な印と、淡い影を見つけた数
    python scripts/figs.py usual 素材 …         bench.py make で作った組（正しい組）の、形の合う所の割合と答え
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from figures import corner_error, figure, motion  # noqa: E402

SIZE = 700, 330
MOVES = {"等倍1.5度": (1.5, 1.), "0.9倍3度": (3, .9), "0.7倍": (0, .7), "0.6倍": (0, .6), "0.5倍": (0, .5), "0.7倍30度": (30, .7), "1.4倍": (0, 1.4), "0.6倍-15度": (-15, .6)}


def _jpeg(v, q=92):
    return cv2.imdecode(cv2.imencode(".jpg", v, [1, q])[1], 1)


def _same(job):
    from zreso.align import align
    cv2.setNumThreads(1)
    seed, name, far = job
    M, n = motion(SIZE, *MOVES[name], (0, 0)), np.zeros(SIZE, bool)
    a, b = figure(seed, SIZE, strokes=40), figure(seed, SIZE, M, strokes=40)
    laid = align(_jpeg(a).astype(np.float32), _jpeg(b).astype(np.float32), n, n, far)
    return name, far, laid.how, corner_error(laid, M, SIZE), laid.agree, laid.error


def _other(job):
    from zreso.align import FITS, align, fits
    cv2.setNumThreads(1)
    seed, k, far = job
    n = np.zeros(SIZE, bool)
    a, b = (_jpeg(figure(s, SIZE, motion(SIZE, 0, z), strokes=40)).astype(np.float32) for s, z in ((seed, 1.), (seed + 500, (1., .9, .7)[k % 3])))
    laid = align(a, b, n, n, far)
    same = fits(a, b, n, n, laid)
    return laid.how, laid.agree, laid.how == "確かめられない" or same is not None and same < FITS


def _line(job):
    from zreso import lift as L
    from zreso.compare import compare
    from zreso.read import Picture
    cv2.setNumThreads(1)
    seed, shadow = job
    r = np.random.default_rng([seed, 9])
    turn, shift = float(r.uniform(-1.5, 1.5)), r.uniform(-4, 4, 2)
    a, b = figure(seed, SIZE, strokes=40), figure(seed, SIZE, motion(SIZE, turn, 1., shift), strokes=40).astype(np.float32)
    at = None
    if shadow:
        Y, X = np.mgrid[:SIZE[0], :SIZE[1]]
        inside = np.argwhere(cv2.erode(np.uint8(b.mean(-1) < 245), np.ones((9, 9), np.uint8)) > 0)
        y, x = inside[r.integers(len(inside))]
        at = float(x), float(y)
        b = b - 7 * (1 / (1 + np.exp((np.hypot(X - x, Y - y) / 14 - 1) * 6)))[..., None]
    got = compare(*(Picture(_jpeg(np.uint8(np.clip(np.rint(v), 0, 255))).astype(np.float32)) for v in (a, b)))
    x = got["_"]
    if "diff" not in x:
        return shadow, None, None, None
    times = L.layer(x, np.zeros((*x["see"].shape, x["diff"].shape[2]), np.float32), 0, 255)[1][..., 3] > 0
    hit = None
    if at:
        Y, X = np.mgrid[:SIZE[0], :SIZE[1]]
        e = np.hypot(X - at[0], Y - at[1])
        hit, times = bool(times[e < 8].mean() > .3), times & (e > 30)
    return shadow, L.count(times * 9.), hit, len(got["changes"])


def _usual(job):
    from zreso.base import prepare
    from zreso.align import align, fits
    from zreso.read import read
    cv2.setNumThreads(1)
    folder, r = job
    (a, ma), (b, mb) = (prepare(read(folder / r[k])) for k in ("ref", "test"))
    laid = align(a, b, ma, mb)
    return r["field"], laid.how, laid.agree if (same := fits(a, b, ma, mb, laid)) is None else same


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("what", choices=("same", "other", "line", "usual"))
    q.add_argument("folders", nargs="*", type=Path)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--count", type=int, default=8)
    q.add_argument("--workers", type=int, default=4)
    z = q.parse_args()
    seeds = range(z.seed * 1000, z.seed * 1000 + z.count)
    with ProcessPoolExecutor(z.workers) as pool:
        if z.what == "same":
            rows = list(pool.map(_same, [(s, m, f) for m in MOVES for f in (False, True) for s in seeds]))
            for m in MOVES:
                for f in (False, True):
                    g = [r for r in rows if r[0] == m and r[1] == f]
                    bad = sum(r[2] in ("重ねた", "そのまま", "動かさない") and r[3] > 2 for r in g)
                    print(f"{m:10s} {'広く' if f else '　　'} 合った {sum(r[2] == '重ねた' and r[3] < .5 for r in g)}/{len(g)}　間違いを言い切った {bad}　", " ".join(f"{r[2][:2]}{r[3]:.2f}({r[4]:.2f})" for r in g))
        elif z.what == "other":
            for f in (False, True):
                g = list(pool.map(_other, [(s, k, f) for k, s in enumerate(range(seeds[0], seeds[0] + 3 * z.count))]))
                print("広く" if f else "　　", f"注意が出る {sum(r[2] for r in g)}/{len(g)}", " ".join(f"{r[0][:2]}{r[1]:.2f}" for r in g))
        elif z.what == "line":
            g = list(pool.map(_line, [(s, w) for w in (False, True) for s in seeds]))
            print("違いなし：余計な色", [r[1] for r in g if not r[0]], "検出", [r[3] for r in g if not r[0]])
            print("淡い影　：余計な色", [r[1] for r in g if r[0]], "見つけた", sum(bool(r[2]) for r in g if r[0]), "/", z.count)
        else:
            rows = list(pool.map(_usual, [(f, r) for f in z.folders for r in json.loads((f / "truth.json").read_text(encoding="utf-8"))["rows"]]))
            for f in dict.fromkeys(r[0] for r in rows):
                g = sorted((r[2], r[1]) for r in rows if r[0] == f)
                print(f"{f:9s} {len(g):4d} 組　形の合う所 最小 {g[0][0]:.2f} 1割 {g[len(g) // 10][0]:.2f} 半分 {g[len(g) // 2][0]:.2f}　", {h: sum(r[1] == h for r in g) for h in {r[1] for r in g}})


if __name__ == "__main__":
    main()
