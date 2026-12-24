"""斜めから撮った絵：前の絵を、傾けた向きから撮った事にして、傷を見つけた数・余計な知らせ・重ねた誤差を、傾きごとに測る。

    python tilt.py make <素材フォルダ> [--seed 1] [--count 16] [--clean 8]
    python tilt.py make <素材フォルダ> --far                          傾きに加えて、撮った遠さも 0.6〜1.6 倍に変える
    python tilt.py make <素材フォルダ> --lens .03                     レンズの歪みも足す（絵の隅で、半径の ±3 % まで。二枚とも同じレンズ）
    python tilt.py run  <素材フォルダ> <zreso のあるフォルダ> [--fields surface,cel]

場面は bench.py と同じ物を、撮る範囲より広く描いてから切り出す（傾けても、絵の外が見えないように）。平らな物だけ。奥行きのある物の見え方の違いは入っていない。
seed 1 は作る時に使ってよい組。1001 以上は、最後の確かめに一度だけ。
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bench as B                                             # numpy より先に（使う CPU の数を決めている）
import cv2
import numpy as np

SIDE, WIDE = 512, 760                                         # 撮る範囲と、描く範囲（px）
TILTS = 0., 1.5, 4., 8., 14.                                  # 度
FAR = (.6, .8), (.8, .97), (.97, 1.05), (1.05, 1.25), (1.25, 1.6)      # 前の絵を撮った遠さ ÷ 今の絵の遠さ
LENS = 1.2                                                    # 焦点距離 ÷ 絵の幅（スマホの標準のカメラは .7〜.8、望遠側は 2 以上）
FIELDS = "surface", "cel", "board"                            # ざらついた面・線画・部品の並んだ板。CT のように、斜めに撮る事の無い物は入れない


def _scene(f, big, rng):
    """(描いた場面, 雑音, 型, 一番上の値, 傷の向き)。広く描いても、中の物の大きさと混み具合は変えない"""
    if f != "board":
        B.SIDE = SIDE
        many = -(-big // SIDE)
        tiles = [[B._scene(f, rng) for _ in range(many)] for _ in range(many)]
        base = np.vstack([np.hstack([t[0] for t in row]) for row in tiles])[:big, :big] if f == "cel" else None
        B.SIDE = big
        return (base, *tiles[0][0][1:]) if base is not None else B._scene(f, rng)
    base = np.full((big, big), 118, np.uint8)
    for _ in range(int(150 * (big / SIDE) ** 2 / 2)):         # 部品・穴・線・文字
        x, y = (int(v) for v in rng.uniform(0, big, 2))
        tone, kind = float(rng.uniform(35, 225)), rng.integers(5)
        a, b, turn = int(rng.uniform(5, 34)), int(rng.uniform(4, 16)), float(rng.choice([0, 90, 45], p=[.45, .45, .1]))
        if kind == 0:
            cv2.circle(base, (x, y), b, tone, -1, cv2.LINE_AA)
        elif kind <= 2:
            cv2.fillPoly(base, [np.int32(cv2.boxPoints(((x, y), (2 * a, 2 * b), turn)))], tone, cv2.LINE_AA)
        elif kind == 3:
            q = np.radians(turn)
            cv2.line(base, (x, y), (int(x + 5 * a * np.cos(q)), int(y + 5 * a * np.sin(q))), tone, int(rng.integers(1, 5)), cv2.LINE_AA)
        else:
            cv2.putText(base, "".join(rng.choice(list("ACEFHKLNRTUXYZ0123456789"), int(rng.integers(2, 6)))), (x, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(.4, .9)), tone, 1, cv2.LINE_AA)
    base = cv2.GaussianBlur(base.astype(np.float32), (0, 0), .8) + 3 * cv2.GaussianBlur(rng.normal(0, 1, (big, big)).astype(np.float32), (0, 0), 2) * 7
    return np.clip(base, 8, 247), 2.5, np.uint8, 255, int(rng.choice([-1, 1]))


def _view(tilt, rng, near=(.97, 1.05)) -> np.ndarray:
    """今の絵の画素 → 前の絵の画素（3×3）。面の真ん中を軸に tilt 度傾け、少し回し、ずらし、near 倍の遠さから撮る"""
    f, c, way = LENS * SIDE, (SIDE - 1) / 2, float(rng.uniform(0, 2 * np.pi))
    R = cv2.Rodrigues(np.float64([np.cos(way), np.sin(way), 0]) * np.radians(tilt))[0] @ cv2.Rodrigues(np.float64([0, 0, np.radians(rng.uniform(-3, 3))]))[0]
    K = np.float64([[f, 0, c], [0, f, c], [0, 0, 1]])
    T = np.float64([0, 0, f * float(np.exp(rng.uniform(*np.log(near))))])        # 面までの遠さ
    H = K @ np.column_stack([R[:, 0], R[:, 1], T]) @ np.float64([[1, 0, -c], [0, 1, -c], [0, 0, 1]])
    H = np.float64([[1, 0, rng.uniform(-8, 8)], [0, 1, rng.uniform(-8, 8)], [0, 0, 1]]) @ H
    return H / H[2, 2]


def _lens(u, v, k):
    """歪んだ絵の画素 → 歪みの無い絵の画素。k は、絵の隅（中心から半分の対角線）での、半径の伸び縮みの割合。＋は樽型、－は糸巻き型"""
    c, r = (SIDE - 1) / 2, SIDE / np.sqrt(2)
    q = 1 + k * ((u - c) ** 2 + (v - c) ** 2) / r ** 2
    return c + (u - c) * q, c + (v - c) * q


def _back(u, v, k):
    """歪みの無い絵の画素 → 歪んだ絵の画素"""
    a, b = u, v
    for _ in range(30):
        x, y = _lens(a, b, k)
        a, b = a + u - x, b + v - y
    return a, b


def where(r):
    """答え：今の絵の画素ごとの、前の絵での場所"""
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float64)
    x, y = _lens(x, y, r.get("lens", 0.))
    H = np.float64(r["map"])
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return _back(*((H[k, 0] * x + H[k, 1] * y + H[k, 2]) / w for k in (0, 1)), r.get("lens", 0.))


def make(out: Path, seed: int, count: int, clean: int, far: bool = False, lens: float = 0.) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    big = 1160 if far else WIDE
    rows, edge, B.SIDE = [], (big - SIDE) // 2, big
    B.PER = round(5 * (big / SIDE) ** 2)                      # 広く描いた分だけ、傷も増やす
    for f in FIELDS:
        for i in range(count + clean):
            rng = np.random.default_rng([seed, 900 + FIELDS.index(f), i])
            tilt = TILTS[i % len(TILTS)]
            base, sigma, kind, top, sign = _scene(f, big, rng)
            here, flaws = B._plant("cel" if f == "board" else f, base, sigma, sign, rng) if i < count else (base, [])
            truth = [{**t, "at": [round(v - edge, 2) for v in t["at"]], "box": [t["box"][0] - edge, t["box"][1] - edge, *t["box"][2:]]} for t in flaws]
            H = _view(tilt, rng, FAR[i // len(TILTS) % len(FAR)] if far else (.97, 1.05))
            away = np.linalg.inv(H)                           # 前の絵の画素 → 今の絵の画素（＋縁の幅で、描いた場面の画素）
            warp = float(rng.uniform(-lens, lens)) if lens else 0.
            y, x = np.mgrid[:SIDE, :SIDE].astype(np.float64)
            dark = x, y                                       # 照明のむらは、絵の場所で
            x, y = _lens(x, y, warp)
            w = away[2, 0] * x + away[2, 1] * y + away[2, 2]
            u, v = ((away[k, 0] * x + away[k, 1] * y + away[k, 2]) / w + edge for k in (0, 1))
            assert min(u.min(), v.min()) > 0 and max(u.max(), v.max()) < big - 1, "描いた場面の外が見えている"
            step = float(1 / np.sqrt(abs(np.linalg.det(H[:2, :2] - np.outer((H @ [SIDE / 2, SIDE / 2, 1])[:2] / (H @ [SIDE / 2, SIDE / 2, 1])[2], H[2, :2])))) * (H @ [SIDE / 2, SIDE / 2, 1])[2])
            soft = cv2.GaussianBlur(np.float32(base), (0, 0), .6 * np.sqrt(step ** 2 - 1)) if step > 1.02 else np.float32(base)      # 遠くから撮ると、一つの画素に広い範囲が混ざる
            old = cv2.remap(soft, np.float32(u), np.float32(v), cv2.INTER_CUBIC)
            if step < .98:                                    # 近くから撮った絵にも、レンズと画素のぼけはある
                old = cv2.GaussianBlur(old, (0, 0), .6)
            if i % 2:                           # 向きが変わると、光の当たり方も少し変わる
                old = old * np.float32(rng.uniform(.94, 1.06) * (1 + rng.uniform(-.05, .05) * (dark[0] / SIDE - .5) + rng.uniform(-.05, .05) * (dark[1] / SIDE - .5)))
            new = here[edge:edge + SIDE, edge:edge + SIDE]
            if warp:
                new = cv2.remap(np.float32(here), np.float32(x + edge), np.float32(y + edge), cv2.INTER_CUBIC)
                for t in truth:
                    q = [float(v) for v in _back(*t["at"], warp)]
                    t["box"] = [round(t["box"][k] + q[k] - t["at"][k]) for k in (0, 1)] + t["box"][2:]
                    t["at"] = [round(v, 2) for v in q]
            names = []
            for tag, scene in (("ref", old), ("test", new)):
                B.SIDE = SIDE
                pic = np.clip(np.rint(scene + B._noise(rng, sigma)), 0, top).astype(kind)
                B.SIDE = big
                names.append(f"{f}_{i:02d}_{tag}.png")
                cv2.imencode(".png", pic)[1].tofile(str(out / names[-1]))
            # 端の 12 px は、前の絵に写っていない事があるので、答えに数えない（知らせても、余計にしない）
            seen = lambda t: all(12 <= p < SIDE - 12 for p in t["at"]) and _inside(H, t["at"])                    # noqa: E731
            rows.append({"field": f, "no": i, "ref": names[0], "test": names[1], "moved": True, "tilt": tilt, "far": round(step, 3), "lens": round(warp, 5), "map": H.tolist(), "truth": [t for t in truth if seen(t)], "ignore": [t for t in truth if not seen(t)]})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組・傷 {sum(len(r['truth']) for r in rows)} 個 → {out}")


def _inside(H, at) -> bool:
    q = H @ np.float64([*at, 1])
    return all(12 <= p < SIDE - 12 for p in q[:2] / q[2])


def one(job):
    folder, root, r = job
    sys.path.insert(0, str(root))
    cv2.setNumThreads(1)
    from zreso import align as AL
    from zreso import compare as C
    from zreso.read import read
    a, b = read(str(folder / r["ref"])), read(str(folder / r["test"]))
    seen = []
    keep = AL.lay
    AL.lay = lambda v, m, laid, size, *how: (seen.append(laid), keep(v, m, laid, size, *how))[1]          # 重ねた場所を知るために、のぞくだけ
    got = C.compare(a, b)
    AL.lay = keep
    u, v = where(r)
    on = (u > 0) & (u < SIDE - 1) & (v > 0) & (v < SIDE - 1)
    best = [float(np.sqrt((np.hypot(*(p - q for p, q in zip(AL.where(L, SIDE, SIDE), (u, v))))[on] ** 2).mean())) for L in seen[1:] or seen] or [np.inf]
    B._load = lambda spec: (lambda ref, test: [{"box": c["box"]} for c in got["changes"]])
    q = B._one(("", folder, r))
    return {**q, "tilt": r["tilt"], "far": r["far"], "off": min(best), "verdict": got["verdict"], "cnr": [t["cnr"] for t in r["truth"]]}


def run(folder: Path, root: Path, fields) -> None:
    rows = [r for r in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["rows"] if not fields or r["field"] in fields]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(one, [(folder, root, r) for r in rows]))

    def say(name, mine):
        hit = [h for g in mine for h in g["hits"]]
        weak = [h for g in mine for h, c in zip(g["hits"], g["cnr"]) if c < 10]
        print(f"{name:<9}見つけた {sum(hit):>3}/{len(hit):<3}（弱い傷 {sum(weak)}/{len(weak)}）　余計/枚 {np.mean([g['false'] for g in mine]):6.2f}　重ねた誤差 px 中央 {np.median([g['off'] for g in mine]):6.2f}・最大 {max(g['off'] for g in mine):6.2f}"
              f"　比べられない {sum(g['verdict'] == '比べられない' for g in mine)}　落ちた {sum(g['error'] is not None for g in mine)}")
    for t in TILTS:
        say(f"{t:g} 度", [g for g in got if g["tilt"] == t])
    for lo, hi in FAR:
        if q := [g for g in got if lo <= g["far"] < hi]:
            say(f"遠さ{lo:g}-{hi:g}", q)
    for f in dict.fromkeys(g["field"] for g in got):
        say(f, [g for g in got if g["field"] == f])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--count", type=int, default=10); q.add_argument("--clean", type=int, default=5); q.add_argument("--far", action="store_true"); q.add_argument("--lens", type=float, default=0.)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("root", type=Path); q.add_argument("--fields")
    a = p.parse_args()
    make(a.folder, a.seed, a.count, a.clean, a.far, a.lens) if a.do == "make" else run(a.folder.resolve(), a.root.resolve(), a.fields and a.fields.split(","))
