"""大きさ・幅・動きの測り方を、答えの分かっている絵で確かめる台。

    python scripts/sizes.py make 素材_大きさ --seed 1
    python scripts/sizes.py run  素材_大きさ -o 今.json

見る数は二つ。
  間違い     本当の値との差（真ん中と、10 個に 9 個が入る幅）
  範囲内     答えに付けた誤差の 2 倍の中に、本当の値がある割合。95 % が理想。低ければ「正確なふり」をしている
絵は 8 倍の細かさで描いて縮める。ぼけ・雑音の量とつながり方・背景のむらは、絵ごとに変える（部品には教えない）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIDE, K = 512, 8
KINDS = ("丸", "塊", "ひび", "動き", "成長")
SPOTS = [(x, y) for y in (100, 256, 412) for x in (100, 256, 412)]


def _cover(paint, x, y, half):
    """(左上, 0〜1 の覆い方)。paint(絵, 絵の上の場所にする関数) が 8 倍の絵に 255 で描く"""
    x0, y0 = int(round(x)) - half, int(round(y)) - half
    big = np.zeros((2 * half * K,) * 2, np.uint8)
    paint(big, lambda p: np.int32(np.round(((np.float64(p) - (x0, y0) + .5) * K - .5) * 16)))
    return (x0, y0), cv2.resize(big, (2 * half,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _put(v, spot, m, h):
    (x, y), n = spot, len(m)
    v[y:y + n, x:x + n] += h * m
    return float(m.sum())                                       # 描いた面積。縁の描き方のくせ（1/16 画素ほど太る）まで含めて、これを答えにする


def _shape(rng, kind, d):
    """輪郭（まん中 0、面積が直径 d の円と同じ）"""
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    if kind == "丸":
        q = rng.uniform(.75, 1)
        p = np.stack([np.cos(t) * q, np.sin(t) / q], 1)
    else:
        r = 1 + sum(rng.normal(0, .22 / k) * np.cos(k * t + rng.uniform(0, 6.3)) for k in range(2, 6))
        p = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    c, s = np.cos(a := rng.uniform(0, 6.3)), np.sin(a)
    p = p @ np.float64([[c, s], [-s, c]])
    area = lambda p: .5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))           # noqa: E731
    return p * np.sqrt(np.pi * d * d / 4 / area(p))


def _fill(p):
    return lambda big, to: cv2.fillPoly(big, [to(p).reshape(-1, 1, 2)], 255, cv2.LINE_8, 4)


def make(folder, seed, pairs):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for no in range(pairs):
        kind = KINDS[no % len(KINDS)]
        rng = np.random.default_rng([seed, no])
        y, x = np.mgrid[:SIDE, :SIDE] / SIDE
        ground = 22000 + 1500 * np.sin(3 * x + rng.uniform(0, 6)) * np.cos(4 * y + rng.uniform(0, 6)) + 900 * cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)), (0, 0), 14) * 40
        for x0 in rng.permutation([22, 178, 334, 490])[:3]:                       # 前も今も変わらない、はっきりした縁（ぼけの手がかり）
            p = np.float64([[x0 - 5, 20], [x0 + 6, 24], [x0 + 5, 488], [x0 - 7, 492]])
            q, m = int(x0) - 16, np.zeros((SIDE * K, 32 * K), np.uint8)
            cv2.fillPoly(m, [np.int32(((p - (q, 0) + .5) * K - .5) * 16).reshape(-1, 1, 2)], 255, cv2.LINE_8, 4)
            m = cv2.resize(m, (32, SIDE), interpolation=cv2.INTER_AREA) / 255.
            a, b = max(0, q), min(SIDE, q + 32)
            ground[:, a:b] += 4000 * m[:, a - q:b - q]
        blur, sd, link = rng.uniform(.6, 1.5), 200., rng.uniform(0, .7)
        old, new, truth = ground.copy(), ground.copy(), []
        for k in rng.permutation(len(SPOTS))[:5]:
            at = np.float64(SPOTS[k]) + rng.uniform(-9, 9, 2)
            h = float(np.exp(rng.uniform(np.log(5), np.log(40))) * sd * rng.choice([-1, 1]))
            row = {"kind": kind, "at": at.round(3).tolist(), "cnr": round(abs(h) / sd, 2)}
            if kind in ("丸", "塊"):
                d = float(np.exp(rng.uniform(*np.log((3, 40) if kind == "丸" else (10, 50)))))
                row["area"] = _put(new, *_cover(_fill(_shape(rng, kind, d) + at), *at, 45), h)
            elif kind == "ひび":
                w, long = float(np.exp(rng.uniform(*np.log((.6, 6))))), float(rng.uniform(40, 110))
                s = np.linspace(-long / 2, long / 2, 120)
                turn = np.cumsum(rng.normal(0, .02, 120)) + .5 * np.sin(s / 25 + rng.uniform(0, 6)) + rng.uniform(0, 6.3)
                p = np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1), 0) * (s[1] - s[0])
                p += at - p.mean(0)
                n = np.stack([-np.sin(turn), np.cos(turn)], 1) * w / 2
                long = float(np.hypot(*np.diff(p, axis=0).T).sum()) + 1 / K
                row["path"] = p[::6].round(2).tolist()                          # 外れた時に、どこで見失ったかを見るため
                row.update(length=long, width=_put(new, *_cover(_fill(np.concatenate([p + n, (p - n)[::-1]])), *at, 75), h) / long)
            else:
                d = float(rng.uniform(8, 32))
                p = _shape(rng, "塊" if rng.random() < .5 else "丸", d)
                before = _put(old, *_cover(_fill(p + at), *at, 60), h)
                if kind == "動き":
                    far, way = float(np.exp(rng.uniform(np.log(.6), np.log(min(1.6 * d, 30))))), rng.uniform(0, 6.3)
                    step = far * np.float64([np.cos(way), np.sin(way)])
                    _put(new, *_cover(_fill(p + at + step), *at, 60), h)
                    row.update(move=step.tolist(), size=d)
                else:
                    g = 1 + float(rng.uniform(.03, .3)) * rng.choice([-1, 1])
                    row.update(area_change=_put(new, *_cover(_fill(p * g + at), *at, 60), h) - before, area_before=before)
            truth.append(row)
        names = {}
        for tag, v in (("ref", old), ("test", new)):
            n = rng.normal(0, 1, v.shape)
            n = cv2.GaussianBlur(n, (0, 0), link) if link > .25 else n
            v = cv2.GaussianBlur(v, (0, 0), blur) + n / n.std() * sd
            names[tag] = f"{no:03d}_{tag}.png"
            cv2.imwrite(str(out / names[tag]), np.uint16(np.clip(np.rint(v), 0, 65535)))
        rows.append({"no": no, "kind": kind, "blur": blur, **names, "truth": truth})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pairs} 組・{sum(len(r['truth']) for r in rows)} 個 → {out}")


def _load(where):
    path, name = where.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("part", path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(m)
    return getattr(m, name)


def _one(job):
    folder, r, where = job
    cv2.setNumThreads(1)
    t = time.perf_counter()
    got = _load(where)(str(Path(folder) / r["ref"]), str(Path(folder) / r["test"]))
    out = []
    for d in r["truth"]:
        x, y = d["at"]
        reach = 8 if d["kind"] in ("丸", "塊") else 12
        # その物に重なる答えのうち、いちばん近い物（違う所どうしは 130 px 以上離して置いてある）
        near = [c for c in got if c["box"][0] - reach <= x <= c["box"][0] + c["box"][2] + reach and c["box"][1] - reach <= y <= c["box"][1] + c["box"][3] + reach
                or np.hypot(c["at"][0] - x, c["at"][1] - y) < 45]
        out.append({**d, "blur": r["blur"], "pair": r["no"], "answers": near})
    return out, time.perf_counter() - t


WHAT = {"丸": ("area",), "塊": ("area",), "ひび": ("width", "length"), "動き": ("move",), "成長": ("area_change",)}


def judge(rows):
    """{(種類, 量): [(本当, 答え, 誤差), …]}。答えの無い物は (本当, None, None)"""
    out = {}
    for d in rows:
        if not d["answers"]:
            out.setdefault((d["kind"], "見つからない"), []).append((0, None, None))
            continue
        for q in WHAT[d["kind"]]:
            has = [c for c in d["answers"] if (c.get("size") or {}).get(q) is not None]
            lead = max(has, key=lambda c: c["px"], default=None)
            true = d[q]
            if lead is None:
                item = (true, None, None)
            else:
                v, e = lead["size"][q]
                item = (true, v, e)
            out.setdefault((d["kind"], q), []).append(item)
    return out


def table(rows):
    told = {}
    print(f"{'種類・量':<18}{'個':>4}{'答えた':>6}{'間違い 真ん中':>12}{'9割が入る幅':>12}{'範囲内(2倍)':>12}{'誤差の真ん中':>12}")
    for (kind, q), items in sorted(judge(rows).items()):
        if q == "見つからない":
            print(f"{kind}：見つからない {len(items)}")
            continue
        say = [i for i in items if i[1] is not None]
        if not say:
            print(f"{kind} {q}  答え無し {len(items)}")
            continue
        off = np.float64([np.linalg.norm(np.subtract(v, t)) for t, v, _ in say])
        rel = off if q in ("move", "width", "length") else off / np.float64([abs(t) for t, _, _ in say]) if q == "area" else off
        err = np.float64([np.nan if e is None else e for _, _, e in say])
        inside = float(np.mean(off <= 2 * err)) if np.isfinite(err).any() else np.nan
        size = np.float64([abs(t) if q == "area" else 1 for t, _, _ in say])
        unit = "%" if q == "area" else "px²" if q == "area_change" else "px"
        z = 100 if q == "area" else 1
        told[f"{kind}/{q}"] = {"n": len(items), "said": len(say), "median": float(np.median(rel)), "p90": float(np.quantile(rel, .9)), "inside": inside}
        print(f"{kind + ' ' + q:<18}{len(items):>4}{len(say):>7}{np.median(rel) * z:>11.2f} {unit}{np.quantile(rel, .9) * z:>11.2f} {unit}{100 * inside:>10.0f} %{np.nanmedian(err / size) * z:>11.2f} {unit}")
    return told


def run(folder, where, out, jobs):
    book = json.loads((Path(folder) / "truth.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(jobs) as p:
        got = list(p.map(_one, [(folder, r, where) for r in book["rows"]]))
    rows = [d for g, _ in got for d in g]
    told = table(rows)
    print(f"1 組 {np.mean([t for _, t in got]):.1f} 秒。合成の絵での値で、現場の合格の証明ではない")
    if out:
        Path(out).write_text(json.dumps({"seed": book["seed"], "told": told, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    s = a.add_subparsers(dest="what", required=True)
    m = s.add_parser("make")
    m.add_argument("folder")
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--pairs", type=int, default=60)
    r = s.add_parser("run")
    r.add_argument("folder")
    r.add_argument("--detector", default=str(Path(__file__).with_name("engine.py")) + ":sizes")
    r.add_argument("-o", "--out")
    r.add_argument("--jobs", type=int, default=4)
    q = a.parse_args()
    make(q.folder, q.seed, q.pairs) if q.what == "make" else run(q.folder, q.detector, q.out, q.jobs)
