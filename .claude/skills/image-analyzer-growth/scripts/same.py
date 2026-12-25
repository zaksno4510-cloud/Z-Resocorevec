"""整理・軽くする作業の前と後で、答えが同じかを確かめる台。全部の命令（compare・normal・mirror・past・motion・tree・gap・things・follow）を、画面の文・JSON・図までまとめて見比べる。

    python same.py make  素材/同じ                                  決まった種から素材を作る（1 分ほど）
    python same.py run   素材/同じ <zreso の場所> 答え/前 [--jobs 4] [--only compare]
    python same.py check 答え/前 答え/今 [--near 1e-6]

良くするための台ではない（良し悪しは bench.py など）。値が少し変わった時は、どの命令の、どの項目が、どれだけ変わったかを出す。
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(_k, "1")

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ("xray", "ct", "surface", "cel", "photon", "thermal", "colour", "weave")
RULES = {"xray": "xray", "ct": "values", "cel": "cel", "thermal": "values"}                  # 素材の種類 → 渡す決まりの名前。ほかは general


def make(root: Path) -> None:
    import cv2
    import numpy as np
    root.mkdir(parents=True, exist_ok=True)
    tool = lambda name, *more: subprocess.run([sys.executable, str(HERE / f"{name}.py"), *map(str, more)], check=True, stdout=subprocess.DEVNULL)      # noqa: E731
    tool("bench", "make", root / "pairs", "--seed", 77)
    tool("bench", "make-series", root / "series", "--seed", 77, "--fields", "xray,ct")
    tool("bench", "make-motion", root / "motion", "--seed", 77, "--fields", "xray,surface")
    tool("tilt", "make", root / "tilt", "--seed", 77, "--count", 1, "--clean", 0)
    tool("nest", "make", root / "nest", "--seed", 77, "--count", 2)
    tool("gaps", "make", root / "gap", "--seed", 77, "--count", 2)
    tool("welds", "make", root / "weld", "--seed", 77, "--goods", 5, "--count", 1, "--clean", 0)
    tool("breaths", "make", root / "breath", "--seed", 77, "--count", 1)
    sys.path[:0] = [str(HERE.parents[3] / "tests"), str(HERE.parents[3])]
    from make import balls
    from test_mirror import body
    put = lambda name, v: cv2.imencode(".tif", v)[1].tofile(root / name)                          # noqa: E731
    for s in range(4):
        put(f"人{s}.tif", body(s).stored)
    put("人今.tif", body(80, (85, 90, 5, 90)).stored)
    y, x = np.mgrid[:160, :200].astype(np.float32)
    board = (np.abs(x - 100) < 55) & (np.abs(y - 80) < 35)
    look = np.dstack([120 + 40 * np.sin(x / 5) * np.sin(y / 7) + 25 * (((x // 12) + (y // 10)) % 2), 90 + 30 * np.sin(x / 9), 60 + .4 * x])
    for s in range(6):                                        # 布の上の板。最後の一枚に傷
        r = np.random.default_rng([9, s])
        cloth = 60 + cv2.GaussianBlur(r.normal(0, 1, look.shape).astype(np.float32), (0, 0), 1.2) * 25
        v = np.where(board[..., None], look, cloth) + r.normal(0, 2, look.shape)
        if s == 5:
            v += (45 * np.exp(-((x - 110) ** 2 / 200 + (y - 72) ** 2 / 3)))[..., None]
        cv2.imencode(".png", np.uint8(np.clip(v, 0, 255)))[1].tofile(root / f"板{s}.png")
    r = np.random.default_rng(5)
    for t in range(3):                                        # 台帳：太る・動く・新しく出る
        items = [((60, 60), 20 + 1.5 * t, 180), ((60 + t, 150), 14, 60), ((150, 100), 24, 140)] + ([((150, 170), 9, 200)] if t else [])
        put(f"物{t}.tif", (balls((200, 210), items) + r.normal(0, 1.5, (200, 210))).astype(np.float32))
    for t in range(2):
        np.save(root / f"球{t}.npy", (balls((28, 60, 60), [((14, 20, 20), 7 + .4 * t, 400), ((14, 42, 40), 9, 700)], 0.) + r.normal(0, 8, (28, 60, 60))).astype(np.float32))
    _alone(root)
    off = np.zeros(cv2.imdecode(np.fromfile(next((root / "pairs").glob("xray_01_test.png")), np.uint8), -1).shape[:2], np.uint8)
    off[:, : off.shape[1] // 5] = 255
    cv2.imencode(".png", off)[1].tofile(root / "見ない所.png")
    print(f"素材 → {root}（{sum(f.is_file() for f in root.rglob('*'))} 個）")


def _alone(root: Path) -> None:
    """1 枚だけの検査の素材：同じ物の並び（一つに筋）と、面（筋と点）"""
    import cv2
    import numpy as np
    r, (y, x) = np.random.default_rng(7), np.mgrid[:420, :560].astype(np.float32)
    v = np.full(x.shape, 60., np.float32)
    for k in range(20):
        cy, cx = 55 + 102 * (k // 5) + r.uniform(-3, 3), 60 + 110 * (k % 5) + r.uniform(-3, 3)
        far = np.hypot(y - cy, x - cx)
        v += 110 / (1 + np.exp((far - 34) * 2.5)) - 95 / (1 + np.exp((far - 13) * 2.5))
        if k == 12:
            v -= 45 * np.exp(-((y - cy - 22 - .4 * (x - cx)) ** 2) / 2.5) * (np.abs(x - cx) < 12)
    put = lambda name, v, s: cv2.imencode(".png", np.uint8(np.clip(cv2.GaussianBlur(np.float32(v), (0, 0), .8) + r.normal(0, s, v.shape), 0, 255)))[1].tofile(root / name)      # noqa: E731
    put("並び.png", v, 2.)
    v = 140 + 12 * x / 560 + cv2.GaussianBlur(np.float32(r.normal(0, 1, x.shape)), (0, 0), 1.5) * 12
    v += 16 * np.exp(-((y - 90 - .25 * x) ** 2) / 4) * ((x > 180) & (x < 330)) - 40 * np.exp(-((y - 300) ** 2 + (x - 420) ** 2) / 14)
    put("面.png", v, 1.5)


def cases(d: Path) -> dict:
    """名前 → 命令（続けて行う物は、いくつか）。{o} は、その答えを入れるフォルダ"""
    out, p = {}, lambda *names: [str(d / n) for n in names]
    every = {f: sorted((d / "pairs").glob(f"{f}_*_ref.*")) for f in FIELDS}
    for f, refs in every.items():
        for k in (0, len(refs) // 2):
            out[f"compare_{f}_{k}"] = [["compare", str(refs[k]), str(refs[k]).replace("_ref.", "_test."), "--field", RULES.get(f, "general"), "-o", "{o}"]]
    out["compare_決まりなし"] = [["compare", *p("pairs/xray_01_ref.png", "pairs/xray_01_test.png"), "--leave", *p("見ない所.png"), "--cell", "40", "--things", "--spacing", ".1", "-o", "{o}"]]
    for q in sorted((d / "tilt").glob("*_ref.png")):
        out[f"compare_斜め_{q.name[:-8]}"] = [["compare", str(q), str(q).replace("_ref.", "_test."), "-o", "{o}"]]
    truth = json.loads((d / "weld/truth.json").read_text(encoding="utf-8"))
    for what, goods in truth["goods"].items():
        test = next(r for r in truth["rows"] if r["what"] == what)
        out[f"normal_{what}"] = [["normal", *p(*(f"weld/{g}" for g in goods)), "-o", "{o}/台帳.npz"], ["compare", "{o}/台帳.npz", *p(f"weld/{test['test']}"), "--field", "xray", "-o", "{o}"]]
    out["normal_板"] = [["normal", *p(*(f"板{k}.png" for k in range(5))), "--thing", "-o", "{o}/台帳.npz"], ["compare", "{o}/台帳.npz", *p("板5.png"), "-o", "{o}"]]
    out["normal_人"] = [["normal", "--people", *p(*(f"人{k}.tif" for k in range(4))), "-o", "{o}/台帳.npz"], ["compare", "{o}/台帳.npz", *p("人今.tif"), "-o", "{o}/人"], ["mirror", *p("人今.tif"), "--normals", "{o}/台帳.npz", "-o", "{o}/左右"]]
    out["mirror"] = [["mirror", *p("人今.tif"), "-o", "{o}"]]
    for f in ("xray", "ct"):
        many = sorted((d / "series").glob(f"{f}_00_p*.png"))
        days = json.loads((d / f"series/{f}_00.json").read_text(encoding="utf-8"))["days"]
        out[f"past_{f}"] = [["past", *map(str, many), "--when", *map(str, days[:len(many)]), "-o", "{o}"]]
    for q in sorted((d / "motion").glob("*_0[13]_ref.png")):
        out[f"motion_{q.name[:-8]}"] = [["motion", str(q), str(q).replace("_ref.", "_test."), "-o", "{o}"]]
    out["motion_基準点"] = [["motion", *p("motion/xray_01_ref.png", "motion/xray_01_test.png"), "--still", "256,0,256,512", "-o", "{o}"]]
    for k in range(2):
        out[f"tree_{k}"] = [["tree", *p(f"nest/{k:02d}_old.png", f"nest/{k:02d}_now.png"), "-o", "{o}"]]
    for q in sorted((d / "gap").glob("*_00_old.png")):
        out[f"gap_{q.name[:-8]}"] = [["gap", str(q), str(q).replace("_old.", "_now."), "-o", "{o}"]]
    learn = ["normal", *p(*(f"板{k}.png" for k in range(5))), "--thing", "-o", "{o}/台帳.npz"]
    out["look_全部"] = [learn, ["look", *p("板5.png"), "--before", *p("板0.png"), "--normal", "{o}/台帳.npz", "--mode", "all", "-o", "{o}"]]
    out["look_自動"] = [["look", *p("物2.tif"), "--before", *p("物0.tif", "物1.tif"), "-o", "{o}"]]
    out["compare_何枚も"] = [learn, ["compare", "{o}/台帳.npz", *p("板5.png"), "--more", *p("板4.png"), "-o", "{o}"]]
    out["colour"] = [["colour", *p("板5.png"), "-o", "{o}"]]
    out["colour_前と"] = [["colour", *p("板5.png"), "--before", *p("板0.png"), "-o", "{o}"]]
    out["alone_並び"] = [["alone", *p("並び.png"), "-o", "{o}"]]
    out["alone_面"] = [["alone", *p("面.png"), "-o", "{o}"]]
    out["things"] = [["things", *p("物2.tif"), "-o", "{o}"]]
    out["things_立体"] = [["things", *p("球1.npy"), "--solid", "-o", "{o}"]]
    out["follow"] = [["follow", *p("物0.tif", "物1.tif", "物2.tif"), "-o", "{o}"]]
    out["follow_立体"] = [["follow", *p("球0.npy", "球1.npy"), "--solid", "-o", "{o}"]]
    for q in sorted((d / "breath").glob("*_ref.npy"))[:2]:
        out[f"solid_{q.name[:-8]}"] = [["compare", str(q), str(q).replace("_ref.", "_test."), "--solid", "--field", "values", "--spacing", "1", "-o", "{o}"]]
    return out


def _one(job):
    name, lines, home, out = job
    sys.path.insert(0, home)
    from zreso.cli import main
    out.mkdir(parents=True, exist_ok=True)
    said, t = [], time.perf_counter()
    for words in lines:
        words, text = [w.replace("{o}", str(out)) for w in words], io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            try:
                code = main(words)
            except Exception as e:                            # noqa: BLE001
                code = f"落ちた {type(e).__name__}: {e}"
        said.append(f"$ {words[0]}　終わりの番号 {code}\n" + text.getvalue().replace(str(out), "{o}"))
    (out / "画面の文.txt").write_text("\n".join(said), encoding="utf-8")
    return name, round(time.perf_counter() - t, 1)


def run(root: Path, home: Path, out: Path, jobs: int, only: str) -> None:
    if out.exists():
        raise SystemExit(f"{out} は、もうあります。別の名前にしてください")
    todo = {n: q for n, q in cases(root.resolve()).items() if any(w in n for w in only.split(","))}
    t, times = time.perf_counter(), {}
    with ProcessPoolExecutor(jobs, max_tasks_per_child=1) as ex:
        for name, s in ex.map(_one, [(n, q, str(home.resolve()), out.resolve() / n) for n, q in todo.items()]):
            times[name] = s
            print(f"  {name} {s} 秒", flush=True)
    (out / "秒.json").write_text(json.dumps(times, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(times)} 個　{time.perf_counter() - t:.0f} 秒")


def _walk(a, b, near, at=""):
    """違う所（場所, 前, 今）"""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in {**a, **b}:
            if k != "version":
                yield from _walk(a.get(k, "（無い）"), b.get(k, "（無い）"), near, f"{at}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for k, (x, y) in enumerate(zip(a, b)):
            yield from _walk(x, y, near, f"{at}[{k}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(a - b) > near * max(1., abs(a), abs(b)):
            yield at, a, b
    elif a != b:
        yield at, a, b


def _stopped(out: Path) -> bool:
    """頼み方が違う・思いがけない失敗で終わった組か。両方の版で同じように止まると、何も比べていないのに「同じ」に見える"""
    return any(re.search(r"終わりの番号 (?![01]$)", q) for q in (out / "画面の文.txt").read_text(encoding="utf-8").splitlines())


def check(old: Path, new: Path, near: float) -> int:
    import cv2
    import numpy as np
    bad, before, after = 0, *(json.loads((q / "秒.json").read_text(encoding="utf-8")) for q in (old, new))
    names = [n for n in before if n in after]
    void = [n for n in names if _stopped(new / n) or _stopped(old / n)]
    names = [n for n in names if n not in void]
    for name in names:
        said, files = [], {str(f.relative_to(q / name)) for q in (old, new) for f in (q / name).rglob("*") if f.is_file()}
        for f in sorted(files):
            a, b = old / name / f, new / name / f
            if not (a.exists() and b.exists()):
                said.append(f"{f}：{'前' if a.exists() else '今'}だけにある")
            elif a.read_bytes() == b.read_bytes() or f.endswith(".html"):
                continue
            elif f.endswith(".json"):
                gap = list(_walk(*(json.loads(q.read_text(encoding="utf-8")) for q in (a, b)), near))
                if gap:
                    said.append(f"{f}：{len(gap)} 項目が違う　" + "　".join(f"{re.sub(r'^[.]', '', k)}: {x} → {y}"[:110] for k, x, y in gap[:4]))
            elif f.endswith(".png"):
                x, y = (cv2.imdecode(np.fromfile(q, np.uint8), -1) for q in (a, b))
                far = int(np.abs(x.astype(int) - y).max()) if x.shape == y.shape else 999
                if far > 1:
                    said.append(f"{f}：図が違う（いちばん大きい差 {far}、{np.mean(np.any(np.atleast_3d(x != y), -1)):.2%} の画素）" if far < 999 else f"{f}：図の大きさが違う")
            elif f.endswith(".npz"):
                x, y = np.load(a), np.load(b)
                far = {k: float(np.abs(np.float64(x[k]) - np.float64(y[k])).max()) for k in x.files if k in y.files and x[k].dtype.kind in "fiub" and x[k].shape == y[k].shape and x[k].size}
                if any(v > near * max(1., float(np.abs(np.float64(x[k])).max())) for k, v in far.items()) or set(x.files) != set(y.files):
                    said.append(f"{f}：台帳が違う　{ {k: float(f'{v:.3g}') for k, v in far.items() if v} }")
            elif f.endswith(".txt"):
                x, y = (q.read_text(encoding="utf-8").splitlines() for q in (a, b))
                rows = [(p, q) for p, q in zip(x, y) if p != q]
                said.append(f"{f}：{len(rows) + abs(len(x) - len(y))} 行が違う" + (f"　「{rows[0][0][:70]}」→「{rows[0][1][:70]}」" if rows else ""))
        if said:
            bad += 1
            print(f"✗ {name}")
            for q in said:
                print(f"    {q}")
    if void:
        print(f"✗ 比べる前に止まって、試験になっていない組 {len(void)}：" + "・".join(void))
    print(f"同じ {len(names) - bad}/{len(names)}　秒の合計 {sum(before[n] for n in names):.0f} → {sum(after[n] for n in names):.0f}")
    slow = sorted(names, key=lambda n: after[n] - before[n])
    print("速くなった " + "・".join(f"{n} {before[n]}→{after[n]}" for n in slow[:3]) + "　遅くなった " + "・".join(f"{n} {before[n]}→{after[n]}" for n in slow[::-1][:3]))
    return int(bad > 0 or bool(void))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("zreso", type=Path); q.add_argument("out", type=Path); q.add_argument("--jobs", type=int, default=4); q.add_argument("--only", default="")
    q = s.add_parser("check"); q.add_argument("old", type=Path); q.add_argument("new", type=Path); q.add_argument("--near", type=float, default=1e-6)
    a = p.parse_args()
    if a.do == "make":
        make(a.folder)
    elif a.do == "run":
        run(a.folder, a.zreso, a.out, a.jobs, a.only)
    else:
        sys.exit(check(a.old, a.new, a.near))
