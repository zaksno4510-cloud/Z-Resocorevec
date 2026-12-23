"""本物の基板写真（DeepPCB、MIT）で確かめる台。良品と不良の組・傷の枠つき。

    git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git 素材/pcb          （写真はリポジトリに入れない）
    python boards.py pick 素材/pcb                       作る時に見る組（dev）と、最後に一度だけ見る組（last）を先に決める
    python boards.py more 素材/pcb last2                 last を見た後で直した時の、まだ見ていない組を足す（見た組は使わない）
    python boards.py run  素材/pcb dev  [--field general] [-o 結果.json]

知っておく事（配布元の説明から）：
  * 写真は本物の基板だが、傷の多くは人が後から描き足した物
  * 明るさを白黒 2 色に直してあるので、「弱い濃さの違い」の確かめにはならない。確かめられるのは、位置合わせ・輪郭のゆらぎとの見分け・囲み方
当たり：傷の枠と知らせの枠の、どちらかの真ん中が、もう片方（＋3 px）に入る。知らせの枠が傷の枠の 25 倍より広い時は、当たりと数えない
余計：どの傷の枠（＋3 px）にも触らない知らせ
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
KINDS = {1: "切れ", 2: "つながり", 3: "欠け", 4: "とげ", 5: "余りの銅", 6: "穴"}
NEAR, WIDE = 3, 25


def pick(root: Path, seed=20261223) -> None:
    r, out = random.Random(seed), []
    for tag, name, n in (("dev", "trainval.txt", 44), ("last", "test.txt", 88)):
        groups = {}
        for line in (root / "PCBData" / name).read_text().splitlines():
            if line.strip():
                a = line.split()
                groups.setdefault(a[0].split("/")[0], []).append(a)
        some = [a for k in sorted(groups) for a in r.sample(sorted(groups[k]), min(n // len(groups) + 1, len(groups[k])))]
        r.shuffle(some)
        out += [{"set": tag, "image": a[0][:-4], "marks": a[1]} for a in some[:n]]
    (root / "pick.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({t: sum(o["set"] == t for o in out) for t in ("dev", "last")})


def more(root: Path, tag: str, n=88) -> None:
    old = json.loads((root / "pick.json").read_text(encoding="utf-8"))
    used, r, groups = {o["image"] for o in old}, random.Random(20261222 + len({o["set"] for o in old})), {}
    if tag in {o["set"] for o in old}:
        raise SystemExit(f"{tag} は、もうあります")
    for line in (root / "PCBData" / "test.txt").read_text().splitlines():
        if line.strip() and line.split()[0][:-4] not in used:
            groups.setdefault(line.split("/")[0], []).append(line.split())
    some = [a for k in sorted(groups) for a in r.sample(sorted(groups[k]), min(n // len(groups) + 1, len(groups[k])))]
    r.shuffle(some)
    (root / "pick.json").write_text(json.dumps(old + [{"set": tag, "image": a[0][:-4], "marks": a[1]} for a in some[:n]], indent=1), encoding="utf-8")
    print({tag: len(some[:n])})


def _one(job):
    root, row, field = job
    cv2.setNumThreads(1)
    from zreso.cli import rules
    from zreso.compare import compare
    from zreso.read import read
    base = Path(root) / "PCBData"
    marks = [[int(v) for v in l.split()] for l in (base / row["marks"]).read_text().splitlines() if l.strip()]
    t = time.perf_counter()
    try:
        got = compare(read(base / (row["image"] + "_temp.jpg")), read(base / (row["image"] + "_test.jpg")), rules(field))
    except Exception as e:                                   # 落ちた組も「見逃し」として数え、理由を残す
        return {"image": row["image"], "hits": [[m[4], False, m[:4], None] for m in marks], "false": [], "error": f"{type(e).__name__}: {e}", "seconds": 0.}
    took = time.perf_counter() - t
    rows = [(c["box"][0], c["box"][1], c["box"][0] + c["box"][2], c["box"][1] + c["box"][3], c["strength"]) for c in got["changes"]]
    inside = lambda a, b: b[0] - NEAR <= (a[0] + a[2]) / 2 <= b[2] + NEAR and b[1] - NEAR <= (a[1] + a[3]) / 2 <= b[3] + NEAR          # noqa: E731
    size = lambda a: max(1, a[2] - a[0]) * max(1, a[3] - a[1])                                                                        # noqa: E731
    touch = lambda a, b: a[0] <= b[2] + NEAR and b[0] <= a[2] + NEAR and a[1] <= b[3] + NEAR and b[1] <= a[3] + NEAR                    # noqa: E731
    best = [max((r[4] for r in rows if (inside(m, r) or inside(r, m)) and size(r) <= WIDE * size(m)), default=None) for m in marks]
    hits = [[m[4], b is not None, m[:4], b] for m, b in zip(marks, best)]
    return {"image": row["image"], "hits": hits, "false": [[*map(int, r[:4]), r[4]] for r in rows if not any(touch(r, m) for m in marks)], "told": len(rows), "maybe": len(got.get("maybe", [])), "threshold": got.get("threshold"),
            "error": got["why"] if got["verdict"] == "比べられない" else None, "place": got.get("place"), "seconds": round(took, 2)}


def run(root: Path, tag: str, field: str, out: Path | None) -> None:
    jobs = [(str(root), r, field) for r in json.loads((root / "pick.json").read_text(encoding="utf-8")) if r["set"] == tag]
    with ProcessPoolExecutor() as ex:
        rows = []
        for r in ex.map(_one, jobs):                         # 本物の絵は、組によって時間が大きく違う。止まって見えないように、一組ずつ書く
            rows.append(r)
            print(f"  {len(rows)}/{len(jobs)} {r['image']} {r['seconds']} 秒　見つけた {sum(h[1] for h in r['hits'])}/{len(r['hits'])}　余計 {len(r['false'])}　{r['error'] or ''}", file=sys.stderr, flush=True)
    if not rows:
        raise SystemExit(f"{tag} の組がありません（pick か more で作る）")
    hits = [h for r in rows for h in r["hits"]]
    print(f"{tag}・{field}：{len(rows)} 組　見つけた {sum(h[1] for h in hits)}/{len(hits)}（{sum(h[1] for h in hits) / len(hits):.1%}）　余計 {sum(len(r['false']) for r in rows) / len(rows):.2f}/枚　"
          f"落ちた・比べられない {sum(bool(r['error']) for r in rows)}　{sorted(r['seconds'] for r in rows)[len(rows) // 2]:.1f} 秒/組")
    print("　".join(f"{n} {sum(h[1] for h in hits if h[0] == k)}/{sum(h[0] == k for h in hits)}" for k, n in KINDS.items()))
    if out:
        out.write_text(json.dumps({"set": tag, "field": field, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("pick"); q.add_argument("root", type=Path)
    q = s.add_parser("run"); q.add_argument("root", type=Path); q.add_argument("set"); q.add_argument("--field", default="general"); q.add_argument("-o", "--out", type=Path)
    q = s.add_parser("more"); q.add_argument("root", type=Path); q.add_argument("set")
    a = p.parse_args()
    pick(a.root) if a.do == "pick" else more(a.root, a.set) if a.do == "more" else run(a.root, a.set, a.field, a.out)
