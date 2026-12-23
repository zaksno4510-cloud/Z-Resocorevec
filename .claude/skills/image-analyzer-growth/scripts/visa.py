"""本物の基板写真（VisA、Amazon、CC BY 4.0）で確かめる台。別々の個体を、手で置き直して撮った写真。

    curl -s https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar | python -I visa.py pick 1cls.csv 素材/visa      （1.9 GB を流しながら、選んだ 288 枚だけを取り出す。写真はリポジトリに入れない）
    python visa.py normal 素材/visa <zreso の場所> --refs 8 [--scale .5] [--only-thing]           良品の台帳を作る（--only-thing：台は見ない）
    python visa.py run    素材/visa <zreso の場所> 調整 [--refs 8] [-o 結果.json]   （確かめ は、版を固めてから一度だけ）

1cls.csv は https://github.com/amazon-science/spot-diff の split_csv にある（Apache-2.0）。
知っておく事：
  * 傷は人が本物の基板に付けた物。良品の写真にも、個体の違い（部品の付き方・印刷の有無・糸くず）がある
  * 傷の印は、配布元の人が付けた物。印の無い本物の違いを知らせても「余計」に数えるので、余計は多めに出る
当たり：傷の印（近い印は一つにまとめる）に、知らせの形が触る。余計：どの印にも触らない知らせ
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import csv
import json
import random
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

THINGS = "pcb1", "pcb2", "pcb3", "pcb4"
NEAR = 6                 # px（縮めた後）：印と知らせが、これより近ければ触っている


def pick(table: Path, root: Path, seed=1) -> None:
    """中のコードは動かさない。名前が一覧と同じ物だけを、こちらで決めた名前で書く"""
    root.mkdir(parents=True, exist_ok=True)
    groups, want, rows, r = {}, {}, [], random.Random(seed)
    for q in csv.DictReader(open(table)):
        if q["object"] in THINGS:
            groups.setdefault((q["object"], q["split"], q["label"]), []).append(q)
    for (thing, split, label), v in sorted(groups.items()):
        v = sorted(v, key=lambda q: q["image"])
        r.shuffle(v)
        for k, q in enumerate(v[:12 if split == "train" else 20]):
            end = Path(q["image"]).suffix.lower()
            if end not in (".jpg", ".jpeg", ".png"):
                continue
            name = f"{thing}_{'ok' if label == 'normal' else 'ng'}_{'ref' if split == 'train' else 'test'}{k:02d}"
            want[q["image"]] = name + end
            rows.append({"object": thing, "use": "基準" if split == "train" else "調整" if k < 10 else "確かめ", "label": label, "image": name + end, "from": q["image"], "mask": None})
            if q["mask"]:
                want[q["mask"]] = rows[-1]["mask"] = name + "_mask.png"
    left = dict(want)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as t:
        for m in t:
            n = m.name.lstrip("./").removeprefix("VisA/")
            if m.isfile() and n in left and m.size < 20_000_000:
                (root / left.pop(n)).write_bytes(t.extractfile(m).read())
    (root / "list.json").write_text(json.dumps({"rows": rows, "missing": sorted(left)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(want) - len(left)} 枚取り出した。見つからない {len(left)}")


def _read(path, scale):
    import cv2
    from zreso.read import read
    p = read(path)
    if scale != 1:                                           # 縮めても、値は小数のまま持つ
        ends = p.limits
        p.stored = cv2.resize(p.stored.astype("float32"), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        p.spacing, p.missing, p.limits = None, None, ends
    return p


def _rules(field):
    from zreso.cli import rules
    return rules(field)


def _normal(job):
    root, zreso, thing, refs, scale, start, only = job
    sys.path.insert(0, zreso)
    import cv2
    cv2.setNumThreads(1)
    from zreso import normal as N
    t = time.perf_counter()
    rows = [q for q in json.loads((Path(root) / "list.json").read_text(encoding="utf-8"))["rows"] if q["object"] == thing and q["use"] == "基準"][start:start + refs]
    p = N.build([_read(Path(root) / q["image"], scale) for q in rows], **({"thing": True} if only else {}))
    out = Path(root) / f"normal_{thing}_{refs}_{scale:g}_{Path(zreso).name}.npz"
    N.save(p, out)
    return thing, round(time.perf_counter() - t, 1), p.notes


def _one(job):
    root, zreso, q, refs, scale, field, draw, fix = job
    sys.path.insert(0, zreso)
    for f in filter(None, fix.split(",")):                   # 決まりの数を変えて試す時：compare.GOODS=0 など
        (part, name), value = f.split("=")[0].split("."), f.split("=")[1]
        setattr(__import__(f"zreso.{part}", fromlist=[name]), name, float(value))
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    from zreso import normal as N
    from zreso.compare import compare
    t, root = time.perf_counter(), Path(root)
    test = _read(root / q["image"], scale)
    ref = N.load(root / f"normal_{q['object']}_{refs}_{scale:g}_{Path(zreso).name}.npz") if refs > 1 else _read(root / f"{q['object']}_ok_ref00.jpg", scale)
    try:
        got = compare(ref, test, _rules(field))
    except Exception as e:                                   # 落ちた組も見逃しに数える
        got = {"changes": [], "verdict": "比べられない", "why": f"落ちた {type(e).__name__}: {e}"}
    marks = np.zeros(test.stored.shape[:2], np.uint8)
    if q["mask"]:
        marks = np.uint8(cv2.resize(np.float32(cv2.imread(str(root / q["mask"]), 0) > 0), marks.shape[::-1], interpolation=cv2.INTER_AREA) > .1)
    n, lab = cv2.connectedComponents(cv2.dilate(marks, np.ones((2 * NEAR + 1,) * 2, np.uint8)), connectivity=8)
    hit, extra, maybe, extra_maybe, first = {}, [], {}, 0, None
    for place, c in enumerate(got["changes"] + got.get("maybe", [])):
        x, y, w, h = c["box"]
        seen, sure = set(np.unique(lab[got["_"]["marks"] == c["no"]])) - {0}, place < len(got["changes"])
        for k in seen:
            (hit if sure else maybe).setdefault(int(k), []).append([c["strength"], c.get("times_goods")])
        if seen:
            first = first or place + 1
        elif sure:
            extra.append([x, y, w, h, c["strength"], c.get("times_goods"), c["px"], c.get("kind")])
        else:
            extra_maybe += 1
    if draw:                                                 # 赤：配布元の傷の印、黄：当たりの知らせ、水色：余計な知らせ
        big = cv2.resize(np.uint8(np.clip(test.stored[..., ::-1], 0, 255)), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        up = lambda m: cv2.findContours(cv2.resize(np.uint8(m), big.shape[1::-1], interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]          # noqa: E731
        for c in got["changes"]:
            x, y, w, h = c["box"]
            colour = (255, 255, 0) if [x, y, w, h] in [e[:4] for e in extra] else (0, 255, 255)
            cv2.drawContours(big, up(got["_"]["numbers"] == c["no"]), -1, colour, 1)
            cv2.putText(big, f"{c['strength']:.0f}", (2 * (x + w), 2 * y), cv2.FONT_HERSHEY_SIMPLEX, .4, colour, 1, cv2.LINE_AA)
        cv2.drawContours(big, up(marks), -1, (0, 0, 255), 1)
        Path(draw).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(draw) / q["image"]), big)
    return {"image": q["image"], "object": q["object"], "label": q["label"], "marks": n - 1, "hit": hit, "maybe": maybe, "extra": extra, "extra_maybe": extra_maybe, "first": first, "told": len(got["changes"]), "place": got.get("place"), "focus": got.get("focus"), "threshold": got.get("threshold"),
            "error": got.get("why") if got["verdict"] == "比べられない" else None, "seconds": round(time.perf_counter() - t, 1)}


def show(rows) -> None:
    for name in (*THINGS, "全部"):
        g = [r for r in rows if name in (r["object"], "全部")]
        ok, ng = ([r for r in g if r["label"] == l] for l in ("normal", "anomaly"))
        if g:
            mid = lambda v: sorted(v)[len(v) // 2] if v else 0                                                                                  # noqa: E731
            both = sum(len({*r["hit"], *r["maybe"]}) for r in ng)
            top = [r["first"] for r in ng if r["first"]]
            print(f"{name:5s} 傷の印を見つけた {sum(len(r['hit']) for r in ng)}/{sum(r['marks'] for r in ng)}（候補も入れて {both}）　傷が上から 1 番 {sum(k == 1 for k in top)}・3 番まで {sum(k <= 3 for k in top)}/{len(ng)} 枚　候補の余計/枚 {sum(r['extra_maybe'] for r in g) / len(g):.1f}　傷のある絵で一つは見つけた {sum(bool(r['hit']) for r in ng)}/{len(ng)}　"
                  f"余計/枚 良品 {sum(len(r['extra']) for r in ok) / max(len(ok), 1):.1f}（真ん中 {mid([len(r['extra']) for r in ok])}）・傷あり {sum(len(r['extra']) for r in ng) / max(len(ng), 1):.1f}　"
                  f"何も言わなかった良品 {sum(not r['told'] for r in ok)}/{len(ok)}　比べられない {sum(bool(r['error']) for r in g)}　{mid([r['seconds'] for r in g])} 秒/枚")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("pick"); q.add_argument("table", type=Path); q.add_argument("root", type=Path)
    for do in ("normal", "run"):
        q = s.add_parser(do); q.add_argument("root", type=Path); q.add_argument("zreso", type=Path); q.add_argument("--refs", type=int, default=8); q.add_argument("--scale", type=float, default=.5)
        q.add_argument("--things", default=",".join(THINGS)); q.add_argument("--jobs", type=int, default=4)
        if do == "normal":
            q.add_argument("--only-thing", action="store_true", help="台（下に敷いた布）は見ない")
    q.add_argument("use", choices=("調整", "確かめ")); q.add_argument("--most", type=int, default=99); q.add_argument("--field", default="general"); q.add_argument("--draw", type=Path); q.add_argument("--fix", default=""); q.add_argument("-o", "--out", type=Path)
    a = p.parse_args()
    if a.do == "pick":
        pick(a.table, a.root)
    elif a.do == "normal":
        with ProcessPoolExecutor(a.jobs) as ex:
            for g in ex.map(_normal, [(str(a.root), str(a.zreso.resolve()), t, a.refs, a.scale, 0, a.only_thing) for t in a.things.split(",")]):
                print(*g, flush=True)
    else:
        rows, count = [], {}
        for r in json.loads((a.root / "list.json").read_text(encoding="utf-8"))["rows"]:
            k = r["object"], r["label"]
            if r["use"] == a.use and r["object"] in a.things.split(",") and count.get(k, 0) < a.most:
                count[k] = count.get(k, 0) + 1
                rows.append(r)
        with ProcessPoolExecutor(a.jobs) as ex:
            got = []
            for g in ex.map(_one, [(str(a.root), str(a.zreso.resolve()), r, a.refs, a.scale, a.field, a.draw and str(a.draw), a.fix) for r in rows]):
                got.append(g)
                print(f"  {g['image']} {g['seconds']} 秒　印 {len(g['hit'])}/{g['marks']}　余計 {len(g['extra'])}　{g['error'] or ''}", file=sys.stderr, flush=True)
        show(got)
        if a.out:
            a.out.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
