"""階層の素材と測り方：物が動く・太る・回る上に、所の変化が乗り、その所の中でも変わる

  python nest.py make <フォルダ> --seed 1 --count 24
  python nest.py run <フォルダ> <zreso のあるフォルダ> tree|compare
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIDE, SD = 480, 5.
EVENTS = ("無し", "新しい所", "濃くなった", "広がった", "消えた", "中の一部")
STATES = ("そのまま", "動いた", "太った", "痩せた", "回った", "動いて太った")


def _object(r, no):
    big = float(r.uniform(26, 46))
    return {"no": no, "R": big, "form": [float(r.uniform(.05, .16)), float(r.uniform(0, 7)), float(r.uniform(.03, .1)), float(r.uniform(0, 7))], "tone": float(r.choice([-1, 1]) * r.uniform(60, 150)),
            "grain": [[float(v) for v in (*r.uniform(-.8, .8, 2) * big, r.uniform(5, 10), r.normal(0, 14))] for _ in range(7)], "marks": []}


def _paint(v, o, at, scale, turn, marks):
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    c, s = np.cos(turn), np.sin(turn)
    u, w = x - at[0], y - at[1]
    u, w = (c * u + s * w) / scale, (-s * u + c * w) / scale              # 物の上の座標（大きさ 1 倍の時の px）
    t, q = np.arctan2(w, u), np.hypot(u, w)
    a, p, b, k = o["form"]
    edge = o["R"] * (1 + a * np.cos(2 * t + p) + b * np.cos(3 * t + k))
    inside = np.clip((edge - q) * scale + .5, 0, 1)
    body = np.full(v.shape, o["tone"], np.float32)
    for gx, gy, wide, high in o["grain"]:
        body += high * np.exp(-((u - gx) ** 2 + (w - gy) ** 2) / 2 / wide ** 2)
    for mx, my, wide, high in marks:
        body += high * np.clip((wide - np.hypot(u - mx, w - my)) * scale + .5, 0, 1)
    return v + inside * body


def scene(seed):
    r = np.random.default_rng([77, seed])
    ground = 1000 + 25 * (lambda g: g / g.std())(cv2.GaussianBlur(np.float32(r.normal(0, 1, (SIDE + 40, SIDE + 40))), (0, 0), 14))[20:-20, 20:-20]
    old, now, truth = ground.copy(), ground.copy(), []
    for no, (cx, cy) in enumerate([(x, y) for y in (90, 240, 390) for x in (90, 240, 390)][:9]):
        o = _object(r, no)
        at = np.float64([cx, cy]) + r.uniform(-12, 12, 2)
        state, event = STATES[int(r.integers(6))], EVENTS[int(r.integers(6))]
        spots = [np.float64([np.cos(t), np.sin(t)]) * q * o["R"] for t, q in zip(r.uniform(0, 7) + np.arange(3) * 2.1, r.uniform(.35, .55, 3))]
        sign = float(r.choice([-1, 1]))
        wide = float(r.uniform(3, 5)) if event != "中の一部" else float(r.uniform(8, 10))
        marks = [[*spots[0], wide, sign * float(r.uniform(35, 70))], [*spots[1], float(r.uniform(2.5, 4)), float(r.choice([-1, 1]) * r.uniform(35, 70))]]
        after, high, hot = [list(m) for m in marks], float(r.choice([12, 20, 32, 50])), None
        if event == "新しい所":
            hot = [*spots[2], float(r.uniform(2.5, 5.5)), float(r.choice([-1, 1])) * high]
            after.append(hot)
        elif event == "濃くなった":
            after[0][3] += sign * high
            hot = after[0]
        elif event == "広がった":
            after[0][2] *= float(r.uniform(1.3, 1.6))
            hot, high = after[0], abs(marks[0][3])
        elif event == "消えた":
            after.pop(0)
            hot, high = marks[0], abs(marks[0][3])
        elif event == "中の一部":
            hot = [spots[0][0] + float(r.uniform(-3, 3)), spots[0][1] + float(r.uniform(-3, 3)), float(r.uniform(2.5, 3.5)), sign * high]
            after.append(hot)
        go = r.uniform(2, 7) * (lambda t: np.float64([np.cos(t), np.sin(t)]))(r.uniform(0, 7)) if "動いて" in state or state == "動いた" else np.zeros(2)
        scale = float(r.uniform(1.04, 1.12)) if "太った" in state else float(1 / r.uniform(1.04, 1.12)) if state == "痩せた" else 1.
        turn = float(np.radians(r.choice([-1, 1]) * r.uniform(4, 14))) if state == "回った" else 0.
        old, now = _paint(old, o, at, 1., 0., marks), _paint(now, o, at + go, scale, turn, after)
        row = {"at": [*map(float, at)], "now": [*map(float, at + go)], "R": o["R"], "state": state, "move": [*map(float, go)], "scale": scale, "turn": float(np.degrees(turn)), "event": event}
        if hot:
            c, s = np.cos(turn) * scale, np.sin(turn) * scale
            t = np.arctan2(hot[1], hot[0])
            a, p, b, k = o["form"]
            row.update(high=high, wide=hot[2] * scale, spot=[float(at[0] + go[0] + c * hot[0] - s * hot[1]), float(at[1] + go[1] + s * hot[0] + c * hot[1])],
                       share=[float(np.degrees(t) % 360), float(np.hypot(*hot[:2]) / (o["R"] * (1 + a * np.cos(2 * t + p) + b * np.cos(3 * t + k))))])
        truth.append(row)
    lay = np.float64([r.uniform(-2, 2), r.uniform(-2, 2), r.uniform(-.4, .4)])                # 絵の全体のずれ（前の絵の側に付ける）
    M = cv2.getRotationMatrix2D(((SIDE - 1) / 2, (SIDE - 1) / 2), lay[2], 1.)
    M[:, 2] += lay[:2]
    old = cv2.warpAffine(old, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    gain = float(r.uniform(.9, 1.1))
    snap = lambda v: cv2.GaussianBlur(np.float32(v), (0, 0), .7) + (lambda n: n / n.std() * SD)(cv2.GaussianBlur(r.normal(0, 1, v.shape), (0, 0), .6))            # noqa: E731
    out = [np.uint16(np.clip(np.rint(10 * snap(v)), 0, 65535)) for v in (old * gain, now)]
    return out, truth, {"gain": gain, "lay": [*map(float, lay)]}


def make(folder, seed, count):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(count):
        (a, b), truth, whole = scene(1000 * seed + k)
        for n, v in (("old", a), ("now", b)):
            cv2.imencode(".png", v)[1].tofile(folder / f"{k:02d}_{n}.png")
        rows.append({"no": k, "things": truth, **whole})
    (folder / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    q = [t for r in rows for t in r["things"]]
    print(len(rows), "組・物", len(q), "・変化", {e: sum(t["event"] == e for t in q) for e in EVENTS})


def one(job):
    folder, home, how, no = job
    if home not in sys.path:
        sys.path.insert(0, home)
    cv2.setNumThreads(1)
    from time import time
    from zreso.read import read
    from zreso.cli import rules
    a, b = (read(Path(folder) / f"{no:02d}_{n}.png") for n in ("old", "now"))
    t = time()
    if how == "compare":
        from zreso.compare import compare
        got = compare(a, b, rules("general"))
        return no, {"spots": [{"at": c["at"], "px": c["px"], "kind": c["kind"]} for c in got["changes"]], "things": []}, time() - t
    from zreso.tree import tree
    got = tree(a, b, rules("general"))
    nodes = got["nodes"]
    return no, {"things": [n for n in nodes if n["level"] == "物"], "spots": [{"at": n["now"]["at"] if n["now"] else n["mapped"], "px": (n["now"] or n["was"])["size"][0], "kind": n["history"][-1], "parent": n["parent"], "share": n["share"], "id": n["id"]}
                                                                          for n in nodes if n["level"] in ("所", "中") and n["history"][-1] not in ("同じ", "中が変わった")]}, time() - t


def run(folder, home, how, verbose=False):
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))["rows"]
    with ProcessPoolExecutor(4) as ex:
        got = {no: (g, s) for no, g, s in ex.map(one, [(str(folder), str(Path(home).resolve()), how, r["no"]) for r in truth])}
    hit, kinds, names, extra, seconds, seen = {}, {}, {}, 0, [], [0, 0]
    off = {"動き px": [], "太り %": [], "回り 度": [], "向き 度": [], "縁まで %": []}
    sure = {"動き px": [], "太り %": [], "回り 度": []}
    for r in truth:
        g, s = got[r["no"]]
        seconds.append(s)
        used = set()
        for t in r["things"]:
            node = min(g["things"], key=lambda n: np.hypot(*np.subtract((n["now"] or n["was"])["at"], t["now"])), default=None)
            node = node if node and node["now"] and node["was"] and np.hypot(*np.subtract(node["now"]["at"], t["now"])) < .5 * t["R"] else None
            seen[0] += node is not None
            seen[1] += 1
            if node and node.get("own"):
                w = node["own"]
                c, q = np.subtract(node["was"]["at"], t["at"]), np.radians(t["turn"])                # 動きは「前の絵での物の真ん中」で言うので、正解も同じ点で
                true = np.array(t["move"]) + t["scale"] * np.array([np.cos(q) * c[0] - np.sin(q) * c[1], np.sin(q) * c[0] + np.cos(q) * c[1]]) - c
                for key, mine, goal in (("動き px", w["move"], true), ("太り %", [w["scale"]], [100 * (t["scale"] - 1)]), ("回り 度", [w["turn"]], [t["turn"]])):
                    if mine[0] is None or mine[0][0] is None:
                        continue
                    for (v, e), u in zip(mine, goal):
                        off[key].append(abs(v - u))
                        sure[key].append(abs(v - u) < 2 * e)
            if t["event"] == "無し":
                continue
            near = [k for k, q in enumerate(g["spots"]) if k not in used and np.hypot(*np.subtract(q["at"], t["spot"])) < t["wide"] + 3 and q["px"] < 6 * np.pi * (t["wide"] + 1) ** 2]
            key = (t["event"], "強" if t["high"] >= 30 else "弱")
            hit.setdefault(key, [0, 0])
            hit[key][0] += bool(near)
            hit[key][1] += 1
            used |= set(near)
            if near and how == "tree":
                q = g["spots"][min(near, key=lambda k: np.hypot(*np.subtract(g["spots"][k]["at"], t["spot"])))]
                kinds.setdefault(t["event"], {}).setdefault(q["kind"], 0)
                kinds[t["event"]][q["kind"]] += 1
                names.setdefault(t["event"], [0, 0])
                names[t["event"]][0] += node is not None and q["id"].split("-")[0] == node["id"]
                names[t["event"]][1] += 1
                off["向き 度"].append(abs((q["share"]["way"] - t["share"][0] + 180) % 360 - 180))
                off["縁まで %"].append(100 * abs(q["share"]["out"] - t["share"][1]))
        extra += len(g["spots"]) - len(used)
        if verbose:
            for k, q in enumerate(g["spots"]):
                if k not in used:
                    t = min(r["things"], key=lambda t: np.hypot(*np.subtract(q["at"], t["now"])))
                    print("   余計", r["no"], q.get("id"), q["kind"], [round(v) for v in q["at"]], "広さ", round(q["px"]), "番地", q.get("share"), "｜その物：", t["state"], t["event"], [round(v) for v in t.get("spot", [])])
    print(f"{folder.name}　{how}　{np.median(seconds):.1f} 秒/組")
    for e in EVENTS[1:]:
        print(f"  {e}：" + "　".join(f"{w} {hit[(e, w)][0]}/{hit[(e, w)][1]}" for w in ("弱", "強") if (e, w) in hit) + (f"　言い方 {kinds.get(e)}　親が合う {names.get(e)}" if how == "tree" else ""))
    a = np.array(list(hit.values()))
    print(f"  合計 {a[:, 0].sum()}/{a[:, 1].sum()}　余計 {extra}（{extra / len(truth):.2f}/枚）")
    if how == "tree":
        print(f"  物に番号が付いた {seen[0]}/{seen[1]}　" + "　".join(f"{k}：中央 {np.median(v):.2f}・9割 {np.quantile(v, .9):.2f}" + (f"・±2倍に入る {np.mean(sure[k]):.0%}" if k in sure else "") for k, v in off.items() if v))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--count", type=int, default=24)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("home"); q.add_argument("how", choices=("tree", "compare")); q.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    make(a.folder, a.seed, a.count) if a.do == "make" else run(a.folder, a.home, a.how, a.verbose)
