"""1 枚だけでの異常検出の素材と、数える台。答えの分かっている合成の絵（自作）。

  並び：同じ形の物が並ぶ絵。一つだけ違う（無い・大きさ・ずれ・欠け・汚れ・ふさがり・向き・つながり）か、全部ふつう
  面　：なめらかな面。細い筋・割れ・点・へこみ・薄いしみか、何も無い
使い方：python scripts/alone.py make <出す所> <seed の始め> <組数>
        python scripts/alone.py run  <素材> <zreso のあるフォルダ> <並列> [-o 結果.json] [--only 並び|面|種類]
"""
import json, os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(_k, "1")
from pathlib import Path
import cv2
import numpy as np
H, W, UP = 360, 480, 4
ROW = {"穴": ("無い", "大きさ", "ずれ", "欠け", "ふさがり"), "ボルト": ("無い", "大きさ", "欠け", "汚れ"), "はんだ": ("無い", "大きさ", "汚れ", "つながり"), "端子": ("無い", "ずれ", "欠け", "つながり"), "錠剤": ("欠け", "汚れ", "大きさ"), "タイル": ("欠け", "汚れ", "割れ")}
FLAT = ("塗装", "ヘアライン", "フィルム", "コンクリート", "樹脂", "透過")
MARK = ("筋", "割れ", "点", "へこみ", "しみ")


def noise(r, h, w, s, k=1.):
    v = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), s)
    return k * v / v.std()


def place(v, poly, colour, on=None):
    m = np.zeros(v.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(np.rint(q)) for q in (poly if isinstance(poly, list) else [poly])], 1)
    v[m > 0] = colour if on is None else on[m > 0]
    return m > 0


def ring(c, rad, n=72, turn=0., stretch=1.):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([np.cos(t) * stretch, np.sin(t) / stretch], 1) * rad
    k, q = np.cos(turn), np.sin(turn)
    return p @ np.float64([[k, q], [-q, k]]) + c


def finish(v, r, grain=2., soft=.7, colour=True):
    v = cv2.GaussianBlur(np.float32(v), (0, 0), soft * UP)
    v = cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)
    v = v if v.ndim == 3 else np.dstack([v] * 3)
    y, x = np.mgrid[-.5:.5:H * 1j, -.5:.5:W * 1j]
    v = v * (1 + r.uniform(-.12, .12) * x + r.uniform(-.12, .12) * y)[..., None]
    g = r.normal(0, grain, v.shape) if colour else np.repeat(r.normal(0, grain, (H, W, 1)), 3, 2)
    return np.uint8(np.clip(np.rint(v + g), 0, 255))


def row(kind, what, seed):
    """(絵, 違う所の印 か None, 並んでいる数)"""
    r = np.random.default_rng([seed, list(ROW).index(kind), 0 if what is None else 1 + ROW[kind].index(what)])
    h, w = H * UP, W * UP
    metal = lambda base: base + noise(r, h // 4, w // 4, 1.2, 3.).repeat(4, 0).repeat(4, 1) + cv2.blur(r.normal(0, 1, (h, w)).astype(np.float32), (161, 1)) * 14           # noqa: E731
    hot = np.zeros((h, w), bool)
    if kind in ("穴", "はんだ", "端子", "タイル"):
        rows, cols = {"穴": (4, 6), "はんだ": (3, 8), "端子": (2, 14), "タイル": (4, 5)}[kind]
        rows, cols = rows + int(r.integers(0, 2)), cols + int(r.integers(0, 2))
        gx, gy = w * .84 / cols, h * .8 / rows
        turn = np.radians(r.uniform(-4, 4))
        c = np.float64([[(j - (cols - 1) / 2) * gx, (i - (rows - 1) / 2) * gy] for i in range(rows) for j in range(cols)])
    elif kind == "ボルト":
        n, big = int(r.integers(8, 15)), .36 * h
        t = 2 * np.pi * np.arange(n) / n + r.uniform(0, 1)
        c, gx, gy, turn = np.stack([np.cos(t), np.sin(t)], 1) * big, 2 * np.pi * big / n, 0, 0.
    else:
        c, tries = [], 0
        n = int(r.integers(12, 22))
        while len(c) < n and tries < 9000:
            tries += 1
            p = np.float64([r.uniform(-.42, .42) * w, r.uniform(-.4, .4) * h])
            if all(np.hypot(*(p - q)) > 46 * UP for q in c):
                c.append(p)
        c, gx, gy, turn = np.float64(c), 60 * UP, 0, 0.
    k, q = np.cos(turn), np.sin(turn)
    c = c @ np.float64([[k, q], [-q, k]]) + [w / 2 + r.uniform(-3, 3) * UP, h / 2 + r.uniform(-3, 3) * UP]
    c = c + r.normal(0, .35 * UP, c.shape)
    n = len(c)
    bad = int(r.integers(0, n)) if what else -1
    grey = lambda v: np.dstack([v] * 3).astype(np.float32)                                          # noqa: E731
    size = {"穴": min(gx, gy) * r.uniform(.2, .28), "ボルト": min(gx * .3, 17 * UP), "はんだ": min(gx, gy) * r.uniform(.26, .32), "端子": gx * .24, "錠剤": 15 * UP, "タイル": 0}[kind]
    v = {"穴": lambda: grey(metal(150)), "ボルト": lambda: grey(metal(105)), "はんだ": lambda: grey(noise(r, h // 4, w // 4, 1., 2.).repeat(4, 0).repeat(4, 1)) + np.float32([40, 95, 55]), "端子": lambda: grey(metal(60)), "錠剤": lambda: grey(metal(70)), "タイル": lambda: grey(metal(90))}[kind]()
    if kind == "ボルト":
        place(v, ring([w / 2, h / 2], .47 * h, 200), (165, 165, 168), grey(metal(165)))
        place(v, ring([w / 2, h / 2], .2 * h, 200), (30, 30, 30))
    if kind == "端子":                                            # 部品の体
        a = [w / 2, h / 2]
        place(v, np.float64([[-.45 * w, -.12 * h], [.45 * w, -.12 * h], [.45 * w, .12 * h], [-.45 * w, .12 * h]]) @ np.float64([[k, q], [-q, k]]) + a, (28, 28, 30))
    if kind == "はんだ":                                          # 配線：並びでない、ただの線
        for _ in range(6):
            i, j = r.integers(0, n, 2)
            cv2.line(v, tuple(int(t) for t in c[i]), (int(c[i][0]), int(c[j][1])), (60, 125, 75), 3 * UP)
    for i, p in enumerate(c):
        s, moved, act = size * (1 + r.normal(0, .012)), np.zeros(2), what if i == bad else None
        area = ring(p, max(size * 1.25, 6 * UP))
        if act == "無い":
            place(hot, area, True)
            if kind == "ボルト":
                place(v, ring(p, s * .55), (45, 42, 42))
            if kind == "はんだ":
                place(v, ring(p, s * .8), (150, 120, 70))
            continue
        if act == "大きさ":
            s *= r.choice([r.uniform(.68, .82), r.uniform(1.2, 1.34)])
        if act == "ずれ":
            t = r.uniform(0, 6.28)
            moved = np.float64([np.cos(t), np.sin(t)]) * (r.uniform(.14, .24) * min(gx, gy or gx) if kind != "端子" else r.uniform(.22, .32) * gx) * ([1, 1] if kind != "端子" else [1, .3])
        p = p + moved
        tone = 1 + r.normal(0, .02)
        if kind == "穴":
            rim = ring(p, s)
            place(v, ring(p, s * 1.12), (185, 185, 185))
            m = place(v, rim, (32, 32, 34))
            if act == "欠け":                                      # 縁が欠けて、外へ広がった
                t = r.uniform(0, 6.28)
                place(v, ring(p + np.float64([np.cos(t), np.sin(t)]) * s * 1.02, s * r.uniform(.3, .42), 12), (36, 36, 38))
            if act == "ふさがり":
                t, w_ = r.uniform(0, 6.28), r.uniform(.45, 1.)
                Y, X = np.mgrid[:h, :w]
                v[m & ((X - p[0]) * np.cos(t) + (Y - p[1]) * np.sin(t) > s * (1 - w_))] = (118, 116, 112)
        elif kind == "ボルト":
            t = r.uniform(0, 1.047)
            place(v, ring(p, s * 1.28), np.float32([140, 140, 142]) * tone)
            face = ring(p, s, 6, t)
            m = place(v, face, np.float32([198, 198, 200]) * tone)
            place(v, ring(p, s * .5), np.float32([182, 182, 184]) * tone)
            if act == "欠け":
                a, b = face[int(r.integers(0, 6))], face[int(r.integers(0, 6))]
                place(v, ring(a, s * r.uniform(.42, .6), 9), (138, 138, 140))
            if act == "汚れ":
                t = r.uniform(0, 6.28)
                spot = np.zeros((h, w), bool)
                place(spot, ring(p + np.float64([np.cos(t), np.sin(t)]) * s * .45, s * r.uniform(.3, .5), 11, 0, 1.2), True)
                v[spot & m] = np.float32([150, 92, 52]) * r.uniform(.85, 1.1)
        elif kind == "はんだ":
            place(v, ring(p, s * 1.15), np.float32([190, 160, 90]) * tone)
            m = place(v, ring(p, s), np.float32([160, 162, 168]) * tone)
            t = p + np.float64([-.25, -.28]) * s
            place(v, ring(t, s * r.uniform(.3, .36)), (245, 245, 248))
            if act == "汚れ":
                t = r.uniform(0, 6.28)
                place(v, ring(p + np.float64([np.cos(t), np.sin(t)]) * s * .5, s * r.uniform(.28, .4), 9), (70, 55, 45))
            if act == "つながり":
                far = [int(j) for j in np.argsort(np.hypot(*(c - p).T))[1:3]]
                g = c[far[0]]
                cv2.line(v, tuple(int(t) for t in p), tuple(int(t) for t in g), (165, 166, 172), int(s * .7))
                place(hot, [ring((p + g) / 2, np.hypot(*(p - g)) * .5), ring(p, s * 1.25), ring(g, s * 1.25)], True)
        elif kind == "端子":
            up = -1 if (p[1] - h / 2) * k - (p[0] - w / 2) * q < 0 else 1
            box = np.float64([[-s, 0], [s, 0], [s, up * gy * .5], [-s, up * gy * .5]])
            off = np.float64([p[0], p[1] - up * gy * .22])
            if act == "欠け":
                box[2:, 1] *= r.uniform(.45, .7)
            place(v, box @ np.float64([[k, q], [-q, k]]) + off, np.float32([200, 198, 190]) * tone)
            area = np.float64([[-s, 0], [s, 0], [s, up * gy * .5], [-s, up * gy * .5]]) * 1.2 @ np.float64([[k, q], [-q, k]]) + off
            if act == "つながり":
                j = i + 1 if (i + 1) % (n // rows if rows else n) else i - 1
                g = c[j]
                y = up * gy * r.uniform(.05, .2)
                cv2.line(v, tuple(int(t) for t in (p[0], p[1] + y)), tuple(int(t) for t in (g[0], g[1] + y)), (205, 203, 198), int(s * 1.1))
                place(hot, ring((p + g) / 2 + [0, y], gx * .6), True)
        elif kind == "錠剤":
            t = r.uniform(0, 6.28)
            m = place(v, ring(p, s, 72, t, 1.25), np.float32([225, 205, 150]) * tone)
            place(v, ring(p + [-3 * UP, -3 * UP], s * .35, 72, t, 1.25), np.float32([236, 220, 172]) * tone)
            a = np.float64([np.cos(t), np.sin(t)])
            if act == "欠け":
                place(v, ring(p + a * s * 1.25, s * r.uniform(.4, .6), 9), None, grey(metal(70)))
            if act == "汚れ":
                e = r.uniform(0, 6.28)
                place(v, ring(p + np.float64([np.cos(e), np.sin(e)]) * s * .4, s * r.uniform(.2, .32), 9), (150, 110, 80))
        else:
            box = np.float64([[-gx, -gy], [gx, -gy], [gx, gy], [-gx, gy]]) / 2 * .93
            m = place(v, box @ np.float64([[k, q], [-q, k]]) + p, None, grey(noise(r, h // 8, w // 8, 2., 2.).repeat(8, 0).repeat(8, 1)) + np.float32([188, 182, 170]) * (1 + r.normal(0, .012)))
            area = box * 1.05 @ np.float64([[k, q], [-q, k]]) + p
            if act == "欠け":
                a = box[int(r.integers(0, 4))] @ np.float64([[k, q], [-q, k]]) + p
                chip = ring(a, min(gx, gy) * r.uniform(.16, .26), 9)
                place(v, chip, (92, 90, 88))
                place(hot, chip, True)
            if act == "汚れ":
                a = p + np.float64([r.uniform(-.25, .25) * gx, r.uniform(-.25, .25) * gy])
                place(v, ring(a, min(gx, gy) * r.uniform(.08, .16), 13, 1., 1.3), (150, 128, 100))
            if act == "割れ":
                a, P, e = r.uniform(0, 6.28), [p - [r.uniform(.1, .3) * gx, r.uniform(-.3, .3) * gy]], r.uniform(-.6, .6)
                for _ in range(12):
                    e += r.normal(0, .3)
                    P.append(P[-1] + 5 * UP * np.float64([np.cos(e), np.sin(e)]))
                line = np.zeros((h, w), np.uint8)
                cv2.polylines(line, [np.int32(np.array(P))], False, 1, int(r.uniform(1., 1.8) * UP))
                v[(line > 0) & m] -= r.uniform(45, 75)
        if act and act != "つながり":
            place(hot, area, True)
            if act == "ずれ":
                place(hot, area - moved, True)
    pic = finish(v, r)
    return pic, (cv2.resize(np.uint8(hot), (W, H), interpolation=cv2.INTER_AREA) > 0) if what else None, n


def flat(kind, what, seed):
    r = np.random.default_rng([seed, 50 + FLAT.index(kind), 0 if what is None else 1 + MARK.index(what)])
    h, w = H * UP, W * UP
    y, x = np.mgrid[-.5:.5:h * 1j, -.5:.5:w * 1j].astype(np.float32)
    small = lambda s, k: cv2.resize(noise(r, H, W, s, k), (w, h), interpolation=cv2.INTER_CUBIC)                     # noqa: E731
    if kind == "塗装":
        v, grain = 150 + 45 * r.uniform(-1, 1) * x + 45 * r.uniform(-1, 1) * y + small(3., 2.), 1.2
    elif kind == "ヘアライン":
        v, grain = 160 + 25 * r.uniform(-1, 1) * x + cv2.GaussianBlur(cv2.blur(r.normal(0, 1, (h, w)).astype(np.float32), (301, 1)), (0, 0), 1.2) * 90, 1.5
    elif kind == "フィルム":
        v, grain = 205 + 8 * x, 2.5
    elif kind == "コンクリート":
        v, grain = 140 + small(1., 5.) + small(4., 4.) + small(25., 5.), 2.
        for _ in range(int(r.integers(12, 30))):                    # もとからある、小さい気泡
            cv2.circle(v, (int(r.integers(0, w)), int(r.integers(0, h))), int(r.uniform(.6, 1.6) * UP), float(r.uniform(95, 115)), -1)
    elif kind == "樹脂":
        v, grain = 120 * np.exp(-1.6 * ((x - r.uniform(-.2, .2)) ** 2 + (y - r.uniform(-.2, .2)) ** 2)) + 50, 1.
    else:
        v, grain = 90 + 70 * (1 / (1 + np.exp(-(x - r.uniform(-.1, .1)) * 6))) + small(1.2, 3.), 4.
    s = float(np.hypot(grain, {"塗装": 2., "ヘアライン": 5., "フィルム": 0., "コンクリート": 8., "樹脂": 0., "透過": 3.}[kind]))      # 面のざらつき
    hot, sign = np.zeros((h, w), np.uint8), r.choice([-1, 1])
    if what:
        c = np.float64([r.uniform(.2, .8) * w, r.uniform(.2, .8) * h])
        if what in ("筋", "割れ"):
            a, long = r.uniform(0, 6.28), r.uniform(45, 130) * UP
            if (c[0] - w / 2) * np.cos(a) + (c[1] - h / 2) * np.sin(a) > 0:
                a += np.pi
            if kind == "ヘアライン" and abs(np.sin(a)) < .35:
                a += 1.
            P = [c]
            for _ in range(int(long // (5 * UP))):
                a += r.normal(0, .02 if what == "筋" else .3)
                P.append(P[-1] + 5 * UP * np.float64([np.cos(a), np.sin(a)]))
            cv2.polylines(hot, [np.int32(P)], False, 1, max(1, int(r.uniform(.7, 1.6) * UP)))
            v = np.where(hot > 0, v + (sign if what == "筋" else -1) * r.uniform(4.5, 9) * s, v)
        elif what == "点":
            rad = r.uniform(1.2, 4) * UP
            cv2.fillPoly(hot, [np.int32(ring(c, rad, 11, r.uniform(0, 3), r.uniform(1, 1.2)))], 1)
            v = np.where(hot > 0, v + sign * r.uniform(5, 10) * s * (1.6 if rad < 2 * UP else 1), v)
        elif what == "へこみ":
            rad, a = r.uniform(8, 16) * UP, r.uniform(0, 6.28)
            Y, X = np.mgrid[:h, :w].astype(np.float32)
            d = np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / 2 / (rad / 1.6) ** 2)
            v = v + d * ((X - c[0]) * np.cos(a) + (Y - c[1]) * np.sin(a)) / rad * r.uniform(5, 9) * s
            cv2.circle(hot, tuple(int(t) for t in c), int(rad), 1, -1)
        else:
            rad = r.uniform(9, 20) * UP
            m = np.zeros((h, w), np.float32)
            cv2.fillPoly(m, [np.int32(ring(c, rad, 14, r.uniform(0, 3), r.uniform(1, 1.3)) + r.normal(0, rad * .06, (14, 2)))], 1.)
            hot = np.uint8(m > 0)
            v = v + cv2.GaussianBlur(m, (0, 0), 2.5 * UP) * sign * r.uniform(1.6, 3) * s
    pic = finish(v, r, grain, colour=False)[..., 0]
    return pic, (cv2.resize(hot, (W, H), interpolation=cv2.INTER_AREA) > 0) if what else None


def make(root, first, n):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(first, first + n):
        for kind, whats in ROW.items():
            for what in (None, *whats):
                name = f"r{list(ROW).index(kind)}_{0 if what is None else 1 + whats.index(what)}_{s}"
                pic, hot, many = row(kind, what, s)
                cv2.imwrite(str(root / f"{name}.png"), pic[..., ::-1])
                if hot is not None:
                    cv2.imwrite(str(root / f"{name}_mark.png"), np.uint8(hot) * 255)
                rows.append({"name": name, "group": "並び", "kind": kind, "what": what, "many": many})
        for kind in FLAT:
            for what in (None, *MARK):
                name = f"f{FLAT.index(kind)}_{0 if what is None else 1 + MARK.index(what)}_{s}"
                pic, hot = flat(kind, what, s)
                cv2.imwrite(str(root / f"{name}.png"), pic)
                if hot is not None:
                    cv2.imwrite(str(root / f"{name}_mark.png"), np.uint8(hot) * 255)
                rows.append({"name": name, "group": "面", "kind": kind, "what": what})
    (root / "list.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(rows), "枚")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))


def _one(job):
    root, name, group, lib = job
    sys.path[:0] = [lib]
    cv2.setNumThreads(1)
    from zreso.read import read
    p, t = read(root / f"{name}.png"), time.time()
    m = cv2.imread(str(root / f"{name}_mark.png"), 0) if (root / f"{name}_mark.png").exists() else None
    try:
        if group == "並び":
            from zreso import alone as peers
            got = peers.compare(p)
        else:
            from zreso import alone as plain
            got = plain.compare(p)
    except Exception as e:
        return name, None, f"{type(e).__name__}: {e}", round(time.time() - t, 1)
    hot = np.zeros(p.stored.shape[:2], bool) if m is None else cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0
    rows, marks = [], got["_"].get("marks")
    for sure, many in ((True, got["changes"]), (False, got["maybe"])):
        for r in many:
            on = marks == r["no"] if marks is not None and (marks == r["no"]).any() else None
            x, y, w, h = (int(q) for q in r["box"][:4])
            hit = bool(hot[on].any()) if on is not None else bool(hot[max(0, y):y + h, max(0, x):x + w].any())
            rows.append((sure, hit, r["kind"], r["px"], r["strength"], r.get("times_goods"), [round(q) for q in r["at"][:2]], (r.get("peers") or {}).get("alike"), {"z": r["peers"].get("times"), "chance": r["peers"].get("chance")} if "peers" in r else r.get("plain")))
    more = {"verdict": got["verdict"], **({"many": got["peers"]["many"], "free": got["peers"]["turned"], "order": got["peers"]["order"]} if "peers" in got else {})}
    return name, rows, more, round(time.time() - t, 1)


def run(root, lib, jobs, out, only):
    from concurrent.futures import ProcessPoolExecutor
    rows = [r for r in json.loads((root / "list.json").read_text()) if only in (None, r["group"], r["kind"]) or r["what"] == only]
    T, all_ = {}, []
    with ProcessPoolExecutor(jobs) as ex:
        for r, (name, got, more, t) in zip(rows, ex.map(_one, [(root, r["name"], r["group"], lib) for r in rows])):
            all_.append({**r, "got": got, "more": more, "s": t})
            q = T.setdefault((r["group"], r["kind"], r["what"]), [])
            q.append((got, more, t, r.get("many")))
            print(name, r["kind"], r["what"], more if got is None else (more, [g[:6] + g[7:] for g in got[:6]]), t, flush=True)
    if out:
        Path(out).write_text(json.dumps(all_, ensure_ascii=False, default=float))
    print("\n群　種類　違い　見つけた（候補まで）/枚　余計（確か・候補）/枚　秒")
    for (g, k, w), q in T.items():
        ok = [x[0] for x in q if x[0] is not None]
        print(g, k, w or "ふつう", "" if w is None else f"{sum(any(a[0] and a[1] for a in x) for x in ok)}({sum(any(a[1] for a in x) for x in ok)})/{len(q)}", f"余計 {sum(a[0] and not a[1] for x in ok for a in x) / max(len(ok), 1):.2f}・{sum(not a[0] and not a[1] for x in ok for a in x) / max(len(ok), 1):.2f}", f"だめ {len(q) - len(ok)}", f"{np.mean([x[2] for x in q]):.1f}秒")
    for g in ("並び", "面"):
        q = [x for (a, _, w), v in T.items() if a == g and w for x in v]
        c = [x for (a, _, w), v in T.items() if a == g for x in v if x[0] is not None]
        if q:
            print(f"{g} 全部：{sum(any(a[0] and a[1] for a in x[0] or []) for x in q)}({sum(any(a[1] for a in x[0] or []) for x in q)})/{len(q)}　余計 {sum(a[0] and not a[1] for x in c for a in x[0]) / max(len(c), 1):.2f}・{sum(not a[0] and not a[1] for x in c for a in x[0]) / max(len(c), 1):.2f} /枚")


if __name__ == "__main__" and sys.argv[1] == "run":
    a = sys.argv
    run(Path(a[2]), a[3], int(a[4]), a[a.index("-o") + 1] if "-o" in a else None, a[a.index("--only") + 1] if "--only" in a else None)
