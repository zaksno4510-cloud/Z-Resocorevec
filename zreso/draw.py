"""答えを、人が見る図にする。8 bit に落とすのは、ここだけ。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .report import AGES, BLUE, EASED, GREEN, ORANGE, PURPLE, RED, SORTS, USUAL, YELLOW, sorts
from .say import phrase

MARK = {"増えた": RED, "消えた": BLUE, "動いた（元の所）": YELLOW, "動いた（来た所）": YELLOW, "形が変わった": YELLOW, "変わった": PURPLE, "左右で違う": GREEN, "丸い影": ORANGE, "範囲の外": ORANGE,
        "ここだけ小さい": YELLOW, "ここだけ大きい": YELLOW, "並びから外れている": YELLOW, "並びの中で、ここだけ無い": BLUE, "ここだけ、様子が違う": PURPLE, "ここだけ、全体の濃さが違う": PURPLE}


def save(path, picture) -> None:
    path = Path(path)
    ok, data = cv2.imencode(path.suffix or ".png", picture)
    if not ok:
        raise OSError(phrase("{0} に書けません", path.name))
    data.tofile(path)                                        # 日本語の名前でも書ける


def look(v: np.ndarray, lo=None, hi=None, inverted=False) -> np.ndarray:
    """値を、見える明るさに。両端 0.5 % は切る。"""
    v = np.asarray(v, np.float32)
    v = v[..., :3] if v.ndim == 3 and v.shape[2] >= 3 else v[..., 0] if v.ndim == 3 else v
    good = v[np.isfinite(v)]
    if lo is None:
        lo, hi = np.percentile(good, (.5, 99.5)) if good.size else (0, 1)
        if hi <= lo:
            lo, hi = float(good.min()) if good.size else 0, float(good.max()) if good.size else 1
    g = np.clip((np.nan_to_num(v, nan=float(lo)) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    g = 255 - g if inverted else g
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g[..., ::-1].copy()


def _number(img, no, x, y, colour):
    size = max(.5, img.shape[1] / 900)
    y = max(int(14 * size / .5), y)
    side = max(1, round(1.5 * size))
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):      # 白い縁。太い字で縁を描くと、字の間隔が変わって重ならない
        cv2.putText(img, str(no), (x + dx * side, y + dy * side), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, str(no), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def changes_picture(got: dict, test) -> np.ndarray:
    """左：基準（重ねた後）　右：調べる絵。印の番号は、文の番号と同じ。灰の斜線は、比べていない所。"""
    v = np.nan_to_num(test.values, nan=0.)
    pics = []
    a, see = got["_"].get("ref"), got["_"].get("see")
    lo, hi = (np.percentile(v[see] if see is not None and see.any() else v, (.5, 99.5)))
    hi = hi if hi > lo else lo + 1
    for one in ([a] if a is not None else []) + [v]:
        img = look(one, lo, hi, test.inverted)
        if see is not None:
            y, x = np.indices(see.shape)
            blind = ~see | got["_"].get("blind", False)
            img[blind & ((x + y) % 8 < 2)] = (150, 150, 150)
        for c in got["changes"]:
            x, y, w, h = c["box"]
            cv2.rectangle(img, (x - 4, y - 4), (x + w + 3, y + h + 3), MARK[c["kind"]], max(1, img.shape[1] // 700), cv2.LINE_AA)
            _number(img, c["no"], x - 4, y - 7, MARK[c["kind"]])
        pics.append(img)
    return cv2.copyMakeBorder(pics[0], 0, 0, 0, 0, cv2.BORDER_CONSTANT) if len(pics) == 1 else np.hstack([pics[0], np.full((v.shape[0], 8, 3), 255, np.uint8), pics[1]])


def colour_picture(got: dict, test, by: str = "sort") -> np.ndarray:
    """調べる絵を灰にして、違う所に、種類（SORTS）の色を付ける。灰：正常変動の範囲　斜線：比べていない所
    by="group" なら、変わり方の色（赤：増えた　青：消えた　黄：場所や形が変わった　紫：濃さや色が変わった）"""
    sort = {no: k for k, many in sorts(got).items() for no in many}
    colour = lambda c: SORTS[sort[c["no"]]][3] if by == "sort" else MARK[c["kind"]]                                     # noqa: E731
    grey = look(np.nan_to_num(test.values, nan=0.), inverted=test.inverted)
    img = cv2.cvtColor(cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    marks, see = got["_"].get("marks"), got["_"].get("see")
    if marks is not None:
        img[got["_"]["usual"]] = .65 * img[got["_"]["usual"]] + .35 * np.float32(USUAL)
        img[got["_"]["eased"]] = .6 * img[got["_"]["eased"]] + .4 * np.float32(EASED)
        for c, a in [(c, .75) for c in got["changes"]] + [(c, .45) for c in got["maybe"]]:
            at = marks == c["no"]
            img[at] = (1 - a) * img[at] + a * np.float32(colour(c))
    img = img.astype(np.uint8)
    if see is not None:
        y, x = np.indices(see.shape)
        img[(~see | got["_"].get("blind", False)) & ((x + y) % 8 < 2)] = (150, 150, 150)
    for c in got["changes"]:
        x, y, w, h = c["box"]
        _number(img, c["no"], x + w + 3, y + h // 2 + 4, (30, 30, 30))
    for c in got.get("maybe", []):
        x, y, w, h = c["box"]
        cv2.circle(img, (x + w // 2, y + h // 2), max(w, h) // 2 + 7, colour(c), 1, cv2.LINE_AA)
    return img


def solid_picture(got: dict, test) -> np.ndarray:
    """違う所のある断面を、強い順に 9 枚まで並べた図"""
    x, v = got["_"], test.values
    lo, hi = (-160, 240) if test.unit == "HU" else np.percentile(v[x["see"]], (.5, 99.5))
    show = list(dict.fromkeys(int(round(c["at"][2])) for c in got["changes"] + got["maybe"]))[:9] or [len(v) // 2]
    tiles = []
    for k in sorted(show):
        img = look(v[k], lo, hi).astype(np.float32)
        for c, a in [(c, .7) for c in got["changes"]] + [(c, .4) for c in got["maybe"]]:
            m = x["marks"][k] == c["no"]
            img[m] = (1 - a) * img[m] + a * np.float32(MARK[c["kind"]])
        img = img.astype(np.uint8)
        for c in got["changes"]:
            bx, by, bz, w, h, d = c["box"]
            if bz <= k < bz + d:
                _number(img, c["no"], bx + w + 2, by + h // 2 + 4, (30, 30, 30))
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (90, 90, 90), 1)
        cv2.putText(img, phrase("{0}/{1}", k + 1, len(v)), (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    n = min(3, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % n)
    return np.vstack([np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)])


def colour_of(n: int) -> tuple:
    """番号の色。番号から計算するので、同じ番号はいつも同じ色。"""
    h = (n * 0.61803398875) % 1
    c = cv2.cvtColor(np.uint8([[[int(h * 179), 170, 235]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(q) for q in c)


def things_picture(v: np.ndarray, lab: np.ndarray, inverted=False, skip: set = frozenset()) -> np.ndarray:
    """物の番号を色で重ねる。立体は、物の一番多い断面。"""
    if v.ndim == 3:
        own = np.where(np.isin(lab, list(skip)), 0, lab) if skip else lab
        k = int((own > 0).sum((1, 2)).argmax())
        v, lab = v[k], lab[k]
    img = look(v, inverted=inverted).astype(np.float32)
    for n in np.unique(lab):
        if n == 0 or n in skip:
            continue
        m = lab == n
        img[m] = .6 * img[m] + .4 * np.float32(colour_of(int(n)))
    img = img.astype(np.uint8)
    for n in np.unique(lab):
        if n and n not in skip:
            y, x = np.nonzero(lab == n)
            _number(img, int(n), int(x.mean()) - 4, int(y.mean()) + 4, (30, 30, 30))
    return img


def sheet_picture(got: dict, test) -> np.ndarray:
    """今の絵に、物に貼ったシートを写した図。上と左の字が番号（左の字 - 上の数）。違いが乗っているマスに色を付け、番号を書く"""
    from .sheet import letters
    cells, plan = got["_"]["cells"], got["sheet"]
    big = max(1, round(900 / max(cells.shape)))               # 小さい絵は、字が読める大きさに
    img = np.repeat(np.repeat(look(np.nan_to_num(test.values, nan=0.), inverted=test.inverted), big, 0), big, 1).astype(np.float32)
    C = np.repeat(np.repeat(cells, big, 0), big, 1)
    rows = {r["no"]: r for r in got["cells"]}
    kind = {c["no"]: c["kind"] for c in got["changes"]}
    for no, r in rows.items():
        if r["changes"]:
            at = C == no
            img[at] = .7 * img[at] + .3 * np.float32(MARK[kind[r["changes"][0]["no"]]])
    line = np.zeros(C.shape, bool)
    line[1:] |= C[1:] != C[:-1]
    line[:, 1:] |= C[:, 1:] != C[:, :-1]
    img[line] = .35 * img[line] + .65 * np.float32((200, 170, 60))
    img = cv2.copyMakeBorder(img.astype(np.uint8), 26, 0, 40, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    write = lambda s, x, y, q=.45, c=(30, 30, 30): cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, q, c, 1, cv2.LINE_AA)      # noqa: E731
    r, c = np.divmod(np.maximum(C - 1, 0), plan["cols"])
    for k in range(plan["cols"]):                             # 字は、そのマスの列・行が写っている所のまん中に
        x = np.nonzero(((c == k) & (C > 0)).any(0))[0]
        if len(x):
            write(str(k + 1), 40 + x.mean() - 5 * len(str(k + 1)), 17)
    for k in range(plan["rows"]):
        y = np.nonzero(((r == k) & (C > 0)).any(1))[0]
        if len(y):
            write(letters(k), 10, 26 + y.mean() + 5)
    for q in got["changes"]:
        if q["cells"]:
            x, y, w, _ = q["box"]
            _number(img, q["no"], int(40 + (x + w) * big + 3), int(26 + q["at"][1] * big + 4), (30, 30, 30))
    return img


def past_picture(got: dict, S: np.ndarray, inverted=False) -> np.ndarray | None:
    """違う所ごとに、同じ場所を古い順に並べた図。上の数字は何枚目か、左の数字は違いの番号。下の棒は、まわりとの差（細い線は ±）"""
    rows = [c for c in got["changes"] if "course" in c][:12]
    if not rows:
        return None
    lines, side = [], 112
    for c in rows:
        x, y, w, h = c["box"]
        r = int(max(18, .9 * max(w, h) + 8))
        cx, cy = x + w // 2, y + h // 2
        cut = [cv2.copyMakeBorder(np.nan_to_num(v), r, r, r, r, cv2.BORDER_REPLICATE).reshape(v.shape[0] + 2 * r, v.shape[1] + 2 * r, -1)[cy:cy + 2 * r + 1, cx:cx + 2 * r + 1] for v in S]
        lo, hi = np.percentile(np.stack(cut), (.5, 99.5))
        q = np.float64([[np.nan, np.nan] if a is None else [a, b] for a, b in c["course"]])
        low, top = min(0., np.nanmin(q[:, 0] - q[:, 1])), max(0., np.nanmax(q[:, 0] + q[:, 1]))
        at = lambda v, low=low, top=top: int(round(4 + 40 * (top - v) / max(top - low, 1e-12)))        # noqa: E731
        tiles = [np.full((side + 50, 34, 3), 255, np.uint8)]
        cv2.putText(tiles[0], str(c["no"]), (6, side // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
        for k, v in enumerate(cut):
            img = cv2.resize(look(v, lo, max(hi, lo + 1e-9), inverted), (side, side), interpolation=cv2.INTER_NEAREST)
            _number(img, k + 1, 5, 18, (30, 30, 30))
            bar = np.full((50, side, 3), 255, np.uint8)
            cv2.line(bar, (0, at(0)), (side, at(0)), (190, 190, 190), 1)
            if np.isfinite(q[k, 0]):
                a, b = sorted((at(0), at(q[k, 0])))
                cv2.rectangle(bar, (side // 2 - 14, a), (side // 2 + 14, b), MARK[c["kind"]], -1)
                cv2.line(bar, (side // 2, at(q[k, 0] + q[k, 1])), (side // 2, at(q[k, 0] - q[k, 1])), (30, 30, 30), 1)
            tiles.append(np.hstack([np.vstack([img, bar]), np.full((side + 50, 5, 3), 255, np.uint8)]))
        lines.append(np.hstack(tiles))
        lines.append(np.full((8, lines[-1].shape[1], 3), 255, np.uint8))
    return np.vstack(lines)


def motion_picture(got: dict, test) -> np.ndarray:
    """動きの地図。矢印は動いた向き（長さは見やすく伸ばしてある。上の帯の x の数だけ）、色は動いた量（薄い黄→濃い赤）。小さい点は「動いていない」、印の無い所は「分からない」"""
    grey = look(np.nan_to_num(test.values, nan=0.), inverted=test.inverted)
    img = cv2.cvtColor(cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    big = max(1, int(np.ceil(900 / max(img.shape[:2]))))
    img = cv2.resize(img, None, fx=big, fy=big, interpolation=cv2.INTER_CUBIC if big > 1 else cv2.INTER_AREA)
    img = (img * .55 + 95).clip(0, 255).astype(np.uint8)
    size = np.hypot(got["move"][..., 0], got["move"][..., 1])
    top = float(size[got["moved"]].max()) if got["moved"].any() else 1.
    k = 1.15 * got["grid"] / top
    for i, j in np.argwhere(got["known"]):
        p = np.float64([got["x"][i, j], got["y"][i, j]])
        if not got["moved"][i, j]:
            cv2.circle(img, tuple(int(v) for v in (p + .5) * big), 2, (120, 90, 40), -1, cv2.LINE_AA)
            continue
        q, s = p + got["move"][i, j] * k, float(size[i, j]) / top
        c = tuple(int(v) for v in (1 - s) * np.float64([90, 215, 250]) + s * np.float64([30, 20, 170]))
        a, b = (tuple(int(v) for v in (z + .5) * big) for z in (p, q))
        cv2.arrowedLine(img, a, b, (255, 255, 255), 4, cv2.LINE_AA, tipLength=.3)
        cv2.arrowedLine(img, a, b, c, 2, cv2.LINE_AA, tipLength=.3)
    wide = cv2.resize(np.uint8(got["lost"]), None, fx=got["grid"] * big, fy=got["grid"] * big, interpolation=cv2.INTER_NEAREST)
    cv2.drawContours(img, cv2.findContours(wide, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, RED, 2, cv2.LINE_AA)          # 赤い枠：形が合わず、動きを測れない所
    for r in got["parts"]:
        x, y, w, h = (int(v * big) for v in r["box"])
        cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1, cv2.LINE_AA)
        _number(img, r["no"], x + 3, y + 20, (30, 30, 30))
    head = np.full((40, img.shape[1], 3), 255, np.uint8)      # 上の帯：矢印を何倍に伸ばしたかと、色の目盛り
    if got["moved"].any():
        cv2.putText(head, phrase("arrow x{0:.3g}    0", k), (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
        for q in range(160):
            head[12:28, 200 + q] = (1 - q / 159) * np.float64([90, 215, 250]) + q / 159 * np.float64([30, 20, 170])
        cv2.putText(head, f"{top:.3g} px", (370, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([head, img])


TREE = {"新しい": RED, "新しい所": RED, "濃くなった": RED, "広がった": RED, "消えた": BLUE, "薄くなった": BLUE, "縮んだ": BLUE, "分かれた": YELLOW, "くっついた": YELLOW}


def tree_picture(got: dict, test) -> np.ndarray:
    """左：今の絵に、物の形と番号。右：物ごとに動き・大きさ・回りを差し引いて残った違い（赤：増えた　青：減った）"""
    v = np.nan_to_num(test.values, nan=0.)
    big = max(1, round(900 / max(v.shape[:2])))
    grow = lambda q: np.repeat(np.repeat(q, big, 0), big, 1)                                           # noqa: E731
    left = grow(look(v, inverted=test.inverted))
    right = (.5 * left + 110).astype(np.uint8)
    s = got.get("noise") or 1.
    for q in got["_"]["sheets"]:
        z = grow(np.clip(q["D"] / (6 * s), -1, 1))[..., None]
        m = grow(q["m"])
        right[m] = np.where(z > 0, 255 - z * (255 - np.float32(RED)), 255 + z * (255 - np.float32(BLUE)))[m].astype(np.uint8)
        for img in (left, right):
            cv2.drawContours(img, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (170, 150, 60), 1, cv2.LINE_AA)
    for n in got["nodes"][1:]:
        at = [int(c * big) for c in (n["now"] or {"at": n.get("mapped") or n["was"]["at"]})["at"]]
        if n["level"] == "物":
            if n["history"] == ["同じ"] and (n["now"] or n["was"])["size"][0] < 400:      # 変わっていない小さな物まで書くと、重なって読めない
                continue
            for img in (left, right):
                _number(img, n["id"], at[0] - 6, at[1] + 6, (30, 30, 30))
        elif n["history"] not in (["同じ"], ["中が変わった"]):
            r = int(big * (np.sqrt((n["now"] or n["was"])["size"][0] / np.pi) + 4))
            colour = TREE.get(n["history"][0].split("・")[0], PURPLE)
            for img in (left, right):
                cv2.circle(img, at, r, colour, 2, cv2.LINE_AA)
                _number(img, n["id"], at[0] + r + 2, at[1] + 5, colour)
    return np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])


def gaps_picture(got: dict, test) -> np.ndarray:
    """今の絵に、測った所（赤：広がった　青：狭くなった　黄：同じ　灰：片方で測れない）"""
    v = np.nan_to_num(test.values, nan=0.)
    big = max(1, round(1000 / max(v.shape[:2])))
    img = np.repeat(np.repeat(look(v, inverted=test.inverted), big, 0), big, 1).copy()
    to = lambda p: tuple(int(round((c + .5) * big)) for c in p)                                          # noqa: E731
    for g in got["gaps"]:
        q = g["now"] or g["was"]
        if q is None:
            continue
        colour = {"広がった": RED, "狭くなった": BLUE, "分からない": (130, 130, 130)}.get(g["history"], YELLOW)
        cv2.line(img, to(q["from"]), to(q["to"]), colour, 2, cv2.LINE_AA)
        for p in (q["from"], q["to"]):
            cv2.circle(img, to(p), 3, colour, -1, cv2.LINE_AA)
        x, y = to(np.add(q["from"], q["to"]) / 2)
        text = f"<{q['under']:g}" if "under" in q else f"{q['gap'][0]:.1f}"
        if g["change"] and g["history"] != "同じ":
            text += phrase(" ({0:+.1f})", g['change'][0])
        _number(img, text, x + 8, y - 6, colour)
    used = {str(n) for g in got["gaps"] for n in g["things"] or ()}
    for name, at in got["_"]["named"]:
        if used and str(name) not in used:                    # 測っていない物の番号は書かない（重なって読めなくなる）
            continue
        x, y = to(at)
        _number(img, name, x - 6, y + 6, (30, 30, 30))
    return img


def tint_picture(got: dict, test, which: str = "wide") -> np.ndarray:
    """左：元の絵　右：灰色の絵に、層（palette.LAYERS）の色。wide：絵の全体の下地と違う所だけ　near：すぐ近くの下地と違う所も。濃いほど、下地の色から遠い。斜線：暗くて見ていない所"""
    img, r = look(test.values, inverted=test.inverted), got["_"]
    kind, far = r["layers"][which], r["wide"]["times"] / got["line"]
    if which == "near":
        far = np.maximum(far, r["near"]["times"] / got["near"]["line"])
    t = np.clip((far - 1) / 3, 0, 1)[..., None]
    out = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)                 # 元の色と混ざらないように、地は灰色にする
    for k, (thin, deep) in {1: ((150, 190, 110), (70, 150, 30)), 2: ((60, 210, 250), (30, 30, 230)), 3: ((250, 200, 90), (230, 60, 20)), 4: ((235, 170, 220), (170, 30, 150)), 5: ((190, 130, 255), (150, 60, 255))}.items():
        out = np.where((kind == k)[..., None], .3 * out + .7 * ((1 - t) * np.float32(thin) + t * np.float32(deep)), out)
    out = out.astype(np.uint8)
    y, x = np.indices(kind.shape)
    out[~r["wide"]["seen"] & ((x + y) % 8 < 2)] = (150, 150, 150)
    cv2.drawContours(out, cv2.findContours(cv2.dilate((kind == 5).astype(np.uint8), np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 255, 255), 1)
    for s in got["spots"][:20] if which == "wide" else got["lines"][:12]:
        bx, by, w, h = s["box"]
        _number(out, s["no"], min(bx + w + 3, kind.shape[1] - 14), by + h // 2 + 4, (30, 30, 30))
    return np.hstack([img, out])


def ages_picture(got: dict, now) -> np.ndarray:
    """今の絵（灰色）に、線の太さが変わった所。青＝細くなった、赤＝太くなった、紫＝見えなくなった、緑＝新しく見える、黄＝はっきりしない。薄い緑は、比べた線"""
    img = look(now.values, inverted=now.inverted)
    out = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    on = np.isin(got["_"]["layers"]["near"], (1, 5))
    out[on] = np.uint8(.6 * out[on] + .4 * np.float32([150, 190, 110]))
    thick = max(2, img.shape[1] // 350)
    for key, (_, colour) in AGES.items():
        for c in got["ages"][key]:
            p = np.int32(np.round(c["_path"][:, ::-1] * 8))
            cv2.polylines(out, [p], False, (255, 255, 255), thick + 3, cv2.LINE_AA, 3)
            cv2.polylines(out, [p], False, colour, thick, cv2.LINE_AA, 3)
            _number(out, c["no"], int(c["at"][0]) + 8, int(c["at"][1]) - 6, colour)
    return np.hstack([img, out])


def look_picture(got: dict, now) -> np.ndarray:
    """今の絵に、見つけた所の枠。色は、いちばん強く見えた見方。二つ以上の見方で見えた物は、枠を二重にする。候補は細い枠"""
    from .look import MODES
    img = look(now.values, inverted=now.inverted)
    thick = max(1, img.shape[1] // 900)
    for f in reversed(got["found"][:200]):
        x, y, w, h = (int(v) for v in f["box"])
        modes = sorted(f["seen_by"], key=lambda m: -f["seen_by"][m]["times"])
        for k, m in enumerate(modes[:3]):
            p = 4 + k * (2 * thick + 2)
            cv2.rectangle(img, (x - p, y - p), (x + w + p, y + h + p), (255, 255, 255), thick * (2 if f["sure"] else 1) + 2)
            cv2.rectangle(img, (x - p, y - p), (x + w + p, y + h + p), MODES[m][2], thick * (2 if f["sure"] else 1))
    for f in got["found"][:40]:
        _number(img, f["no"], int(f["box"][0] + f["box"][2] + 6), int(f["box"][1] + f["box"][3] // 2 + 4), MODES[next(iter(f["seen_by"]))][2])
    return img


def groups_picture(got: dict, now) -> np.ndarray:
    """同じ質の群を同じ色に塗った絵（groups）。前の絵か良品と比べた時は、左に前・右に今を、同じ色の割り当てで並べる"""
    from . import groups as GR
    plain = lambda v: np.nan_to_num(np.float32(v[..., 0] if v.ndim == 3 and v.shape[2] < 3 else v[..., :3] if v.ndim == 3 else v))           # noqa: E731
    v = plain(now.values)
    laid = next((got["_"][m]["_"] for m in ("goods", "before") if m in got["_"] and "ref" in got["_"][m].get("_", {})), None)
    if laid is None or plain(laid["ref"]).shape != v.shape:
        return np.ascontiguousarray(GR.view([v])[0][..., ::-1])
    a, b = GR.view([plain(laid["ref"]), v], [laid["see"], None])
    return np.hstack([a, np.full((v.shape[0], 8, 3), 255, np.uint8), b])[..., ::-1].copy()
