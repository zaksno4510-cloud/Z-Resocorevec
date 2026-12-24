"""答えを、人が見る絵と文にする。8 bit に落とすのは、ここだけ。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import cause as CA
from .size import tell

RED, BLUE, YELLOW, PURPLE, GREEN, ORANGE, USUAL, EASED = (50, 50, 230), (235, 120, 30), (20, 200, 240), (200, 60, 170), (90, 170, 40), (20, 125, 250), (150, 140, 125), (200, 185, 150)          # 青緑赤
SAY = {"red": "［赤］", "purple": "［紫］", "yellow": "［黄］"}
TRUST, DULL = {"red": (45, 45, 235), "purple": (205, 60, 175), "yellow": (20, 205, 250)}, (215, 125, 45)
SHADE = (140, 175, 185)
MARK = {"増えた": RED, "消えた": BLUE, "動いた（元の所）": YELLOW, "動いた（来た所）": YELLOW, "形が変わった": YELLOW, "変わった": PURPLE, "左右で違う": GREEN, "丸い影": ORANGE, "範囲の外": ORANGE}


def save(path, picture) -> None:
    path = Path(path)
    ok, data = cv2.imencode(path.suffix or ".png", picture)
    if not ok:
        raise ValueError(f"{path.name} に書けません")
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
    cv2.putText(img, str(no), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), max(2, int(4 * size)), cv2.LINE_AA)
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


def colour_picture(got: dict, test, by: str = "trust") -> np.ndarray:
    """調べる絵を灰にして、違う所に色を付ける。赤：測れた見方が全部、違うと言った　紫：見方で答えが違う　黄：弱い候補　灰：ふだんのばらつきの範囲と、なだらかなずれを直したら合った所　斜線：比べていない所。
    by="group" なら、変わり方の色（赤：増えた　青：消えた　黄：場所や形が変わった　紫：濃さや色が変わった）"""
    colour = lambda c: TRUST[c["trust"]] if by == "trust" and "trust" in c else MARK[c["kind"]]                          # noqa: E731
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
        cv2.putText(img, f"{k + 1}/{len(v)}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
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


def say_changes(got: dict) -> str:
    unit = f" {got['unit']}" if got.get("unit") else ""
    out = [f"答え：{got['verdict']}" + (f"（{got['why']}）" if got.get("why") else f"（{len(got['changes'])} か所）" if got["changes"] else "")]
    p = got.get("place")
    if p and "shift_mm" in p:
        out.append(f"位置：{p['how']}" + (f"（ずれ {', '.join(f'{v:g}' for v in p['shift_mm'])} mm・傾き {p['turn']:g} 度・誤差 {p['error_px']} px）" if p["how"] == "重ねた" else ""))
    elif p:
        out.append(f"位置：{p['how']}" + (f"（ずれ {p['shift'][0]:g}, {p['shift'][1]:g} px・回り {p['turn']:g} 度・大きさ {p['size']:g} 倍・誤差 {p['error_px']} px）" if p["how"] == "重ねた" else ""))
        if "tilt_deg" in p:
            out.append(f"撮った向き：前の絵と {p['tilt_deg']:g} 度違う（端で {p['tilt_px']:g} px 動く）。前の絵を、今の絵の向きに直してから比べた。平らな面では合うが、高さのある物の側面は、違いに見える事がある")
    if p and p.get("bend_px"):
        far = [e for e in got.get("eased", []) if e["px"] >= 30]
        out.append(f"なだらかなずれ（呼吸・置き方など）：最大 {p['bend_px']:g} px を直して比べた" + (f"。直したら合った所 {len(far)} か所は「ずれを直したら合った所」（薄い灰）として残してある" if far else ""))
    if p and p.get("flex_mm"):
        out.append(f"なだらかなずれ（呼吸・姿勢など）：最大 {p['flex_mm']:g} mm・真ん中 {p['flex_middle_mm']:g} mm を直して比べた")
    if got.get("axis"):
        (x0, y0), (x1, y1) = got["axis"]
        out.append(f"左右の軸：絵の上の端で x = {x0:g}、下の端で x = {x1:g}" + (f"。正常な人 {got['people']} 人の左右差の範囲と見比べた" if got.get("people") else "。正常な人の左右差は見ていないので、心臓のように、もともと左右で違う所も出る"))
    if got.get("focus"):
        f = got["focus"]
        out.append(f"細かさ：{'前' if f['was_px'] else '今'}の絵の方が細かいので、{max(f.values()):g} px ぼかして、そろえてから比べた。粗い方に写っていない細かい違いは、分からない")
    if got.get("light"):
        out.append("明るさ：基準を " + "、".join(f"{t['times']:g} 倍・真ん中で {t['plus']:+g}{unit}" + (f"・場所によるむら {t['uneven']:g} % まで" if t.get("uneven", 0) >= 1 else "") for t in got["light"]) + " に直して比べた")
    if any("trust" in c for c in got["changes"]):
        many = lambda k: sum(c.get("trust") == k for c in got["changes"])                    # noqa: E731
        out.append(f"色：赤 {many('red')} か所（測れた見方が全部、違うと言った）・紫 {many('purple')} か所（見方で答えが違う）・黄 {len(got.get('maybe', []))} か所（弱い候補）")
    for c in got["changes"]:
        d = c["difference"]
        d = f"{d:+g}{unit}" if not isinstance(d, list) else "色ごとに " + "・".join(f"{q:+g}" for q in d)
        size = f"{c['px']} px" + (f"（{c['mm2']:g} mm²）" if "mm2" in c else f"（{c['mm3']:g} mm³" + (f"、直径 {c['diameter_mm']:g} mm の球に相当" if "diameter_mm" in c else "") + "）" if "mm3" in c else "")
        deep = f"、断面 {c['box'][2] + 1}〜{c['box'][2] + c['box'][5]}" if len(c["box"]) == 6 else ""
        more = f"、{c['to']} 番へ {np.hypot(*c['move']):.1f} px" if "to" in c else ""
        out.append(f"  {c['no']}. {SAY.get(c.get('trust'), '')}{c['kind']}{more}　場所 {c.get('side', '')}({c['at'][0]:g}, {c['at'][1]:g}{deep})　{size}　差 {d}　確かさ しきい値の {c['strength'] / got['threshold']:.1f} 倍")
        if c.get("cells"):
            out.append("     " + tell_cells(c))
        for fine in (tell(c.get("size")), tell_volume(c.get("volume")), tell_goods(c, unit)):
            if fine:
                out.append("     " + "　".join(f"{k} {v}" for k, v in fine))
        if c.get("views"):
            out.append("     見方　" + "　".join(f"{m}{name}" + (f"（{why}）" if m == "×" else "") for m, name, why in tell_views(c, got["threshold"]) if m != "－"))
    if got.get("maybe"):
        out.append(f"候補（弱くて言い切れない。人が見て決める所）：{len(got['maybe'])} か所　" + "　".join(f"({m['at'][0]:g}, {m['at'][1]:g})" for m in got["maybe"][:12]) + ("　…" if len(got["maybe"]) > 12 else ""))
    if got.get("small"):
        out.append(f"  ほかに、決まりより小さい差が {got['small']} か所（数えていない）")
    if got.get("more"):
        out.append("  まだ残りがある（多過ぎるので途中で止めた）")
    if got.get("limit"):
        out.append("この絵で 9 割見つかる見こみの、一番弱い差：" + "、".join(f"直径 {r['diameter_px']:g} px" + (f"（{r['diameter_mm']:g} mm）" if "diameter_mm" in r else "") + f" なら {r['least_difference']:g}{unit}" for r in got["limit"]))
    if got.get("seen", 1) < .9999:
        out.append(f"比べたのは、絵の {got['seen']:.1%}。残りは見ていない")
    if got.get("clipped"):
        out.append(f"両方とも振り切れていて、違いが分からない所：{got['clipped']:.1%}")
    return "\n".join(out + [f"注意：{n}" for n in got["notes"]])


def tell_volume(v: dict | None) -> list:
    """立体の、細かく測った体積を、人が読む (見出し, 文) の並びに。± は 2 倍にして「ほぼこの中」の幅で書く"""
    if not v:
        return []
    if "most" in v:
        return [("体積", f"{v['most']:g} mm³ 以下（{v['why']}）")]
    if "change" not in v:
        return [("体積", f"言えない（{v['why']}）")]
    pm = lambda q, sign="": _round(q[0], 2 * q[1], sign) + " mm³"                                       # noqa: E731
    d = v["change"]
    out = []
    if "now" in v:
        whole = v["now"] if v["now"][0] else v["was"]
        ball = f"（直径 {(6 * whole[0] / np.pi) ** (1 / 3):.3g} mm の球に相当）"
        if not (v["now"][0] and v["was"][0]):                 # まるごと増えた・消えた
            return [("体積", pm(whole) + ball)]
        out.append(("体積", f"前 {pm(v['was'])} → 今 {pm(v['now'])}{ball}"))
    if abs(d[0]) <= 2 * d[1]:
        return out + [("体積の変化", f"誤差の中（{_round(2 * d[1], 0)} mm³ より小さい）")]
    return out + [("体積の変化", pm(d, "+") + (f"（{100 * d[0] / v['was'][0]:+.0f} %）" if v.get("was", [0])[0] else ""))]


def _round(v, e, sign="") -> str:
    """誤差 e の 2 桁目までの数"""
    n = max(0, 1 - int(np.floor(np.log10(max(e or abs(v) or 1, 1e-6)))))
    return f"{sign if v > 0 else ''}{v:.{n}f}" + (f" ± {e:.{n}f}" if e else "")


FORM = {"線": "、細長い所", "丸": "、丸い所", "かたまり": "所"}


def tell_goods(c: dict, unit: str = "") -> list:
    """正常な絵の範囲・左右の組・丸い影の、(見出し, 文) の並び"""
    out = []
    if "mirror" in c:
        x, y = c["mirror"]["at"]
        out.append(("向かい側", f"{'絵の左' if c['side'] == '絵の右' else '絵の右'}の ({x:g}, {y:g})。値は、この側 {c['now']:g}{unit}・向かい側 {c['was']:g}{unit}" if not isinstance(c["now"], list) else f"{'絵の左' if c['side'] == '絵の右' else '絵の右'}の ({x:g}, {y:g})"))
    if "shape" in c:
        s = c["shape"]
        out.append(("まわりより", f"値が{s['side']}{s['kind']}い影。直径のめやす {s['diameter_px']:g} px" + (f"（{s['diameter_mm']:g} mm）" if "diameter_mm" in s else "")))
        if s.get("times_people"):
            out.append(("正常な人の、その近くで一番強い所の", f"{s['times_people']:g} 倍"))
    if "form" in c:
        out.append(("まわりより", f"値が{c['form']['side']}{FORM[c['form']['kind']]}"))
    if "times_goods" in c:
        out.append(("正常な絵どうしの違いの、一番大きい所の", f"{c['times_goods']:g} 倍"))
    if "times_near" in c:
        out.append(("良品の、その近くで一番強い形の", f"{c['times_near']:g} 倍"))
    return out


def tell_views(c: dict, line: float) -> list:
    """見方ごとの答え：（○ 違うと言った・× 言えない・－ 測れない, 見方, その理由）"""
    v, why = c.get("views"), c.get("cause") or {}
    if not v:
        return []
    mark = {True: "○", False: "×", None: "－"}
    said = lambda key, yes, no, none: (mark[v[key]], CA.NAMES[key], {True: yes, False: no, None: none}[v[key]])           # noqa: E731
    rare = "良品 1 枚に 1 回より多く出る" if "rarity" not in c else "良品 1 枚に 0.001 回より少ない" if c["rarity"] < .001 else f"良品 1 枚に {c['rarity']:.2g} 回"      # それより下は、少ない良品からの見こみ。細かい数を言わない
    goods = f"良品どうしの違いの、一番大きい所の {c['times_goods']:g} 倍" if "times_goods" in c else ""
    told = "・".join(f"{name} {why[k]:.0%}" for k, name in (("light", "明るさ"), ("move", "ずれ"), ("blur", "ぼけ"), ("all", "合わせて")) if k in why) + " まで説明できる"
    return [said("noise", f"見つけた線の {c['strength'] / line:.1f} 倍" if c["strength"] >= line else "", "雑音だけでも、たまに出る強さ", ""), said("goods", goods, goods, "正常（良品）の台帳が無い" if "form" not in c and "shape" not in c else "形で見つけた所"),
            said("rarity", rare, rare, "同じ設計の良品の台帳が無いか、見えない所のすぐそば"), *([said("form", "細長い・丸い・かたまりの形が、良品より強い", "", "")] if v["form"] else []), said("taking", told, told, "測れない")]


def tell_cells(c: dict) -> str:
    return "シートの番号：" + "・".join(c["cells"][:6]) + (f" ほか {len(c['cells']) - 6} マス" if len(c["cells"]) > 6 else "")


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


def tell_when(c: dict, times: list, dated: bool, unit: str = "") -> list:
    """(見出し, 文) の並び：いつから・日ごとの値・広さ・進む速さ"""
    w, out = c.get("when"), []
    if not w:
        return out
    names = [t["name"] for t in times]
    sheet = lambda n: f"{names.index(n) + 1} 枚目（{n}）"                           # noqa: E731
    per = " / 日" if dated else " / 枚"
    slow, steps = w["gradual"], w["steps"]
    if w["sure"]:
        when = "少しずつ進んでいる" if slow else f"{sheet(steps[0])}だけ（それまでは無かった）" if w["shape"] == "今だけ" else f"{sheet(steps[0])}から"
    else:
        when = "見分けられない：" + "か、".join((["少しずつ進んでいる"] if slow else []) + ([f"{sheet(steps[0])}から" if len(steps) == 1 else f"{names.index(steps[0]) + 1}〜{names.index(steps[-1]) + 1} 枚目のどれかから"] if steps else []))
    out.append(("いつから", when))
    line = lambda rows: " → ".join("？" if v is None else f"{v:g}±{e:g}" for v, e in rows)                 # noqa: E731
    out.append(("まわりとの差", line(c["course"]) + unit))
    if "speed" in w and w["shape"] == "少しずつ":
        out.append(("進む速さ", f"{w['speed'][0]:+g} ± {w['speed'][1]:g}{unit}{per}"))
    if "area" in c:
        out.append(("広さ", line(c["area"]) + " px²"))
        if "speed" in c["area_when"]:
            out.append(("広がる速さ", f"{c['area_when']['speed'][0]:+g} ± {c['area_when']['speed'][1]:g} px²{per}"))
    return out


def say_past(got: dict) -> str:
    """過去の絵を全部使った答え"""
    out = say_changes(got).split("\n")
    unit = f" {got['unit']}" if got.get("unit") else ""
    if "times" in got:
        t = got["times"]
        out.insert(1, f"使った絵：{len(t)} 枚（" + "、".join(f"{k + 1}. {q['name']}" + (f"＝{q['at'] - t[0]['at']:g} 日目" if got["dated"] else "") for k, q in enumerate(t)) + "）")
        for c in got["changes"]:
            at = next((k for k, s in enumerate(out) if s.startswith(f"  {c['no']}. ")), None)
            if at is not None:
                out[at + 1:at + 1] = ["     " + f"{k}：{v}" for k, v in tell_when(c, t, got["dated"], unit)]
        if got["once"]:
            out.append("途中の 1 枚だけに写った物（今の変化ではない）：" + "、".join(f"{q['time']} の ({q['at'][0]:g}, {q['at'][1]:g})" for q in got["once"][:12]))
    return "\n".join(out)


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
    for r in got["parts"]:
        x, y, w, h = (int(v * big) for v in r["box"])
        cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1, cv2.LINE_AA)
        _number(img, r["no"], x + 3, y + 20, (30, 30, 30))
    head = np.full((40, img.shape[1], 3), 255, np.uint8)      # 上の帯：矢印を何倍に伸ばしたかと、色の目盛り
    if got["moved"].any():
        cv2.putText(head, f"arrow x{k:.3g}    0", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
        for q in range(160):
            head[12:28, 200 + q] = (1 - q / 159) * np.float64([90, 215, 250]) + q / 159 * np.float64([30, 20, 170])
        cv2.putText(head, f"{top:.3g} px", (370, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def say_motion(got: dict) -> str:
    way = lambda v: "・".join(([f"{'右' if v[0] > 0 else '左'}へ {abs(v[0]):.2f}"] if abs(v[0]) > .005 else []) + ([f"{'下' if v[1] > 0 else '上'}へ {abs(v[1]):.2f}"] if abs(v[1]) > .005 else [])) or "0"      # noqa: E731
    out = [f"動き：{'動いた所がある（' + str(len(got['parts'])) + ' か所）' if got['parts'] else '動いた所は見つからない'}　測れた所 {got['seen']:.0%}（{int(got['known'].sum())} 升目）"]
    p = got["place"]
    out.append(f"置き方の違い（引いた分）：ずれ {p['shift'][0]:g}, {p['shift'][1]:g} px・回り {p['turn']:g} 度")
    for r in got["parts"][:20]:
        m = r["most"]
        out.append(f"  {r['no']}. 枠 ({r['box'][0]}, {r['box'][1]}) から {r['box'][2]}×{r['box'][3]}　ならして {way(r['move'])} px　最大 {m['px']:g} ± {m['error']:g} px" + (f"（{m['mm']:g} ± {m['error_mm']:g} mm）" if "mm" in m else "") + f"、場所 ({m['at'][0]:g}, {m['at'][1]:g})")
        if "stretch" in r:
            v, e = r["stretch"]
            out.append(f"     広さの{'伸び' if v > 0 else '縮み'} 最大 {abs(v):.2%} ± {e:.2%}")
    return "\n".join(out + [f"注意：{n}" for n in got["notes"]])


def _size(r, dim):
    if r["edge"]:
        return "絵の端にかかる（背景など。大きさは分からない）"
    if "diameter_mm" in r:
        return f"直径 {r['diameter_mm']:g} mm 相当"
    return f"直径 {r['diameter']:g} ± {r['diameter_error']:.2g} px 相当"


def say_things(rows: list, left: int, dim: int, unit: str | None) -> str:
    out = [f"物：{len(rows)} 個" + (f"（ほかに {left} 個は小さい・多いので測っていない）" if left else "")]
    for r in rows:
        place = ", ".join(f"{c:.1f}" for c in r["at"][::-1])
        out.append(f"  {r['no']}. 場所 ({place})　{_size(r, dim)}　値 {r['value']:g}{' ' + unit if unit else ''}" + (f"　※{'・'.join(r['notes'])}" if r["notes"] else ""))
    return "\n".join(out)


def say_ledger(book: dict) -> str:
    out = []
    for t in book["times"][1:]:
        p, k = t["place"], t["light"]
        out.append(f"{t['time']}：位置 {p['how']}（ずれ {', '.join(f'{q:g}' for q in p['shift'])} px）・明るさ {k['times']:g} 倍 {k['plus']:+g}・物 {t['things']} 個")
    for e in book["things"]:
        out.append(f"番号 {e['no']}（{e['state']}）　{_size(e['rows'][-1], book['dimensions'])}")
        for x in e["events"]:
            line = f"    {x['time']}：" + "・".join(x["say"])
            b = x.get("from_before")
            if b:
                more = ([f"大きさ {b['size'][0]:+.2f} ± {b['size'][1]:.2f} %"] if b["size"][0] is not None else []) + ([f"動き {b['move_length'][0]:.2f} ± {b['move_length'][1]:.2f} px"] if b["move_length"][0] is not None else [])
                line += "　" + "、".join(more + [f"値 {b['value'][0]:+g} ± {b['value'][1]:g}"])
                if x["say_from_first"] != x["say"]:
                    line += "　／最初からは " + "・".join(x["say_from_first"])
            out.append(line)
    return "\n".join(out + [f"注意：{n}" for n in book["notes"]])


TREE = {"新しい": RED, "新しい所": RED, "濃くなった": RED, "広がった": RED, "消えた": BLUE, "薄くなった": BLUE, "縮んだ": BLUE, "分かれた": YELLOW, "くっついた": YELLOW}


def say_tree(got: dict) -> str:
    """階層を、上から順に文で。所の番地は、物の真ん中からの向き（右が 0 度、下が 90 度）と、縁までの何割か"""
    nodes = {n["id"]: n for n in got["nodes"]}
    top = nodes["台紙"]
    out = [f"台紙：位置は{top['own']['how']}。物 {len(top['children'])} 個"]
    pm = lambda v, u="": f"{v[0]:+g} ± {v[1]:g}{u}"                                                      # noqa: E731

    def tell(n, deep):
        pad = "  " * deep
        at = n["now"]["at"] if n["now"] else n.get("mapped") or n["was"]["at"]
        line = f"{pad}{n['level']} {n['id']}　({at[0]:g}, {at[1]:g})　{'・'.join(n['history'])}"
        if "from" in n:
            line += f"（元は 物 {n['from']}）"
        if "into" in n:
            line += f"（物 {n['into']} へ）"
        if n["share"]:
            line += f"　番地：{n['share']['way']:g} 度・縁まで {10 * n['share']['out']:.1f} 割"
        if n.get("change") and n["history"] != ["同じ"]:
            line += f"　濃さの差 {pm(n['change'])}"
        if n.get("grown") and any(q in n["history"][0] for q in ("広がった", "縮んだ")):
            line += f"　広さ {pm(n['grown'], ' %')}"
        out.append(line)
        o = n["own"]
        if o:
            turn = pm(o["turn"], " 度") if o["turn"][0] is not None else "分からない"
            out.append(f"{pad}  動き 右へ {pm(o['move'][0])}・下へ {pm(o['move'][1])} px　大きさ {pm(o['scale'], ' %')}　回り {turn}　濃さ {pm(o['tone'])}")
        if n.get("within"):
            out.append(f"{pad}  いつもの範囲の中：{'・'.join(n['within'])}")
        same = 0
        for k in n["children"]:
            if nodes[k]["history"] == ["同じ"]:
                same += 1
            else:
                tell(nodes[k], deep + 1)
        if same:
            out.append(f"{pad}  ほかに、変わっていない所 {same} か所")
    for k in top["children"]:
        tell(nodes[k], 0)
    skipped = sum(n["level"] == "物" and not n["own"] for n in got["nodes"])
    out.append(f"物の外と、上を見ていない物（{skipped} 個）の変化は、compare で見る。何の変化かは、人が決める")
    return "\n".join(out)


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
            for img in (left, right):
                _number(img, n["id"], at[0] - 6, at[1] + 6, (30, 30, 30))
        elif n["history"] not in (["同じ"], ["中が変わった"]):
            r = int(big * (np.sqrt((n["now"] or n["was"])["size"][0] / np.pi) + 4))
            colour = TREE.get(n["history"][0].split("・")[0], PURPLE)
            for img in (left, right):
                cv2.circle(img, at, r, colour, 2, cv2.LINE_AA)
                _number(img, n["id"], at[0] + r + 2, at[1] + 5, colour)
    return np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])


def say_gaps(got: dict) -> str:
    """間隔を、変わった所から順に"""
    two = any(g["now"] for g in got["gaps"])
    out = [f"位置は{got['place']['how']}。間隔 {len(got['gaps'])} か所" if two else f"間隔 {len(got['gaps'])} か所"]

    def one(q, share):
        if q is None:
            return "測れない"
        v = f"{q['under']:g} px 以下" if "under" in q else f"{q['gap'][0]:g} ± {q['gap'][1]:g} px"
        if "mm" in q and "under" not in q:
            v += f"（{q['mm'][0]:g} ± {q['mm'][1]:g} mm）"
        return v + (f"・物の大きさの {100 * share[0]:.1f} %" if share and "under" not in q else "")
    for g in sorted(got["gaps"], key=lambda g: (g["history"] in ("同じ", "分からない"), -abs(g["change"][0]) if g["change"] else 0)):
        name, share = ("物 " if g["things"] else "") + g["id"], g["share"] or [None, None]
        if not two:
            out.append(f"{name}　{one(g['was'], share[0])}")
            continue
        line = f"{name}　{g['history']}　{one(g['was'], share[0])} → {one(g['now'], share[1])}"
        if g["change"]:
            line += f"　差 {g['change'][0]:+g} ± {g['change'][1]:g} px"
            if g["percent"] and g["history"] != "同じ":
                line += f"（{g['percent'][0]:+g} ± {g['percent'][1]:g} %）"
        out.append(line)
    out.append("いちばん狭い所の、縁から縁まで。前の絵の間隔は、撮り方の倍率を今の絵にそろえた値。± は 1 標準偏差で、3 倍を超えた時だけ変わったと言う" if two else "いちばん狭い所の、縁から縁まで。± は 1 標準偏差")
    return "\n".join(out)


def gaps_picture(got: dict, test) -> np.ndarray:
    """今の絵に、測った所（赤：広がった　青：狭くなった　黄：同じ）"""
    v = np.nan_to_num(test.values, nan=0.)
    big = max(1, round(1000 / max(v.shape[:2])))
    img = np.repeat(np.repeat(look(v, inverted=test.inverted), big, 0), big, 1).copy()
    to = lambda p: tuple(int(round((c + .5) * big)) for c in p)                                          # noqa: E731
    for g in got["gaps"]:
        q = g["now"] or g["was"]
        if q is None:
            continue
        colour = {"広がった": RED, "狭くなった": BLUE}.get(g["history"], YELLOW)
        cv2.line(img, to(q["from"]), to(q["to"]), colour, 2, cv2.LINE_AA)
        for p in (q["from"], q["to"]):
            cv2.circle(img, to(p), 3, colour, -1, cv2.LINE_AA)
        x, y = to(np.add(q["from"], q["to"]) / 2)
        text = f"<{q['under']:g}" if "under" in q else f"{q['gap'][0]:.1f}"
        if g["change"] and g["history"] != "同じ":
            text += f" ({g['change'][0]:+.1f})"
        _number(img, text, x + 8, y - 6, colour)
    for name, at in got["_"]["named"]:
        x, y = to(at)
        _number(img, name, x - 6, y + 6, (30, 30, 30))
    return img
