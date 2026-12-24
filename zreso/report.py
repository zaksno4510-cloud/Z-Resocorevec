"""答えを、人が見る絵と文にする。8 bit に落とすのは、ここだけ。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import cause as CA
from .size import tell
from .say import phrase, phrases

RED, BLUE, YELLOW, PURPLE, GREEN, ORANGE, USUAL, EASED = (50, 50, 230), (235, 120, 30), (20, 200, 240), (200, 60, 170), (90, 170, 40), (20, 125, 250), (150, 140, 125), (200, 185, 150)          # 青緑赤
# 種類：見る人が、上から順に確かめるための分け方。本物かどうかは決めない。名前・記号・説明・色
SORTS = {"clear": ("明確な変化", "●", "はっきり出ている差。撮り方の違いで説明できた物は、ここに入れない", (45, 45, 235)), "place": ("位置・形状の変化", "■", "動いた・形や大きさが変わった", (235, 150, 40)),
         "split": ("原因がはっきりしない変化", "◆", "差はあるが、撮り方の違いや、良品でも出る差かもしれない", (205, 60, 175)), "faint": ("微細な変化", "▲", "弱いが、差が出ている。偶然の事もある", (20, 205, 250)),
         "usual": ("正常変動の範囲", "○", "良品のばらつきや、撮り方の違いで説明できる", USUAL)}
DULL = (215, 125, 45)
SHADE = (140, 175, 185)
FAINT = (235, 225, 170)                        # 弱い差：薄い水色
MARK = {"増えた": RED, "消えた": BLUE, "動いた（元の所）": YELLOW, "動いた（来た所）": YELLOW, "形が変わった": YELLOW, "変わった": PURPLE, "左右で違う": GREEN, "丸い影": ORANGE, "範囲の外": ORANGE}


STRONG = 1.3                              # 良品でも出る強さの差でも、見つけた線のこの倍より強ければ「明確」に入れる（基板の調整用の絵で、傷の印 46 個中 35 個が入り、余計は 407 個中 154 個）


def sort_of(c: dict, sure: bool, line: float) -> str:
    """違う所の種類（SORTS）。弱い物は微細。撮り方で説明できてしまう物と、良品でも出る強さの物は、形が変わっていても「はっきりしない」に入れる。line：見つけた線"""
    if not sure:                                             # 強いのに「確か」に入らなかった物（良品でも大きく違う所）は、弱い物と混ぜない
        return "split" if c["strength"] >= line else "faint"
    v = c.get("views") or {}
    if any(v.get(k) is False for k in ("noise", "goods", "taking", "close")) or v.get("rarity") is False and c["strength"] < STRONG * line:
        return "split"
    if c.get("close", {}).get("what") == "spread":
        return "place"
    return "place" if c["kind"] in ("動いた（元の所）", "動いた（来た所）", "形が変わった") or (c.get("trait") or {}).get("what") == "shift" else "clear"


def sorts(got: dict) -> dict:
    """種類ごとの、違う所の番号"""
    out = {k: [] for k in SORTS if k != "usual"}
    for sure, many in ((True, got.get("changes", [])), (False, got.get("maybe", []))):
        for c in many:
            out[sort_of(c, sure, got["threshold"])].append(c["no"])
    return out


def save(path, picture) -> None:
    path = Path(path)
    ok, data = cv2.imencode(path.suffix or ".png", picture)
    if not ok:
        raise ValueError(phrase("{0} に書けません", path.name))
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


def _lines(got: dict) -> list:
    unit = phrase(" {0}", got['unit']) if got.get("unit") else ""
    out = [phrase("答え：{0}", got['verdict']) + (phrase("（{0}）", got['why']) if got.get("why") else phrase("（{0} か所）", len(got['changes'])) if got["changes"] else "")]
    p = got.get("place")
    if p and "shift_mm" in p:
        out.append(phrase("位置：{0}", p['how']) + (phrase("（ずれ {0} mm・傾き {1:g} 度・誤差 {2} px）", phrases(', ', (phrase("{0:g}", v) for v in p['shift_mm'])), p['turn'], p['error_px']) if p["how"] == "重ねた" else ""))
    elif p:
        out.append(phrase("位置：{0}", p['how']) + (phrase("（ずれ {0:g}, {1:g} px・回り {2:g} 度・大きさ {3:g} 倍・誤差 {4} px）", p['shift'][0], p['shift'][1], p['turn'], p['size'], p['error_px']) if p["how"] == "重ねた" else ""))
        if "tilt_deg" in p:
            out.append(phrase("撮った向き：前の絵と {0:g} 度違う（端で {1:g} px 動く）。前の絵を、今の絵の向きに直してから比べた。平らな面では合うが、高さのある物の側面は、違いに見える事がある", p['tilt_deg'], p['tilt_px']))
    if got.get("unlike_goods"):
        u = got["unlike_goods"]
        out.append(phrase("絵全体の、良品からの外れ：ふつうの良品の {0:.2f} 倍（良品どうしでも {1:.2f} 倍までは出る）", u["times"], u["goods_most"]))
    if p and p.get("bend_px"):
        far = [e for e in got.get("eased", []) if e["px"] >= 30]
        out.append(phrase("なだらかなずれ（呼吸・置き方など）：最大 {0:g} px を直して比べた", p['bend_px']) + (phrase("。直したら合った所 {0} か所は「ずれを直したら合った所」（薄い灰）として残してある", len(far)) if far else ""))
    if p and p.get("flex_mm"):
        out.append(phrase("なだらかなずれ（呼吸・姿勢など）：最大 {0:g} mm・真ん中 {1:g} mm を直して比べた", p['flex_mm'], p['flex_middle_mm']))
    if got.get("axis"):
        (x0, y0), (x1, y1) = got["axis"]
        out.append(phrase("左右の軸：絵の上の端で x = {0:g}、下の端で x = {1:g}", x0, x1) + (phrase("。正常な人 {0} 人の左右差の範囲と見比べた", got['people']) if got.get("people") else "。正常な人の左右差は見ていないので、心臓のように、もともと左右で違う所も出る"))
    if got.get("focus"):
        f = got["focus"]
        out.append(phrase("細かさ：{0}の絵の方が細かいので、{1:g} px ぼかして、そろえてから比べた。粗い方に写っていない細かい違いは、分からない", '前' if f['was_px'] else '今', max(f.values())))
    if got.get("light"):
        out.append("明るさ：基準を " + phrases("、", (phrase("{0:g} 倍・真ん中で {1:+g}{2}", t['times'], t['plus'], unit) + (phrase("・場所によるむら {0:g} % まで", t['uneven']) if t.get("uneven", 0) >= 1 else "") for t in got["light"])) + " に直して比べた")
    kinds = sorts(got)
    if any(kinds.values()):
        out.append("種類（上から順に確かめる）：" + phrases("　", (phrase("{0} {1} {2} か所", SORTS[k][1], SORTS[k][0], len(v)) for k, v in kinds.items())))
        sort = {no: SORTS[k][1] for k, v in kinds.items() for no in v}
    for c in got["changes"]:
        d = c["difference"]
        d = phrase("{0:+g}{1}", d, unit) if not isinstance(d, list) else "色ごとに " + phrases("・", (phrase("{0:+g}", q) for q in d))
        size = phrase("{0} px", c['px']) + (phrase("（{0:g} mm²）", c['mm2']) if "mm2" in c else phrase("（{0:g} mm³", c['mm3']) + (phrase("、直径 {0:g} mm の球に相当", c['diameter_mm']) if "diameter_mm" in c else "") + "）" if "mm3" in c else "")
        deep = phrase("、断面 {0}〜{1}", c['box'][2] + 1, c['box'][2] + c['box'][5]) if len(c["box"]) == 6 else ""
        more = phrase("、{0} 番へ {1:.1f} px", c['to'], np.hypot(*c['move'])) if "to" in c else ""
        out.append(phrase("  {0}. {1} {2}{3}　場所 {4}({5:g}, {6:g}{7})　{8}　差 {9}　確かさ しきい値の {10:.1f} 倍", c['no'], sort[c['no']], heading(c), more, c.get('side', ''), c['at'][0], c['at'][1], deep, size, d, c['strength'] / got['threshold']))
        if c.get("cells"):
            out.append(phrase("     {0}：{1}", *tell_cells(c)[0]))
        for fine in (tell(c.get("size")), tell_volume(c.get("volume")), tell_goods(c, unit)):
            if fine:
                out.append("     " + phrases("　", (phrase("{0} {1}", k, v) for k, v in fine)))
        if c.get("views"):
            out.append("     見方　" + phrases("　", (phrase("{0}{1}", m, name) + (phrase("（{0}）", why) if m == "×" else "") for m, name, why in tell_views(c, got["threshold"]) if m != "－")))
    if got.get("maybe"):
        out.append(phrase("候補（弱くて言い切れない。人が見て決める所）：{0} か所　", len(got['maybe'])) + phrases("　", (phrase("({0:g}, {1:g})", m['at'][0], m['at'][1]) for m in got["maybe"][:12])) + ("　…" if len(got["maybe"]) > 12 else ""))
    if got.get("small"):
        out.append(phrase("  ほかに、決まりより小さい差が {0} か所（数えていない）", got['small']))
    if got.get("more"):
        out.append("  まだ残りがある（多過ぎるので途中で止めた）")
    if got.get("limit"):
        out.append("この絵で 9 割見つかる見こみの、一番弱い差：" + phrases("、", (phrase("直径 {0:g} px", r['diameter_px']) + (phrase("（{0:g} mm）", r['diameter_mm']) if "diameter_mm" in r else "") + phrase(" なら {0:g}{1}", r['least_difference'], unit) for r in got["limit"])))
    if got.get("seen", 1) < .9999:
        out.append(phrase("比べたのは、絵の {0:.1%}。残りは見ていない", got['seen']))
    if got.get("clipped"):
        out.append(phrase("両方とも振り切れていて、違いが分からない所：{0:.1%}", got['clipped']))
    return out + [phrase("注意：{0}", n) for n in got["notes"]]


def say_changes(got: dict) -> str:
    return phrases("\n", _lines(got))


LIMITS = {"length": "長さ", "width": "幅", "diameter": "直径", "area": "広さ", "count": "個数"}


def say_judge(got: dict) -> str:
    """基準を当てた答え"""
    def line(q):
        head = phrase("{0}. ", q["no"]) if q["no"] is not None else ""
        bits = []
        for w in q["why"]:
            name, _, unit = w["what"].partition("_")
            unit = {"": "" if name == "count" else "px²" if name == "area" else "px", "mm": "mm", "mm2": "mm²"}[unit]
            bits.append(phrase("{0} が測れない（上限 {1:g} {2}）", LIMITS[name], w["limit"], unit) if w["measured"] is None else phrase("{0} {1} {2}（上限 {3:g}）", LIMITS[name], _round(w["measured"][0], 2 * w["measured"][1]), unit, w["limit"]))
        return phrase("  {0}{1}", head, phrases("、", bits))
    out = [phrase("{0}{1}", got["verdict"], phrase("（基準：{0}）", got["name"]) if got["name"] else "")]
    for key, name in (("over", "基準を超えた所"), ("ask", "人が見る所（± を入れると線をまたぐ・弱い候補・大きさが測れない）")):
        if got[key]:
            out += [phrase("{0}：{1} か所", name, len(got[key])), *(line(q) for q in got[key][:20])]
    out += [phrase("注意：{0}", n) for n in got["notes"]]
    out.append("基準は使う人が決めた物。解析が、合格・不合格を決めたのではない")
    return phrases("\n", out)


def tell_volume(v: dict | None) -> list:
    """立体の、細かく測った体積を、人が読む (見出し, 文) の並びに。± は 2 倍にして「ほぼこの中」の幅で書く"""
    if not v:
        return []
    if "most" in v:
        return [("体積", phrase("{0:g} mm³ 以下（{1}）", v['most'], v['why']))]
    if "change" not in v:
        return [("体積", phrase("言えない（{0}）", v['why']))]
    pm = lambda q, sign="": _round(q[0], 2 * q[1], sign) + " mm³"                                       # noqa: E731
    d = v["change"]
    out = []
    if "now" in v:
        whole = v["now"] if v["now"][0] else v["was"]
        ball = phrase("（直径 {0:.3g} mm の球に相当）", (6 * whole[0] / np.pi) ** (1 / 3))
        if not (v["now"][0] and v["was"][0]):                 # まるごと増えた・消えた
            return [("体積", pm(whole) + ball)]
        out.append(("体積", phrase("前 {0} → 今 {1}{2}", pm(v['was']), pm(v['now']), ball)))
    if abs(d[0]) <= 2 * d[1]:
        return out + [("体積の変化", phrase("誤差の中（{0} mm³ より小さい）", _round(2 * d[1], 0)))]
    return out + [("体積の変化", pm(d, "+") + (phrase("（{0:+.0f} %）", 100 * d[0] / v['was'][0]) if v.get("was", [0])[0] else ""))]


def _round(v, e, sign="") -> str:
    """誤差 e の 2 桁目までの数"""
    n = max(0, 1 - int(np.floor(np.log10(max(e or abs(v) or 1, 1e-6)))))
    return f"{sign if v > 0 else ''}{v:.{n}f}" + (f" ± {e:.{n}f}" if e else "")


FORM = {"線": "、細長い所", "丸": "、丸い所", "かたまり": "所"}


TRAIT = {"shift": "元の位置からずれている（折れ・曲がり・外れなら、こう見える）", "streak": "元の絵に無い筋が入っている（傷・ひびなら、こう見える）", "line_gone": "元の絵にあった筋が無い"}
PART = {"missing": "あるべき物が無い", "unexpected": "無いはずの物がある", "altered": "物はあるが、様子が違う"}
SEEN = {"view": "良品のどれとも眺めが違う", "texture": "画素の段差が良品と違う", "split": "一つだった画素の群が割れている", "outline": "あるはずの境目が無い"}


CLOSE = {"spread": "元の群とつながったまま、外へ広がっている", "buzz": "表面の並びが乱れている（ざわつき）", "stuck": "何ともつながらず、上に乗っている（ゴミかもしれない）", "new": "良品のどれにも無い色の所", "same": "良品のどれかと同じに見える"}
CLOSER = {"spread": "広がっている", "buzz": "表面がざわついている", "stuck": "上に乗っている", "new": "良品に無い色", "same": ""}
SHORT = {"missing": "あるべき物が無い", "unexpected": "無いはずの物がある", "altered": "様子が違う", "shift": "元の位置からずれている", "streak": "元の絵に無い筋", "line_gone": "あった筋が無い"}


def heading(c: dict, short: bool = False) -> str:
    """見出し：変わり方と、分かる時は、それを言葉で。short：言葉だけ（狭い一覧のため）"""
    what = (c.get("part") or c.get("trait") or {}).get("what")
    if not what and c.get("close", {}).get("times"):
        what = CLOSER[c["close"]["what"]]
        return what if short else phrase("{0}：{1}", c["kind"], what)
    return c["kind"] if not what else SHORT[what] if short else phrase("{0}：{1}", c["kind"], SHORT[what])


def tell_goods(c: dict, unit: str = "") -> list:
    """正常な絵の範囲・左右の組・丸い影の、(見出し, 文) の並び"""
    out = []
    if "mirror" in c:
        x, y = c["mirror"]["at"]
        out.append(("向かい側", phrase("{0}の ({1:g}, {2:g})。値は、この側 {3:g}{4}・向かい側 {5:g}{6}", '絵の左' if c['side'] == '絵の右' else '絵の右', x, y, c['now'], unit, c['was'], unit) if not isinstance(c["now"], list) else phrase("{0}の ({1:g}, {2:g})", '絵の左' if c['side'] == '絵の右' else '絵の右', x, y)))
    if "shape" in c:
        s = c["shape"]
        out.append(("まわりより", phrase("値が{0}{1}い影。直径のめやす {2:g} px", s['side'], s['kind'], s['diameter_px']) + (phrase("（{0:g} mm）", s['diameter_mm']) if "diameter_mm" in s else "")))
        if s.get("times_people"):
            out.append(("正常な人の、その近くで一番強い所の", phrase("{0:g} 倍", s['times_people'])))
    if "form" in c:
        out.append(("まわりより", phrase("値が{0}{1}", c['form']['side'], FORM[c['form']['kind']])))
    if "trait" in c:
        p = c["trait"]
        out.append(("言葉で言うと", TRAIT[p["what"]] + (phrase("（長さ {0:g} px、幅 {1:g} px）", p["length_px"], p["width_px"]) if "length_px" in p and "length" not in (c.get("size") or {}) else phrase("（{0:g} px）", p["move_px"]) if "move_px" in p else "")))
    if "part" in c:
        p = c["part"]
        out.append(("部品", PART[p["what"]]))
        out.append(("見えた見方", phrases("・", (SEEN[k] for k in p["seen_by"]))))
    if "close" in c:
        q = c["close"]
        out.append(("近くで見ると", CLOSE["same"] if not q["times"] else phrases("。", [CLOSE[q["what"]], phrase("長さ {0:g} px・幅 {1:g} px（元の大きさ）", q["length"], q["width"]), *([phrase("元の群から外へ {0:g} px", q["spread"])] if q["what"] == "spread" else []),
                                            phrase("ふつうの良品で一番大きい所の、{0:g} 倍", q["times"])])))
    if "tint" in c:
        out.append(("下地の色 → 乗った色", phrase("{0} → {1}", c["tint"]["base"], c["tint"]["over"])))
    if "times_goods" in c:
        out.append(("正常な絵どうしの違いの、一番大きい所の", phrase("{0:g} 倍", c['times_goods'])))
    if "times_near" in c:
        out.append(("良品の、その近くで一番強い形の", phrase("{0:g} 倍", c['times_near'])))
    return out


def tell_views(c: dict, line: float) -> list:
    """見方ごとの答え：（○ 違うと言った・× 言えない・－ 測れない, 見方, その理由）"""
    v, why = c.get("views"), c.get("cause") or {}
    if not v:
        return []
    mark = {True: "○", False: "×", None: "－"}
    said = lambda key, yes, no, none: (mark[v[key]], CA.NAMES[key], {True: yes, False: no, None: none}[v[key]])           # noqa: E731
    rare = "良品 1 枚に 1 回より多く出る" if "rarity" not in c else "良品 1 枚に 0.001 回か、それより少ない" if c["rarity"] <= .001 else phrase("良品 1 枚に {0:.2g} 回", c['rarity'])      # それより下は、少ない良品からの見こみ。細かい数を言わない
    goods = phrase("良品どうしの違いの、一番大きい所の {0:g} 倍", c['times_goods']) if "times_goods" in c else ""
    told = phrases("・", (phrase("{0} {1:.0%}", name, why[k]) for k, name in (("light", "明るさ"), ("move", "ずれ"), ("blur", "ぼけ"), ("all", "合わせて")) if k in why)) + " まで説明できる"
    return [said("noise", phrase("見つけた線の {0:.1f} 倍", c['strength'] / line) if c["strength"] >= line else "", "雑音だけでも、たまに出る強さ", ""), said("goods", goods, goods, "正常（良品）の台帳が無い" if "form" not in c and "shape" not in c else "形で見つけた所"),
            said("rarity", rare, rare, "同じ設計の良品の台帳が無いか、見えない所のすぐそば"), *([said("tint", phrase("{0}の上に{1}。良品の色のばらつきの {2:g} 倍", c['tint']['base'], c['tint']['over'], c['tint']['times_goods']), "", "")] if v.get("tint") else []), *([said("form", "細長い・丸い・かたまりの形が、良品より強い", "", "")] if v["form"] else []), *([said("close", *[phrase("ふつうの良品で一番大きい所の、{0:g} 倍", c["close"]["times"])] * 3)] if "close" in c else []), said("taking", told, told, "測れない")]


def tell_cells(c: dict) -> list:
    """触れているシートのマス：(見出し, 番号)"""
    cells = phrases("・", c["cells"][:6]) + (phrase(" ほか {0} マス", len(c['cells']) - 6) if len(c["cells"]) > 6 else "")
    return [("シートの番号", cells)]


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
    sheet = lambda n: phrase("{0} 枚目（{1}）", names.index(n) + 1, n)                           # noqa: E731
    per = " / 日" if dated else " / 枚"
    slow, steps = w["gradual"], w["steps"]
    if w["sure"]:
        when = "少しずつ進んでいる" if slow else phrase("{0}だけ（それまでは無かった）", sheet(steps[0])) if w["shape"] == "今だけ" else phrase("{0}から", sheet(steps[0]))
    else:
        when = "見分けられない：" + phrases("か、", (["少しずつ進んでいる"] if slow else []) + ([phrase("{0}から", sheet(steps[0])) if len(steps) == 1 else phrase("{0}〜{1} 枚目のどれかから", names.index(steps[0]) + 1, names.index(steps[-1]) + 1)] if steps else []))
    out.append(("いつから", when))
    line = lambda rows: phrases(" → ", ("？" if v is None else phrase("{0:g}±{1:g}", v, e) for v, e in rows))                 # noqa: E731
    out.append(("まわりとの差", line(c["course"]) + unit))
    if "speed" in w and w["shape"] == "少しずつ":
        out.append(("進む速さ", phrase("{0:+g} ± {1:g}{2}{3}", w['speed'][0], w['speed'][1], unit, per)))
    if "area" in c:
        out.append(("広さ", line(c["area"]) + " px²"))
        if "speed" in c["area_when"]:
            out.append(("広がる速さ", phrase("{0:+g} ± {1:g} px²{2}", c['area_when']['speed'][0], c['area_when']['speed'][1], per)))
    return out


def say_past(got: dict) -> str:
    """過去の絵を全部使った答え"""
    out = _lines(got)
    unit = phrase(" {0}", got['unit']) if got.get("unit") else ""
    if "times" in got:
        t = got["times"]
        out.insert(1, phrase("使った絵：{0} 枚（", len(t)) + phrases("、", (phrase("{0}. {1}", k + 1, q['name']) + (phrase("＝{0:g} 日目", q['at'] - t[0]['at']) if got["dated"] else "") for k, q in enumerate(t))) + "）")
        for c in got["changes"]:
            at = next((k for k, s in enumerate(out) if s.startswith(phrase("  {0}. ", c['no']))), None)
            if at is not None:
                out[at + 1:at + 1] = ["     " + phrase("{0}：{1}", k, v) for k, v in tell_when(c, t, got["dated"], unit)]
        if got["once"]:
            out.append("途中の 1 枚だけに写った物（今の変化ではない）：" + phrases("、", (phrase("{0} の ({1:g}, {2:g})", q['time'], q['at'][0], q['at'][1]) for q in got["once"][:12])))
    return phrases("\n", out)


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
        cv2.putText(head, phrase("arrow x{0:.3g}    0", k), (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
        for q in range(160):
            head[12:28, 200 + q] = (1 - q / 159) * np.float64([90, 215, 250]) + q / 159 * np.float64([30, 20, 170])
        cv2.putText(head, phrase("{0:.3g} px", top), (370, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def say_motion(got: dict) -> str:
    way = lambda v: phrases("・", ([phrase("{0}へ {1:.2f}", '右' if v[0] > 0 else '左', abs(v[0]))] if abs(v[0]) > .005 else []) + ([phrase("{0}へ {1:.2f}", '下' if v[1] > 0 else '上', abs(v[1]))] if abs(v[1]) > .005 else [])) or "0"      # noqa: E731
    out = [phrase("動き：{0}　測れた所 {1:.0%}（{2} 升目）", '動いた所がある（' + str(len(got['parts'])) + ' か所）' if got['parts'] else '動いた所は見つからない', got['seen'], int(got['known'].sum()))]
    p = got["place"]
    out.append(phrase("置き方の違い（引いた分）：ずれ {0:g}, {1:g} px・回り {2:g} 度", p['shift'][0], p['shift'][1], p['turn']))
    for r in got["parts"][:20]:
        m = r["most"]
        out.append(phrase("  {0}. 枠 ({1}, {2}) から {3}×{4}　ならして {5} px　最大 {6:g} ± {7:g} px", r['no'], r['box'][0], r['box'][1], r['box'][2], r['box'][3], way(r['move']), m['px'], m['error']) + (phrase("（{0:g} ± {1:g} mm）", m['mm'], m['error_mm']) if "mm" in m else "") + phrase("、場所 ({0:g}, {1:g})", m['at'][0], m['at'][1]))
        if "stretch" in r:
            v, e = r["stretch"]
            out.append(phrase("     広さの{0} 最大 {1:.2%} ± {2:.2%}", '伸び' if v > 0 else '縮み', abs(v), e))
    return phrases("\n", out + [phrase("注意：{0}", n) for n in got["notes"]])


def _size(r, dim):
    if r["edge"]:
        return "絵の端にかかる（背景など。大きさは分からない）"
    if "diameter_mm" in r:
        return phrase("直径 {0:g} mm 相当", r['diameter_mm'])
    return phrase("直径 {0:g} ± {1:.2g} px 相当", r['diameter'], r['diameter_error'])


def say_things(rows: list, left: int, dim: int, unit: str | None) -> str:
    out = [phrase("物：{0} 個", len(rows)) + (phrase("（ほかに {0} 個は小さい・多いので測っていない）", left) if left else "")]
    for r in rows:
        place = phrases(", ", (phrase("{0:.1f}", c) for c in r["at"][::-1]))
        out.append(phrase("  {0}. 場所 ({1})　{2}　値 {3:g}{4}", r['no'], place, _size(r, dim), r['value'], ' ' + unit if unit else '') + (phrase("　※{0}", phrases('・', r['notes'])) if r["notes"] else ""))
    return phrases("\n", out)


def say_ledger(book: dict) -> str:
    out = []
    for t in book["times"][1:]:
        p, k = t["place"], t["light"]
        out.append(phrase("{0}：位置 {1}（ずれ {2} px）・明るさ {3:g} 倍 {4:+g}・物 {5} 個", t['time'], p['how'], phrases(', ', (phrase("{0:g}", q) for q in p['shift'])), k['times'], k['plus'], t['things']))
    for e in book["things"]:
        out.append(phrase("番号 {0}（{1}）　{2}", e['no'], e['state'], _size(e['rows'][-1], book['dimensions'])))
        for x in e["events"]:
            line = phrase("    {0}：", x['time']) + phrases("・", x["say"])
            b = x.get("from_before")
            if b:
                more = ([phrase("大きさ {0:+.2f} ± {1:.2f} %", b['size'][0], b['size'][1])] if b["size"][0] is not None else []) + ([phrase("動き {0:.2f} ± {1:.2f} px", b['move_length'][0], b['move_length'][1])] if b["move_length"][0] is not None else [])
                line += "　" + phrases("、", more + [phrase("値 {0:+g} ± {1:g}", b['value'][0], b['value'][1])])
                if x["say_from_first"] != x["say"]:
                    line += "　／最初からは " + phrases("・", x["say_from_first"])
            out.append(line)
    return phrases("\n", out + [phrase("注意：{0}", n) for n in book["notes"]])


TREE = {"新しい": RED, "新しい所": RED, "濃くなった": RED, "広がった": RED, "消えた": BLUE, "薄くなった": BLUE, "縮んだ": BLUE, "分かれた": YELLOW, "くっついた": YELLOW}


def say_tree(got: dict) -> str:
    """階層を、上から順に文で。所の番地は、物の真ん中からの向き（右が 0 度、下が 90 度）と、縁までの何割か"""
    nodes = {n["id"]: n for n in got["nodes"]}
    top = nodes["台紙"]
    out = [phrase("台紙：位置は{0}。物 {1} 個", top['own']['how'], len(top['children']))]
    pm = lambda v, u="": phrase("{0:+g} ± {1:g}{2}", v[0], v[1], u)                                                      # noqa: E731

    def tell(n, deep):
        pad = "  " * deep
        at = n["now"]["at"] if n["now"] else n.get("mapped") or n["was"]["at"]
        line = phrase("{0}{1} {2}　({3:g}, {4:g})　{5}", pad, n['level'], n['id'], at[0], at[1], phrases('・', n['history']))
        if "from" in n:
            line += phrase("（元は 物 {0}）", n['from'])
        if "into" in n:
            line += phrase("（物 {0} へ）", n['into'])
        if n["share"]:
            line += phrase("　番地：{0:g} 度・縁まで {1:.1f} 割", n['share']['way'], 10 * n['share']['out'])
        if n.get("change") and n["history"] != ["同じ"]:
            line += phrase("　濃さの差 {0}", pm(n['change']))
        if n.get("grown") and any(q in n["history"][0] for q in ("広がった", "縮んだ")):
            line += phrase("　広さ {0}", pm(n['grown'], ' %'))
        out.append(line)
        o = n["own"]
        if o:
            turn = pm(o["turn"], " 度") if o["turn"][0] is not None else "分からない"
            out.append(phrase("{0}  動き 右へ {1}・下へ {2} px　大きさ {3}　回り {4}　濃さ {5}", pad, pm(o['move'][0]), pm(o['move'][1]), pm(o['scale'], ' %'), turn, pm(o['tone'])))
        if n.get("within"):
            out.append(phrase("{0}  いつもの範囲の中：{1}", pad, phrases('・', n['within'])))
        same = 0
        for k in n["children"]:
            if nodes[k]["history"] == ["同じ"]:
                same += 1
            else:
                tell(nodes[k], deep + 1)
        if same:
            out.append(phrase("{0}  ほかに、変わっていない所 {1} か所", pad, same))
    for k in top["children"]:
        tell(nodes[k], 0)
    skipped = sum(n["level"] == "物" and not n["own"] for n in got["nodes"])
    out.append(phrase("物の外と、上を見ていない物（{0} 個）の変化は、compare で見る。何の変化かは、人が決める", skipped))
    return phrases("\n", out)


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
    out = [phrase("位置は{0}。間隔 {1} か所", got['place']['how'], len(got['gaps'])) if two else phrase("間隔 {0} か所", len(got['gaps']))]

    def one(q, share):
        if q is None:
            return "測れない"
        v = phrase("{0:g} px 以下", q['under']) if "under" in q else phrase("{0:g} ± {1:g} px", q['gap'][0], q['gap'][1])
        if "mm" in q and "under" not in q:
            v += phrase("（{0:g} ± {1:g} mm）", q['mm'][0], q['mm'][1])
        return v + (phrase("・物の大きさの {0:.1f} %", 100 * share[0]) if share and "under" not in q else "")
    for g in sorted(got["gaps"], key=lambda g: (g["history"] in ("同じ", "分からない"), -abs(g["change"][0]) if g["change"] else 0)):
        name, share = ("物 " if g["things"] else "") + g["id"], g["share"] or [None, None]
        if not two:
            out.append(phrase("{0}　{1}", name, one(g['was'], share[0])))
            continue
        line = phrase("{0}　{1}　{2} → {3}", name, g['history'], one(g['was'], share[0]), one(g['now'], share[1]))
        if g["change"]:
            line += phrase("　差 {0:+g} ± {1:g} px", g['change'][0], g['change'][1])
            if g["percent"] and g["history"] != "同じ":
                line += phrase("（{0:+g} ± {1:g} %）", g['percent'][0], g['percent'][1])
        out.append(line)
    out.append("いちばん狭い所の、縁から縁まで。前の絵の間隔は、撮り方の倍率を今の絵にそろえた値。± は 1 標準偏差で、3 倍を超えた時だけ変わったと言う" if two else "いちばん狭い所の、縁から縁まで。± は 1 標準偏差")
    return phrases("\n", out)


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
        text = phrase("<{0:g}", q['under']) if "under" in q else phrase("{0:.1f}", q['gap'][0])
        if g["change"] and g["history"] != "同じ":
            text += phrase(" ({0:+.1f})", g['change'][0])
        _number(img, text, x + 8, y - 6, colour)
    for name, at in got["_"]["named"]:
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


AGES = {"narrower": ("細くなった", (230, 90, 20)), "wider": ("太くなった", (30, 30, 230)), "gone": ("見えなくなった", (170, 30, 150)), "new": ("新しく見える", (0, 150, 0)), "maybe": ("はっきりしない", (0, 190, 230))}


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


def say_ages(ages: dict) -> str:
    out = [phrase("前の絵「{0}」と、同じ場所の線の太さを比べた：細くなった {1} か所・太くなった {2} か所・見えなくなった {3} か所・新しく見える {4} か所・はっきりしない {5} か所", ages["before"], *(len(ages[k]) for k in AGES))]
    if "shake" in ages:
        out.append(phrase("  変わっていない所の、普段のゆれ ±{0:.0%}（{1} か所の窓から）", ages["shake"], ages["windows"]))
    for k in ("narrower", "wider", "maybe"):
        out += [phrase("  {0}　{1}：太さ {2} px　長さ {3} px", c["no"], phrase("{0}（{1}）", phrase(AGES[k][0]), phrase(AGES[c["why"]][0])), c["width"], c["length"]) if "why" in c else
                phrase("  {0}　{1}：{2} → {3} px（{4:.2f} 倍。普段のゆれの {5} 倍）　長さ {6} px", c["no"], phrase(AGES[k][0]), c["before"], c["now"], c["ratio"], c["times"], c["length"]) for c in ages[k][:8]]
    for k in ("gone", "new"):
        out += [phrase("  {0}　{1}：太さ {2} px　長さ {3} px", c["no"], phrase(AGES[k][0]), c["width"], c["length"]) for c in ages[k][:8]]
    return phrases("\n", [*out, *ages["notes"], phrase("線の図の色：青＝細くなった、赤＝太くなった、紫＝見えなくなった、緑＝新しく見える、黄＝はっきりしない（短い・濃さが大きく違う）。薄い緑は比べた線")])


def say_colour(got: dict) -> str:
    out = [phrase("{0}：{1}", got["name"], got["verdict"])]
    for part, head in ((got, "見た所の {0:.1%} に、絵の全体の下地と違う色が乗っている（{1} か所）"), (got["near"], "見た所の {0:.1%} に、すぐ近くの下地と違う色がある（{1} か所。小さな点や斑点はこちら）")):
        if part["spots"]:
            out.append(phrase(head, part["share"], len(part["spots"])))
        for s in part["spots"][:10]:
            out.append(phrase("  {0}　{1}の上に{2}　{3} px²　下地の色のばらつきの {4:g} 倍", s["no"], s["base"], s["over"], s["px"], s["times"]))
        if len(part["spots"]) > 10:
            out.append(phrase("  ほか {0} か所（答えのファイルに全部ある）", len(part["spots"]) - 10))
    out += [phrase("  層：{0}　{1:.1%}（{2} か所）", q["name"], q["share"], q["places"]) for q in got["layers"] if q["places"]]
    for q in got["lines"][:5]:
        out.append(phrase("  線 {0}　長さ {1} px　太さ {2} px　枝分かれ {3} か所　曲がり {4}（道のり ÷ まっすぐの距離。一番長い区間）", q["no"], q["length"], q.get("width", "－"), q["forks"], q["parts"][0].get("bend", "－")))
    if len(got["lines"]) > 5:
        out.append(phrase("  ほか {0} 本（答えのファイルに全部ある）", len(got["lines"]) - 5))
    if "ages" in got:
        out.append(say_ages(got["ages"]))
    return phrases("\n", [*out, *got["notes"], got["key"]])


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


def say_look(got: dict) -> str:
    out = [phrase("{0}：{1}", got["name"], got["verdict"]), phrase("見方ごとの数（確か＋候補）")]
    out += [phrase("  {0}　{1} ＋ {2}", phrase(m["name"]), m["sure"], m["maybe"]) for m in got["modes"].values() if "sure" in m]
    many = [f for f in got["found"] if len(f["seen_by"]) > 1]
    if len(got["modes"]) > 1:
        out.append(phrase("見つけた所 {0} か所。うち、二つ以上の見方で見えた所 {1} か所", len(got["found"]), len(many)))
    from .look import MODES
    for f in got["found"][:20]:
        out.append(phrase("  {0}　{1}（{2}, {3}）　{4}　見えた見方：{5}", f["no"], phrase("確か") if f["sure"] else phrase("候補"), f["at"][0], f["at"][1], f["what"], phrases("・", [phrase("{0} {1} 倍", phrase(MODES[m][0]), v["times"]) for m, v in f["seen_by"].items()])))
    if len(got["found"]) > 20:
        out.append(phrase("  ほか {0} か所（答えのファイルに全部ある）", len(got["found"]) - 20))
    return phrases("\n", [*out, *got["notes"]])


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
