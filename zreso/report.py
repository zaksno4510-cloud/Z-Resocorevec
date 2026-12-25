"""答えを、人が読む文にする。色と名前の約束も、ここに置く（図は draw、動かして見る画面は view）。"""
from __future__ import annotations

import numpy as np

from . import cause as CA
from .say import phrase, phrases
from .size import tell

RED, BLUE, YELLOW, PURPLE, GREEN, ORANGE, USUAL, EASED = (50, 50, 230), (235, 120, 30), (20, 200, 240), (200, 60, 170), (90, 170, 40), (20, 125, 250), (150, 140, 125), (200, 185, 150)          # 青緑赤
# 種類：見る人が、上から順に確かめるための分け方。本物かどうかは決めない。名前・記号・説明・色
SORTS = {"clear": ("明確な変化", "●", "撮影条件の違いでは説明できない、はっきりした差", (45, 45, 235)), "place": ("位置・形状の変化", "■", "動いた・形や大きさが変わった", (235, 150, 40)),
         "split": ("原因がはっきりしない変化", "◆", "差はあるが、撮影条件の違いや、良品でも出る差かもしれない", (205, 60, 175)), "faint": ("微細な変化", "▲", "弱いが、差が出ている。偶然の事もある", (20, 205, 250)),
         "usual": ("正常変動の範囲", "○", "良品のばらつきや、撮影条件の違いで説明できる", USUAL)}
DULL = (215, 125, 45)
SHADE = (140, 175, 185)
FAINT = (235, 225, 170)                        # 弱い差：薄い水色
STRONG = 1.3                              # 良品でも出る強さの差でも、見つけた線のこの倍より強ければ「明確」に入れる（基板の調整用の絵で、傷の印 46 個中 35 個が入り、余計は 407 個中 154 個）


def sort_of(c: dict, sure: bool, line: float) -> str:
    """違う所の種類（SORTS）。弱い物は微細。撮り方で説明できてしまう物と、良品でも出る強さの物は、形が変わっていても「はっきりしない」に入れる。line：見つけた線"""
    if not sure:                                             # 強いのに「確か」に入らなかった物（良品でも大きく違う所）は、弱い物と混ぜない
        return "split" if c["strength"] >= line else "faint"
    v = c.get("views") or {}
    if any(v.get(k) is False for k in ("noise", "goods", "taking", "close", "peers", "plain")) or v.get("rarity") is False and c["strength"] < STRONG * line:
        return "split"
    if c.get("close", {}).get("what") == "spread":
        return "place"
    return "place" if c["kind"] in ("動いた（元の所）", "動いた（来た所）", "形が変わった", "ここだけ小さい", "ここだけ大きい", "並びから外れている") or (c.get("trait") or {}).get("what") == "shift" else "clear"


def sorts(got: dict) -> dict:
    """種類ごとの、違う所の番号"""
    out = {k: [] for k in SORTS if k != "usual"}
    for sure, many in ((True, got.get("changes", [])), (False, got.get("maybe", []))):
        for c in many:
            out[sort_of(c, sure, got["threshold"])].append(c["no"])
    return out


def _lines(got: dict) -> list:
    unit = phrase(" {0}", got['unit']) if got.get("unit") else ""
    out = [phrase("答え：{0}", got['verdict']) + (phrase("（{0}）", got['why']) if got.get("why") else phrase("（{0} か所）", len(got['changes'])) if got["changes"] else "")]
    if got.get("peers"):
        q = got["peers"]
        out.append(phrase("仲間くらべ：同じ形の物 {0} 個どうしを見比べた", q["many"]) + (phrase("（並び方：{0}、間隔 {1:g} px）", ORDER[q["order"]], q["pitch_px"]) if q["order"] else ""))
    elif got.get("by") == "plain":
        out.append("面くらべ：なめらかな一つの面とみて、もとからある模様より強い所を探した")
    p = got.get("place") if "by" not in got else None         # 一枚だけの検査には、重ねる相手が無い
    if p and "shift_mm" in p:
        out.append(phrase("位置：{0}", p['how']) + (phrase("（ずれ {0} mm・傾き {1:g} 度・誤差 {2} px）", phrases(', ', (phrase("{0:g}", v) for v in p['shift_mm'])), p['turn'], p['error_px']) if p["how"] == "重ねた" else ""))
    elif p:
        out.append(phrase("位置：{0}", p['how']) + (phrase("（ずれ {0:g}, {1:g} px・回転 {2:g} 度・大きさ {3:g} 倍・誤差 {4} px）", p['shift'][0], p['shift'][1], p['turn'], p['size'], p['error_px']) if p["how"] == "重ねた" else ""))
        if "tilt_deg" in p:
            out.append(phrase("撮った向き：前の画像と {0:g} 度違う（端で {1:g} px 動く）。前の画像を、今の画像の向きに直してから比べた。平らな面では合うが、高さのある物の側面は、違いに見える事がある", p['tilt_deg'], p['tilt_px']))
    if got.get("unlike_goods"):
        u = got["unlike_goods"]
        out.append(phrase("画像全体の、良品からの外れ：ふつうの良品の {0:.2f} 倍（良品どうしでも {1:.2f} 倍までは出る）", u["times"], u["goods_most"]))
    if p and p.get("bend_px"):
        far = [e for e in got.get("eased", []) if e["px"] >= 30]
        out.append(phrase("なだらかなずれ（呼吸・置き方など）：最大 {0:g} px を直して比べた", p['bend_px']) + (phrase("。直したら合った所 {0} か所は「ずれを直したら合った所」（薄い灰）として残してある", len(far)) if far else ""))
    if p and p.get("flex_mm"):
        out.append(phrase("なだらかなずれ（呼吸・姿勢など）：最大 {0:g} mm・真ん中 {1:g} mm を直して比べた", p['flex_mm'], p['flex_middle_mm']))
    if got.get("axis"):
        (x0, y0), (x1, y1) = got["axis"]
        out.append(phrase("左右の軸：画像の上の端で x = {0:g}、下の端で x = {1:g}", x0, x1) + (phrase("。正常な人 {0} 人の左右差の範囲と見比べた", got['people']) if got.get("people") else "。正常な人の左右差は見ていないので、心臓のように、もともと左右で違う所も出る"))
    if got.get("focus"):
        f = got["focus"]
        out.append(phrase("細かさ：{0}の画像の方が細かいので、{1:g} px ぼかして、そろえてから比べた。粗い方に写っていない細かい違いは、分からない", '前' if f['was_px'] else '今', max(f.values())))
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
        out.append(phrase("  {0}. {1} {2}{3}　場所 {4}({5:g}, {6:g}{7})　{8}　差 {9}　確かさ 検出の基準の {10:.1f} 倍", c['no'], sort[c['no']], heading(c), more, c.get('side', ''), c['at'][0], c['at'][1], deep, size, d, c['strength'] / got['threshold']))
        if c.get("cells"):
            out.append(phrase("     {0}：{1}", *tell_cells(c)[0]))
        for name, words in tell_names(c):
            out.append(phrase("     {0}：{1}", name, words))
        for fine in (tell(c.get("size")), tell_volume(c.get("volume")), tell_goods(c, unit)):
            if fine:
                out.append("     " + phrases("　", (phrase("{0} {1}", k, v) for k, v in fine)))
        if c.get("views"):
            out.append("     判断の根拠　" + phrases("　", (phrase("{0}{1}", m, name) + (phrase("（{0}）", why) if m == "×" else "") for m, name, why in tell_views(c, got["threshold"]) if m != "－")))
    if got.get("maybe"):
        out.append(phrase("候補（弱くて言い切れない。人が見て決める所）：{0} か所　", len(got['maybe'])) + phrases("　", (phrase("({0:g}, {1:g})", m['at'][0], m['at'][1]) for m in got["maybe"][:12])) + ("　…" if len(got["maybe"]) > 12 else ""))
    if got.get("small"):
        out.append(phrase("  ほかに、設定より小さい差が {0} か所（数えていない）", got['small']))
    if got.get("more"):
        out.append("  まだ残りがある（多過ぎるので途中で止めた）")
    if got.get("limit"):
        out.append("この画像で 9 割見つかる見こみの、一番弱い差：" + phrases("、", (phrase("直径 {0:g} px", r['diameter_px']) + (phrase("（{0:g} mm）", r['diameter_mm']) if "diameter_mm" in r else "") + phrase(" なら {0:g}{1}", r['least_difference'], unit) for r in got["limit"])))
    if got.get("seen", 1) < .9999:
        out.append(phrase("比べたのは、画像の {0:.1%}。残りは見ていない", got['seen']))
    if got.get("clipped"):
        out.append(phrase("両方とも白飛びか黒つぶれで、違いが分からない所：{0:.1%}", got['clipped']))
    return out + [phrase("注意：{0}", n) for n in got["notes"]]


ORDER = {"縦横": "縦横にそろう", "一列": "一列", "円": "円の形"}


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
    if got.get("unsized"):
        out.append(phrase("弱い候補のうち {0} か所は、大きさが測れないので、基準を当てていない", got["unsized"]))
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
TRAIT = {"shift": "元の位置からずれている（折れ・曲がり・外れなら、こう見える）", "streak": "前には無かった筋がある（傷・ひびなら、こう見える）", "line_gone": "前にあった筋が無い"}
PART = {"missing": "あるべき物が無い", "unexpected": "無いはずの物がある", "altered": "物はあるが、様子が違う"}
SEEN = {"view": "良品のどれとも眺めが違う", "texture": "画素の段差が良品と違う", "split": "一つだった画素の群が割れている", "outline": "あるはずの境目が無い"}
CLOSE = {"spread": "元の群とつながったまま、外へ広がっている", "buzz": "表面の並びが乱れている（ざわつき）", "stuck": "何ともつながらず、上に乗っている（ゴミかもしれない）", "new": "良品のどれにも無い色の所", "same": "良品のどれかと同じに見える"}
CLOSER = {"spread": "広がっている", "buzz": "表面がざわついている", "stuck": "上に乗っている", "new": "良品に無い色", "same": ""}
SHORT = {"missing": "あるべき物が無い", "unexpected": "無いはずの物がある", "altered": "様子が違う", "shift": "元の位置からずれている", "streak": "新しい筋", "line_gone": "あった筋が無い"}
# 一枚だけの検査では「前の絵」が無いので、仲間（並んだ同じ物）か、まわりと比べて言う
ONE = {"増えた": "{0}に無い物がある", "消えた": "{0}にはある物が無い", "変わった": "{0}と様子が違う", "形が変わった": "{0}と形が違う", "shift": "{0}とは位置がずれている", "streak": "{0}に無い筋がある", "line_gone": "{0}にはある筋が無い"}


def _whom(c: dict) -> str | None:
    """一枚だけの検査で、何と比べた答えか"""
    return "仲間" if "peers" in c else "まわり" if "plain" in c else None


def heading(c: dict, short: bool = False) -> str:
    """見出し：変わり方と、分かる時は、それを言葉で。short：言葉だけ（狭い一覧のため）"""
    what = (c.get("part") or c.get("trait") or {}).get("what")
    if _whom(c):
        return phrase(ONE.get(what) or ONE.get(c["kind"], c["kind"]), _whom(c))
    if not what and c.get("close", {}).get("times"):
        what = CLOSER[c["close"]["what"]]
        return what if short else phrase("{0}：{1}", c["kind"], what)
    return c["kind"] if not what else SHORT[what] if short else phrase("{0}：{1}", c["kind"], SHORT[what])


def title(c: dict, moved: bool = False, rows=()) -> str:
    """画面の一覧に出す、短い見出し。部品の名前が分かる時は、名前も。moved：元と先が、一つにまとまっている。rows：まとまりの、全部の行"""
    said = "位置のずれ" if moved else "位置か形が違う" if {"消えた", "増えた"} <= {r["kind"] for r in rows} else heading(c, short=True)
    said = {"消えた": "あった物が無い", "増えた": "無かった物がある", "変わった": "色や濃さが違う", "形が変わった": "形が違う", "元の位置からずれている": "位置のずれ"}.get(said, said)
    name = max((q for r in rows or [c] for q in r.get("names", [])), key=lambda q: q["of_it"], default={})
    return phrase("{0}：{1}", name["name"], said) if name.get("of_it", 0) > .5 else said


def tell_goods(c: dict, unit: str = "") -> list:
    """正常な絵の範囲・左右の組・丸い影の、(見出し, 文) の並び"""
    out = []
    if "mirror" in c:
        x, y = c["mirror"]["at"]
        out.append(("向かい側", phrase("{0}の ({1:g}, {2:g})。値は、この側 {3:g}{4}・向かい側 {5:g}{6}", '画像の左' if c['side'] == '画像の右' else '画像の右', x, y, c['now'], unit, c['was'], unit) if not isinstance(c["now"], list) else phrase("{0}の ({1:g}, {2:g})", '画像の左' if c['side'] == '画像の右' else '画像の右', x, y)))
    if "shape" in c:
        s = c["shape"]
        out.append(("まわりより", phrase("値が{0}{1}い影。直径のめやす {2:g} px", s['side'], s['kind'], s['diameter_px']) + (phrase("（{0:g} mm）", s['diameter_mm']) if "diameter_mm" in s else "")))
        if s.get("times_people"):
            out.append(("正常な人の、その近くで一番強い所の", phrase("{0:g} 倍", s['times_people'])))
    if "form" in c:
        out.append(("まわりより", phrase("値が{0}{1}", c['form']['side'], FORM[c['form']['kind']])))
    if "trait" in c and not _whom(c):
        p = c["trait"]
        out.append(("見え方", TRAIT[p["what"]] + (phrase("（長さ {0:g} px、幅 {1:g} px）", p["length_px"], p["width_px"]) if "length_px" in p and "length" not in (c.get("size") or {}) else phrase("（{0:g} px）", p["move_px"]) if "move_px" in p else "")))
    if "part" in c:
        p = c["part"]
        out.append(("部品", PART[p["what"]]))
        out.append(("見えた調べ方", phrases("・", (SEEN[k] for k in p["seen_by"]))))
    if "close" in c:
        q = c["close"]
        out.append(("近くで見ると", CLOSE["same"] if not q["times"] else phrases("。", [CLOSE[q["what"]], phrase("長さ {0:g} px・幅 {1:g} px（元の大きさ）", q["length"], q["width"]), *([phrase("元の群から外へ {0:g} px", q["spread"])] if q["what"] == "spread" else []),
                                            phrase("ふつうの良品で一番大きい所の、{0:g} 倍", q["times"])])))
    if "tint" in c:
        out.append(("下地の色 → 乗った色", phrase("{0} → {1}", c["tint"]["base"], c["tint"]["over"])))
    if "size_times" in c:
        out.append(("物の大きさ", phrase("仲間の {0:g} 倍", c["size_times"]) + (phrase("（ほかの仲間は {0:g}〜{1:g} 倍）", *c["usual_times"]) if "usual_times" in c else "")))
    if "tone_times" in c:
        out.append(("全体の濃さ", "仲間の " + phrases("・", (phrase("{0:g}", q) for q in c["tone_times"])) + (" 倍（赤・緑・青の順）" if len(c["tone_times"]) == 3 else " 倍")))
    if "off_px" in c:
        out.append(("並びの場所からのずれ", phrase("{0:g} px（ほかの仲間は、ふつう {1:g} px）", c["off_px"], c["usual_px"])))
    if "peers" in c:
        q = c["peers"]
        out.append(("仲間と比べると", (phrase("仲間のばらつきの {0:g} 倍", q["times"]) if q["times"] is not None else "仲間のばらつきは測れない") + _alike(q["alike"])))
    if "plain" in c:
        q = c["plain"]
        out.append(("面の模様と比べると", phrase("面の模様だけで 1 枚に 1 回出る強さの {0:g} 倍", q["times"]) + _alike(q["alike"])))
    if "times_goods" in c:
        out.append(("正常な画像どうしの違いの、一番大きい所の", phrase("{0:g} 倍", c['times_goods'])))
    if "times_near" in c:
        out.append(("良品の、その近くで一番強い形の", phrase("{0:g} 倍", c['times_near'])))
    return out


def _alike(many) -> str:
    return phrase("。同じくらい違う所が、ほかに {0} か所", many) if many else ""


def tell_views(c: dict, line: float) -> list:
    """見方ごとの答え：（○ 違うと言った・× 言えない・－ 測れない, 見方, その理由）"""
    v, why = c.get("views"), c.get("cause") or {}
    if not v:
        return []
    mark = {True: "○", False: "×", None: "－"}
    said = lambda key, yes, no, none: [(mark[v[key]], CA.NAMES[key], {True: yes, False: no, None: none}[v[key]])] if key in v else []           # noqa: E731
    rare = "良品 1 枚に 1 回より多く出る" if "rarity" not in c else "良品 1 枚に 0.001 回か、それより少ない" if c["rarity"] <= .001 else phrase("良品 1 枚に {0:.2g} 回", c['rarity'])      # それより下は、少ない良品からの見こみ。細かい数を言わない
    often = {k: "" if c[k]["chance"] is None else phrase("{0}だけで、1 枚に 0.001 回か、それより少ない", name) if c[k]["chance"] <= .001 else phrase("{0}だけで、1 枚に {1:.2g} 回", name, c[k]["chance"]) for k, name in (("peers", "仲間のばらつき"), ("plain", "面の模様")) if k in c}
    goods = phrase("良品どうしの違いの、一番大きい所の {0:g} 倍", c['times_goods']) if "times_goods" in c else ""
    told = phrases("・", (phrase("{0} {1:.0%}", name, why[k]) for k, name in (("light", "明るさ"), ("move", "ずれ"), ("blur", "ぼけ"), ("all", "合わせて")) if k in why)) + " まで説明できる"
    return [*said("noise", phrase("見つけた線の {0:.1f} 倍", c['strength'] / line) if c["strength"] >= line else "", "ノイズだけでも、たまに出る強さ", ""), *said("goods", goods, goods, "正常（良品）の良品データが無い" if "form" not in c and "shape" not in c else "形で見つけた所"),
            *said("rarity", rare, rare, "同じ設計の良品データが無いか、見えない所のすぐそば"), *(said("tint", phrase("{0}の上に{1}。良品の色のばらつきの {2:g} 倍", c['tint']['base'], c['tint']['over'], c['tint']['times_goods']), "", "") if v.get("tint") else []), *(said("form", "細長い・丸い・かたまりの形が、良品より強い", "", "") if v.get("form") else []), *(said("close", *[phrase("ふつうの良品で一番大きい所の、{0:g} 倍", c["close"]["times"])] * 3) if "close" in c else []),
            *(q for k in ("peers", "plain") for q in said(k, often.get(k, ""), often.get(k, ""), "仲間が少ないか、見えない所で、測れない")), *said("taking", told, told, "測れない")]


def tell_names(c: dict) -> list:
    """乗っている部品：(見出し, 名前)。部品表を渡していなければ空"""
    if c.get("names"):
        return [("部品", phrases("・", (q["name"] for q in c["names"][:6])) + (phrase(" ほか {0} 個", len(c["names"]) - 6) if len(c["names"]) > 6 else ""))]
    return [("部品", phrase("どの部品の上でもない（一番近い {0} まで {1:g} px）", c["near"]["name"], c["near"]["px"]))] if "near" in c else []


def tell_cells(c: dict) -> list:
    """触れているシートのマス：(見出し, 番号)"""
    cells = phrases("・", c["cells"][:6]) + (phrase(" ほか {0} マス", len(c['cells']) - 6) if len(c["cells"]) > 6 else "")
    return [("位置番号", cells)]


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
        out.insert(1, phrase("使った画像：{0} 枚（", len(t)) + phrases("、", (phrase("{0}. {1}", k + 1, q['name']) + (phrase("＝{0:g} 日目", q['at'] - t[0]['at']) if got["dated"] else "") for k, q in enumerate(t))) + "）")
        for c in got["changes"]:
            at = next((k for k, s in enumerate(out) if s.startswith(phrase("  {0}. ", c['no']))), None)
            if at is not None:
                out[at + 1:at + 1] = ["     " + phrase("{0}：{1}", k, v) for k, v in tell_when(c, t, got["dated"], unit)]
        if got["once"]:
            out.append("途中の 1 枚だけに写った物（今の変化ではない）：" + phrases("、", (phrase("{0} の ({1:g}, {2:g})", q['time'], q['at'][0], q['at'][1]) for q in got["once"][:12])))
    return phrases("\n", out)


def say_motion(got: dict) -> str:
    way = lambda v: phrases("・", ([phrase("{0}へ {1:.2f}", '右' if v[0] > 0 else '左', abs(v[0]))] if abs(v[0]) > .005 else []) + ([phrase("{0}へ {1:.2f}", '下' if v[1] > 0 else '上', abs(v[1]))] if abs(v[1]) > .005 else [])) or "0"      # noqa: E731
    out = [phrase("動き：{0}　測れた所 {1:.0%}（{2} 升目）", phrase("動いた所がある（{0} か所）", len(got['parts'])) if got['parts'] else '動きを測れない所がある' if got.get('unmatched') else '動いた所は見つからない', got['seen'], int(got['known'].sum()))]
    p = got["place"]
    out.append(phrase("置き方の違い（引いた分）：ずれ {0:g}, {1:g} px・回転 {2:g} 度", p['shift'][0], p['shift'][1], p['turn']))
    for r in got["parts"][:20]:
        m = r["most"]
        out.append(phrase("  {0}. 枠 ({1}, {2}) から {3}×{4}　ならして {5} px　最大 {6:g} ± {7:g} px", r['no'], r['box'][0], r['box'][1], r['box'][2], r['box'][3], way(r['move']), m['px'], m['error']) + (phrase("（{0:g} ± {1:g} mm）", m['mm'], m['error_mm']) if "mm" in m else "") + phrase("、場所 ({0:g}, {1:g})", m['at'][0], m['at'][1]))
        if "stretch" in r:
            v, e = r["stretch"]
            out.append(phrase("     広さの{0} 最大 {1:.2%} ± {2:.2%}", '伸び' if v > 0 else '縮み', abs(v), e))
    return phrases("\n", out + [phrase("注意：{0}", n) for n in got["notes"]])


def _size(r, dim):
    if r["edge"]:
        return "画像の端にかかる（背景など。大きさは分からない）"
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
            out.append(phrase("{0}  動き 右へ {1}・下へ {2} px　大きさ {3}　回転 {4}　濃さ {5}", pad, pm(o['move'][0]), pm(o['move'][1]), pm(o['scale'], ' %'), turn, pm(o['tone'])))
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
    still = [k for k in top["children"] if nodes[k]["history"] == ["同じ"]]
    for k in top["children"]:                                 # 変わった物から先に。変わっていない物は、番号だけ
        if k not in still:
            tell(nodes[k], 0)
    if still:
        out.append(phrase("変わっていない物 {0} 個　{1}", len(still), phrases("・", still)))
    skipped = sum(n["level"] == "物" and not n["own"] for n in got["nodes"])
    out.append(phrase("物の外と、上を見ていない物（{0} 個）の変化は、compare で見る。何の変化かは、人が決める", skipped))
    return phrases("\n", out)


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
    out.append("いちばん狭い所の、縁から縁まで。前の画像の間隔は、撮り方の倍率を今の画像にそろえた値。± は 1 標準偏差で、3 倍を超えた時だけ変わったと言う" if two else "いちばん狭い所の、縁から縁まで。± は 1 標準偏差")
    return phrases("\n", out)


AGES = {"narrower": ("細くなった", (230, 90, 20)), "wider": ("太くなった", (30, 30, 230)), "gone": ("見えなくなった", (170, 30, 150)), "new": ("新しく見える", (0, 150, 0)), "maybe": ("はっきりしない", (0, 190, 230))}


def say_ages(ages: dict) -> str:
    out = [phrase("前の画像「{0}」と、同じ場所の線の太さを比べた：細くなった {1} か所・太くなった {2} か所・見えなくなった {3} か所・新しく見える {4} か所・はっきりしない {5} か所", ages["before"], *(len(ages[k]) for k in AGES))]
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
    for part, head in ((got, "見た所の {0:.1%} に、画像の全体の下地と違う色が乗っている（{1} か所）"), (got["near"], "見た所の {0:.1%} に、すぐ近くの下地と違う色がある（{1} か所。小さな点や斑点はこちら）")):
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


def say_look(got: dict) -> str:
    out = [phrase("{0}：{1}", got["name"], got["verdict"]), phrase("調べ方ごとの数（確か＋候補）")]
    out += [phrase("  {0}　{1} ＋ {2}", phrase(m["name"]), m["sure"], m["maybe"]) for m in got["modes"].values() if "sure" in m]
    many = [f for f in got["found"] if len(f["seen_by"]) > 1]
    if len(got["modes"]) > 1:
        out.append(phrase("見つけた所 {0} か所。うち、二つ以上の調べ方で見えた所 {1} か所", len(got["found"]), len(many)))
    from .look import MODES
    for f in got["found"][:20]:
        out.append(phrase("  {0}　{1}（{2}, {3}）　{4}　見えた調べ方：{5}", f["no"], phrase("確か") if f["sure"] else phrase("候補"), f["at"][0], f["at"][1], f["what"], phrases("・", [phrase("{0} {1} 倍", phrase(MODES[m][0]), v["times"]) for m, v in f["seen_by"].items()])))
    if len(got["found"]) > 20:
        out.append(phrase("  ほか {0} か所（答えのファイルに全部ある）", len(got["found"]) - 20))
    return phrases("\n", [*out, *got["notes"]])
