"""答えを、人が見る絵と文にする。8 bit に落とすのは、ここだけ。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .size import tell

RED, BLUE, YELLOW, PURPLE, USUAL, EASED = (50, 50, 230), (235, 120, 30), (20, 200, 240), (200, 60, 170), (150, 140, 110), (120, 190, 205)          # 青緑赤
MARK = {"増えた": RED, "消えた": BLUE, "動いた（元の所）": YELLOW, "動いた（来た所）": YELLOW, "形が変わった": YELLOW, "変わった": PURPLE}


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


def colour_picture(got: dict, test) -> np.ndarray:
    """調べる絵を灰にして、違う所に色を付ける。赤：増えた　青：消えた　黄：場所や形が変わった　紫：濃さや色が変わった　水色がかった灰：ふだんの揺れの範囲　薄い黄：なだらかなずれを直したら合った所。
    濃い色と番号は「確か」、薄い色と丸は「候補」（人が見て決める所）。斜線は、比べていない所。"""
    grey = look(np.nan_to_num(test.values, nan=0.), inverted=test.inverted)
    img = cv2.cvtColor(cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    marks, see = got["_"].get("marks"), got["_"].get("see")
    if marks is not None:
        img[got["_"]["usual"]] = .65 * img[got["_"]["usual"]] + .35 * np.float32(USUAL)
        img[got["_"]["eased"]] = .6 * img[got["_"]["eased"]] + .4 * np.float32(EASED)
        for c, a in [(c, .75) for c in got["changes"]] + [(c, .4) for c in got["maybe"]]:
            at = marks == c["no"]
            img[at] = (1 - a) * img[at] + a * np.float32(MARK[c["kind"]])
    img = img.astype(np.uint8)
    if see is not None:
        y, x = np.indices(see.shape)
        img[(~see | got["_"].get("blind", False)) & ((x + y) % 8 < 2)] = (150, 150, 150)
    for c in got["changes"]:
        x, y, w, h = c["box"]
        _number(img, c["no"], x + w + 3, y + h // 2 + 4, (30, 30, 30))
    for c in got.get("maybe", []):
        x, y, w, h = c["box"]
        cv2.circle(img, (x + w // 2, y + h // 2), max(w, h) // 2 + 7, MARK[c["kind"]], 1, cv2.LINE_AA)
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
    if p and p.get("bend_px"):
        far = [e for e in got.get("eased", []) if e["px"] >= 30]
        out.append(f"なだらかなずれ（呼吸・置き方など）：最大 {p['bend_px']:g} px を直して比べた" + (f"。直したら合った所 {len(far)} か所は「ずれを直したら合った所」（薄い黄）として残してある" if far else ""))
    if got.get("light"):
        out.append("明るさ：基準を " + "、".join(f"{t['times']:g} 倍・真ん中で {t['plus']:+g}{unit}" for t in got["light"]) + " に直して比べた")
    for c in got["changes"]:
        d = c["difference"]
        d = f"{d:+g}{unit}" if not isinstance(d, list) else "色ごとに " + "・".join(f"{q:+g}" for q in d)
        size = f"{c['px']} px" + (f"（{c['mm2']:g} mm²）" if "mm2" in c else f"（{c['mm3']:g} mm³" + (f"、直径 {c['diameter_mm']:g} mm の球に相当" if "diameter_mm" in c else "") + "）" if "mm3" in c else "")
        deep = f"、断面 {c['box'][2] + 1}〜{c['box'][2] + c['box'][5]}" if len(c["box"]) == 6 else ""
        more = f"、{c['to']} 番へ {np.hypot(*c['move']):.1f} px" if "to" in c else ""
        out.append(f"  {c['no']}. {c['kind']}{more}　場所 ({c['at'][0]:g}, {c['at'][1]:g}{deep})　{size}　差 {d}　確かさ しきい値の {c['strength'] / got['threshold']:.1f} 倍")
        fine = tell(c.get("size"))
        if fine:
            out.append("     " + "　".join(f"{k} {v}" for k, v in fine))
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
