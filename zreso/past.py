"""過去の絵を全部使う：同じ物を、日を変えて何度も撮った絵から、「今だけ」「途中から」「少しずつ」の変化を見つける。

  そろえる   どの絵も、いちばん新しい絵の場所と明るさへ重ねる（印は、今見ている絵の上に付く）
  形で見る   時間の形ごとに、全部の絵を「前の側」と「後の側」の二枚にまとめ、いつもの比べ方（compare）に渡す。
            「3 枚目から」なら、1〜2 枚目の平均と、3 枚目からの平均。「少しずつ」なら、古いほど前・新しいほど後の重みで混ぜる。
            何枚も混ぜた分だけ雑音が減り、二枚だけでは見えない弱い変化が見える
  揺れを引く  その形で説明できない揺れ（毎回動く縁など）は、場所ごとの「ふだんの揺れ」として甘く見る
  言う事    いつから・どんな進み方か、日ごとの値と ±、進む速さ。見分けられない時は、見分けられないと言う

途中の 1 枚だけに写った物（ゴミ・その日だけの影）は、今の変化とは別に言い、混ぜない。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL, base as B0, cause as CA, noise as NO, seek as SE
from .compare import LEFT, CompareError, Rules, compare as pair
from .normal import onto
from .read import Picture
from .say import phrase
from .work import each, median

ONCE = 5.                    # 前の絵とも次の絵とも、雑音の何倍違えば「その 1 枚だけ」か
SLID = 3.                    # px：その 1 枚だけの違いのうち、ここまでの縁のずれで説明できる物は、写った物と言わない
UNEVEN = .15                 # 広さを言うのは、まわりの地のでこぼこが、物の濃さのこの割合までの時
SPLIT = 4.                   # 当てはまりの悪さ（カイ 2 乗）の差がこれより小さい時間の形どうしは、見分けられない（およそ 2 標準偏差）
TRIES = 200                  # ± を測るために、同じ形の窓を置いてみる場所の数


@dataclass
class Shape:
    name: str                # 今だけ・途中から・少しずつ
    since: int               # 変わった後の、最初の絵（0 から。少しずつの時は 0）
    weight: np.ndarray       # 絵ごとの重み。前の側の合計 −1、後の側の合計 +1


def shapes(t: np.ndarray) -> list[Shape]:
    n = len(t)
    out = [Shape("今だけ" if k == n - 1 else "途中から", k, np.where(np.arange(n) < k, -1 / k, 1 / (n - k))) for k in range(1, n)]
    if n > 2:
        c = t - t.mean()
        out.append(Shape("少しずつ", 0, c / c[c > 0].sum()))
    return out


def compare(series: list[Picture], times: list[float] | None = None, rules: Rules | None = None, leave: np.ndarray | None = None) -> dict:
    """series は古い順。times は日付など（無ければ 1 枚ごとに 1）。戻り値は、二枚の compare と同じ形に、いつから・日ごとの値を足した物"""
    rules = rules or Rules()
    if len(series) < 2:
        raise CompareError("比べるには、2 枚以上要ります")
    dated = times is not None
    t = np.float64(times if dated else np.arange(len(series)))
    if len(t) != len(series) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise CompareError("日付は、画像と同じ数だけ、古い順に要ります（同じ日は並べられません）")
    now = series[-1]
    S, ends, slack, names, t, notes, base = _stack(series, t, rules)
    n = len(S)
    once = _once(S, series, now, names) if n > 2 else []
    ways = shapes(t)
    shake = _shake(S, ways) if n >= 4 else None
    share = replace(rules, bend=False, turned=False, false_per_picture=rules.false_per_picture / np.sqrt(len(ways)), maybe_per_picture=rules.maybe_per_picture / np.sqrt(len(ways)))      # 何通りも試す分、偶然も増えるので、許す回数を分ける。形どうしは似ているので、数の分だけは要らない（5 通りで 1.6〜2 通り分だった）
    still = AL.Laid(np.eye(2, 3), "そのまま", 0., 1., slack=slack)
    got = []
    for way in ways:
        a, b = _two(S, ends, way, now, shake)
        got.append(pair(a, b, share, leave, still))
    good = [k for k, g in enumerate(got) if g["verdict"] in ("違う所がある", "違いは見つからない")]
    if not good:
        return got[-1]
    out = _together([got[k] for k in good], [ways[k] for k in good], S.shape[1:3])
    out["_"].update(stack=S, laid=base[0], base=base[1])      # シートは、いちばん古い絵に貼る（絵が増えても番号が変わらない）
    out["_"]["ref"] = np.where(np.isfinite(S[0]), S[0], np.nan_to_num(S[-1]))
    _follow(out["changes"] + out["maybe"], out["_"]["marks"], S, t, ways, names)
    out.update(notes=[*notes, *out["notes"]], once=once, times=[{"name": s, "at": float(v)} for s, v in zip(names, t)], dated=dated)
    out.pop("normals", None)
    return out


def _stack(series, t, rules):
    """(絵の枚数, たて, よこ, 色) の値と、振り切れた所。見えない所は NaN。いちばん新しい絵の場所と明るさ"""
    raw = [B0.prepare(p) for p in series]
    if len({v.shape[2] for v, _ in raw}) > 1:
        raise CompareError("色の持ち方（灰・色・透け）がそろっていません")
    if len({p.unit for p in series if p.unit}) > 1:
        raise CompareError("値の単位がそろっていません")
    aim, off = raw[-1]
    stack, ends, keep, notes, base, slack = [], [], [], [], None, np.full(off.shape, LEFT[0], np.float32)
    for k, same in enumerate(each(lambda k: onto(*raw[k], aim, off, series[k], series[-1], rules), range(len(raw) - 1), off.size)):
        v, m = raw[k]
        if same is None and v.shape == aim.shape and _plain(aim, off):
            same = np.where(m[..., None], np.nan, v).astype(np.float32), AL.Laid(np.eye(2, 3), "確かめられない", np.inf, 0.)
            notes.append(phrase("{0}：位置を確かめる手がかりが無い画像。ずれていないものとして比べた", series[k].name))
        if same is None:
            notes.append(phrase("{0} は、今の画像と位置を合わせられないので使っていない", series[k].name))
            continue
        stack.append(same[0])
        lift = AL.lay(np.atleast_3d(series[k].ends).astype(np.float32), np.zeros(m.shape, bool), same[1], off.shape, cv2.INTER_CUBIC)[0].reshape(*off.shape, -1)
        ends.append((lift > .5).astype(np.int8) - (lift < -.5).astype(np.int8))
        keep.append(k)
        base = base or (same[1], m.shape)
        if same[1].bend is not None:
            slack = np.maximum(slack, LEFT[0] + LEFT[1] * np.hypot(same[1].bend[..., 0], same[1].bend[..., 1]))
    if not stack:
        raise CompareError("過去の画像のどれとも、位置を合わせられません")
    keep.append(len(raw) - 1)
    return np.stack(stack + [np.where(off[..., None], np.nan, aim).astype(np.float32)]), np.stack(ends + [np.atleast_3d(series[-1].ends)]), slack, [series[k].name for k in keep], t[keep], notes, base


def _plain(v, miss) -> bool:
    """位置の手がかりになる形が、何も無い絵か"""
    g = np.where(miss, 0, v[..., 0])
    return NO.mad(cv2.GaussianBlur(g, (0, 0), 4)[~miss]) < NO.mad((g - cv2.GaussianBlur(g, (0, 0), 1))[~miss])


def _once(S, series, now, names) -> list:
    """途中の 1 枚だけに写った物。その絵のその所は、NaN にして使わない"""
    see, rows, holes = np.isfinite(S).all(-1), [], []
    for k in range(1, len(S) - 1):
        use, hit = see[k - 1] & see[k] & see[k + 1], np.zeros(S.shape[1:3], bool)
        if use.sum() < 400:
            continue
        far, slope, worn, calm = [], [], [], np.full(use.shape, SLID, np.float32)
        for c in range(S.shape[-1]):
            a, x, b = (np.where(use, S[j][..., c], 0) for j in (k - 1, k, k + 1))
            level, steep = cv2.GaussianBlur((a + x + b) / 3, (0, 0), 1.), NO.steep((a + b) / 2)
            z = []
            for d in (x - a, x - b):
                sigma, edge = NO.measure(d, level, steep, use, B0.least(now, now, x))
                z.append(cv2.GaussianBlur(d, (0, 0), 1.) / np.hypot(sigma * .45, edge * steep))          # .45：ならした後に残る雑音（となりとつながった雑音の分まで多めに）
            far.append((x - (a + b) / 2) / sigma)
            slope.append(np.stack(NO.slopes((a + b) / 2)) / sigma)
            worn.append(NO.worn(np.float32(a + b) / 2)[..., 0] / sigma)
            same = cv2.GaussianBlur(a - b, (0, 0), 1.)
            hit |= use & (z[0] * z[1] > 0) & (np.minimum(*np.abs(z)) > ONCE) & (np.abs(same) < .5 * np.minimum(*(np.abs(cv2.GaussianBlur(d, (0, 0), 1.)) for d in (x - a, x - b))))
        lab, _ = ndimage.label(hit, np.ones((3, 3)))
        far, slope, worn = np.stack(far, -1).astype(np.float32), list(np.stack(slope, -1).astype(np.float32)), np.stack(worn, -1)
        for j, s in enumerate(ndimage.find_objects(lab)):
            m = lab[s] == j + 1
            if m.sum() >= 5 and not SE.slip(lab == j + 1, far, slope, calm, worn, use):         # その絵だけ縁がずれた所は、使わないが、物とも言わない
                rows.append({"time": names[k], "at": [round((s[1].start + s[1].stop - 1) / 2, 1), round((s[0].start + s[0].stop - 1) / 2, 1)], "box": [s[1].start, s[0].start, s[1].stop - s[1].start, s[0].stop - s[0].start], "px": int(m.sum())})
        holes.append((k, cv2.dilate(hit.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0))
    for k, m in holes:
        S[k][m] = np.nan
    return rows


def _two(S, ends, way: Shape, now: Picture, shake=None):
    """全部の絵を、時間の形に合わせて二枚にまとめる"""
    w = way.weight
    see = np.isfinite(S[..., 0])
    out = []
    for side in (np.maximum(-w, 0), np.maximum(w, 0)):
        have = np.tensordot(side, see, 1)
        v = np.tensordot(side, np.nan_to_num(S), 1) / np.maximum(have, 1e-9)[..., None]
        on = ends[side > 0]
        edge = np.where((on > 0).all(0), 1, np.where((on < 0).all(0), -1, 0)).astype(np.int8)
        out.append((v.astype(np.float32), have < .5, edge if v.shape[2] > 1 else edge[..., 0]))
    pics = [Picture(v if v.shape[2] > 1 else v[..., 0], unit=now.unit, spacing=now.spacing, missing=m if m.any() else None, colours=now.colours if v.shape[2] in (1, 3) else "色", inverted=now.inverted,
                    limits=now.limits, name=now.name, notes=[], edges=e) for v, m, e in out]
    before, after = (float((np.maximum(q, 0) ** 2).sum()) for q in (-w, w))
    pics[0].count = after / before                            # 後の側の雑音の、前の側の何倍か（明るさを合わせる計算が使う）
    if shake is not None:
        pics[0].spread = shake * np.float32(np.sqrt((w ** 2).sum()))
    return pics


def _shake(S, ways) -> np.ndarray:
    """画素ごとの、どの時間の形でも説明できない揺れ（1 枚あたりの標準偏差）

    一つの形だけで引くと、広がる物の縁（画素ごとに変わった日が違う）まで「毎回揺れる所」に見え、変化を自分で隠す"""
    def least(x, see):
        n = see.sum(0)
        x = np.where(see, x - np.where(see, x, 0).sum(0) / np.maximum(n, 1), 0)
        whole, best = (x ** 2).sum(0), 0.
        for way in ways:
            W = np.where(see, way.weight.reshape(-1, *[1] * (x.ndim - 1)), 0)
            W = np.where(see, W - W.sum(0) / np.maximum(n, 1), 0)
            best = np.maximum(best, (W * x).sum(0) ** 2 / np.maximum((W ** 2).sum(0), 1e-12))
        return np.where(n > 3, np.maximum(whole - best, 0), 0)
    flat = np.random.default_rng(0).normal(0, 1, (len(S), 20000))      # いちばん合う形を選ぶ分、揺れは小さく出る。その割合を、ただの雑音で測って戻す
    usual = float(least(flat, np.ones(flat.shape, bool)).mean())
    see = np.isfinite(S).all(-1)
    return np.dstack([np.sqrt(least(np.nan_to_num(S[..., c]), see) / usual) for c in range(S.shape[-1])]).astype(np.float32)


def _together(got, ways, shape) -> dict:
    """時間の形ごとの答えを、一つにまとめる。同じ所を二度言わず、いちばん確かな形の答えを採る"""
    lead = max(range(len(got)), key=lambda k: max((c["strength"] for c in got[k]["changes"]), default=0.))
    out = {k: v for k, v in got[lead].items() if k not in ("changes", "maybe", "_", "eased")}
    marks, diff = np.zeros(shape, np.int32), got[lead]["_"]["diff"].copy()
    all_, lists = [(c, k, key) for k, g in enumerate(got) for key in ("changes", "maybe") for c in g[key]], {"changes": [], "maybe": []}
    taken, renamed = np.zeros(shape, bool), {}
    for c, k, key in sorted(all_, key=lambda a: (a[2] == "maybe", -a[0]["strength"])):
        m = got[k]["_"]["marks"] == c["no"]
        if not m.any() or (m & taken).any():
            continue
        no = len(lists["changes"]) + len(lists["maybe"]) + 1
        renamed[k, c["no"]] = no
        lists[key].append({**c, "no": no, "_way": k})
        marks[m], diff[m] = no, got[k]["_"]["diff"][m]
        taken |= cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for c in lists["changes"]:
        for key in ("to", "came_from"):
            if key in c:
                c[key] = renamed.get((c["_way"], c[key]))
        if None in (c.get("to", 0), c.get("came_from", 0)):    # 相手が、別の形の答えに入った
            for key in ("to", "came_from", "move"):
                c.pop(key, None)
            c["kind"] = "変わった"
    for c in lists["changes"] + lists["maybe"]:
        c["way"] = ways[c.pop("_way")]
    every = lambda key: np.any([g["_"][key] for g in got], 0)                      # noqa: E731
    why = np.max([g["_"]["why"] for g in got], 0)             # どれか一枚と比べて違ったのに、まとめた答えに残らなかった所も、黙って消さない
    keep = {"see": np.all([g["_"]["see"] for g in got], 0), "blind": every("blind"), "usual": every("usual") & (marks == 0), "eased": np.zeros(shape, bool), "bend": None, "diff": diff,
            "marks": marks, "numbers": np.where(np.isin(marks, [c["no"] for c in lists["changes"]]), marks, 0), "leave": got[lead]["_"]["leave"],
            "why": np.where(marks > 0, 0, np.where((why == 0) & every("marks"), CA.LEFT, why)).astype(np.uint8), "picked": np.max([g["_"]["picked"] for g in got], 0), "dull": got[lead]["_"]["dull"]}
    return {**out, **lists, "eased": [], "verdict": "違う所がある" if lists["changes"] else "違いは見つからない", "notes": list(dict.fromkeys(s for g in got for s in g["notes"])), "small": max(g["small"] for g in got),
            "more": any(g["more"] for g in got), "_": keep}


def _follow(rows, marks, S, t, ways, names) -> None:
    """違う所ごとに、日ごとの「まわりとの差」と ±、いちばん合う時間の形、進む速さ"""
    h, w = marks.shape
    if not rows:
        return
    rng = np.random.default_rng(0)
    busy = cv2.dilate((marks > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    calm = np.isfinite(S[..., 0]).all(0) & ~busy
    middle = np.nanmean(S, 0) if len(S) > 1 else S[0]
    for r in rows:
        way = r.pop("way")
        m = marks == r["no"]
        d = np.atleast_1d(np.float64(r["difference"]))
        u = np.float32(d / (np.linalg.norm(d) + 1e-30))
        x, y, bw, bh = r["box"]
        big = np.s_[max(0, y - 8):y + bh + 8, max(0, x - 8):x + bw + 8]
        inside = m[big].astype(np.uint8)
        ring = (cv2.dilate(inside, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(inside, np.ones((7, 7), np.uint8)) > 0) & ~((marks[big] > 0) & (inside == 0))
        spots = [np.stack(np.nonzero(q), 1) + (big[0].start, big[1].start) for q in (inside > 0, ring)]
        spots = [q[rng.permutation(len(q))[:500]] for q in spots]
        read = lambda V, s: V[s[..., 0], s[..., 1]] @ u                                               # noqa: E731
        level = np.float64([[np.nanmean(q) if np.isfinite(q).mean() > .5 else np.nan for q in (read(v, s) for s in spots if len(s))] for v in S])
        q = level[:, 0] - (level[:, 1] if level.shape[1] > 1 else 0)
        # ±：同じ形の窓を、何も変わっていない所に置いて、どれだけばらつくか
        at = np.stack(np.nonzero(calm), 1)
        at = at[rng.integers(0, len(at), TRIES * 3)] - np.round(spots[0].mean(0)).astype(int) if len(at) else at
        ok = [k for k in at if all(((s + k) >= 0).all() and ((s + k) < (h, w)).all() and calm[tuple((s + k).T)].mean() > .95 for s in spots)][:TRIES]
        if len(ok) < 20:
            continue
        ok = np.stack(ok)[:, None]
        err = []
        for v in S:
            e = v - middle
            far = np.nanmean(read(e, spots[0] + ok), 1) - (np.nanmean(read(e, spots[1] + ok), 1) if len(spots[1]) else 0)
            err.append(1.4826 * float(np.nanmedian(np.abs(far - np.nanmedian(far)))) * np.sqrt(len(S) / (len(S) - 1)))
        err = np.maximum(np.float64(err), 1e-9)
        r["course"] = [[None, None] if not np.isfinite(a) else [_round(a, b), _round(b, b)] for a, b in zip(q, err)]
        r["when"] = _when(q, err, t, ways, names, way)
        grown = _grown(S, u, m, r, ok, calm, middle, rng)
        if grown:
            q, err = grown
            r["area"] = [[None, None] if not np.isfinite(a) else [_round(a, b), _round(b, b)] for a, b in zip(q, err)]
            r["area_when"] = _when(q, err, t, ways, names, way)


def _grown(S, u, m, r, ok, calm, middle, rng):
    """前からある物が広がった（縮んだ）時の、日ごとの広さ（画素、画素より細かく）。境の画素は、値の割合の分だけ数える。(広さ, ±) か None"""
    h, w = m.shape
    x, y, bw, bh = r["box"]
    far = max(bw, bh) + 10
    big = np.s_[max(0, y - far):y + bh + far, max(0, x - far):x + bw + far]
    V = np.stack([v[big] @ u for v in S])
    if not np.isfinite(V).mean() > .9:
        return None
    V, on = np.where(np.isfinite(V), V, np.nanmedian(V)), m[big]
    ground = np.median(V[:, cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0], 1)
    V = V - ground[:, None, None]
    late, early = (cv2.GaussianBlur(np.float32(q), (0, 0), .8) for q in (V[len(V) // 2:].mean(0), V[:max(1, len(V) // 2)].mean(0)))
    whole = late if median(late[on]) > median(early[on]) or abs(median(late[on])) > abs(median(early[on])) else early
    level = float(median(whole[on]))
    if level == 0:
        return None
    lab, _ = ndimage.label(whole / level > .5)
    ids = np.unique(lab[on])
    thing = ndimage.binary_fill_holes(np.isin(lab, ids[ids > 0]))
    if thing.sum() < 12 or thing[0].any() or thing[-1].any() or thing[:, 0].any() or thing[:, -1].any():
        return None
    deep = cv2.distanceTransform(thing.astype(np.uint8), cv2.DIST_L2, 5)
    core = deep >= max(1.5, .75 * deep.max())
    if core.sum() < 5:
        return None
    around = cv2.dilate(thing.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rim = (cv2.dilate(around.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~around
    yy, xx = np.mgrid[:V.shape[1], :V.shape[2]] / max(V.shape[1:])
    flat = np.stack([xx, yy, np.ones_like(xx)], -1)           # 物の下の地：すぐ外側の輪に、傾いた平らな面を当てはめて引く
    fit = np.linalg.lstsq(flat[rim], V[:, rim].T, rcond=None)[0]
    V = V - np.moveaxis(flat @ fit, -1, 0)
    if np.std(V[:, rim].mean(0)) > UNEVEN * abs(level):       # 地がでこぼこで、どこまでが物か言えない
        return None
    inner = V[:, core].mean(1)
    level = float(median(inner))                           # 真ん中の濃さ。どの日も同じくらいなら「広がった」、そうでなければ濃さの変化
    spots, core_at = (np.stack(np.nonzero(q), 1) for q in (around, core))
    base = spots.mean(0).round().astype(int)
    line = np.zeros(len(S)), np.zeros(len(S))
    at = np.stack(np.nonzero(calm), 1)
    at = at[rng.integers(0, len(at), TRIES * 4)]
    good = [k for k in at if (k + spots.min(0) - base >= 0).all() and (k + spots.max(0) - base < (h, w)).all() and calm[tuple((spots - base + k).T)].mean() > .95][:TRIES]
    if len(good) < 20:
        return None
    good = np.stack(good)[:, None]
    for n, v in enumerate(S):
        e = v - middle
        for q, s, how in zip(line, (spots, core_at), (np.nansum, np.nanmean)):
            z = how(e[(s - base + good)[..., 0], (s - base + good)[..., 1]] @ u, 1)
            q[n] = 1.4826 * float(median(np.abs(z - median(z)))) * np.sqrt(len(S) / (len(S) - 1))
    if abs(level) < 5 * median(line[1]) or (np.abs(inner / level - 1) > np.maximum(.2, 3 * line[1] / abs(level))).any():
        return None
    area = V[:, around].sum(1) / level
    sharp = float(median(line[1])) / abs(level) / np.sqrt(len(S))
    err = np.hypot(line[0] / abs(level), sharp * np.abs(area))
    return area, np.maximum(err, 1e-9)


def _round(v, e):
    return round(float(v), int(np.clip(1 - np.floor(np.log10(max(e, 1e-12))), 0, 8)))


def _when(q, err, t, ways, names, way) -> dict:
    ok = np.isfinite(q)
    fits = []
    for s in ways:
        X = np.stack([np.ones(len(q)), np.arange(len(q)) >= s.since if s.name != "少しずつ" else (t - t[0]) / (t[-1] - t[0])], 1)[ok] / err[ok, None]
        if ok.sum() < 2 or np.linalg.matrix_rank(X) < 2:
            fits.append((np.inf, 0., np.inf))
            continue
        C = np.linalg.inv(X.T @ X)
        b = C @ X.T @ (q[ok] / err[ok])
        bad = float(((q[ok] / err[ok] - X @ b) ** 2).sum())
        fits.append((bad, float(b[1]), float(np.sqrt(C[1, 1] * max(1., bad / max(ok.sum() - 2, 1))))))
    bad = np.float64([f[0] for f in fits])
    best = int(bad.argmin()) if np.isfinite(bad).any() else ways.index(way)
    near = [k for k in range(len(ways)) if bad[k] < bad[best] + SPLIT]
    steps = sorted(ways[k].since for k in near if ways[k].name != "少しずつ")
    out = {"shape": ways[best].name, "since": names[ways[best].since] if ways[best].name != "少しずつ" else None, "steps": [names[k] for k in steps], "gradual": any(ways[k].name == "少しずつ" for k in near), "sure": len(near) == 1}
    slow = next((k for k in range(len(ways)) if ways[k].name == "少しずつ"), None)
    if slow is not None and out["gradual"]:
        long = float(t[-1] - t[0])
        out["speed"] = [_round(fits[slow][1] / long, fits[slow][2] / long), _round(fits[slow][2] / long, fits[slow][2] / long)]
    return out
