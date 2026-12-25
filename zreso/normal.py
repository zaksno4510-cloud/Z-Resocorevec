"""正常の台帳：同じ物を同じ撮り方で撮った何枚かから、場所の番号ごとに「ふだんの値」と「ふだんの揺れ」を覚える。

一枚を基準にすると、その一枚の雑音とその日の姿勢まで基準になる。何枚かの平均なら雑音が減り、
呼吸や置き方で毎回揺れる所（輪郭など）は「揺れる所」と分かるので、そこだけ甘く、動かない所はきびしく見られる。

覚えるのは、場所ごとの 平均・揺れ・枚数 だけ。となりとの関係や、境までの距離は、要る時に計算で出す。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL, base as B0, closer as CL, ends as EN, focus as FO, light as LI, tilt as TL
from .compare import CompareError, Rules, _for_bend
from .read import Picture, ReadError
from .say import phrase
from .work import each, median

ODD = 6.                     # ほかの正常の揺れの何倍外れたら、その絵のその所は使わないか
FEW = 5                      # これより少ないと、場所ごとの揺れは当てにしにくい
LIVELY = 2.5                 # 良品どうしの違いが、台の何倍より大きければ、台ではなく、動く部品とみなすか
ALIKE = 1.5                  # 平均に残った細かい模様が、雑音だけの時の何倍より強ければ、その模様は物の側の物（どの良品にもある）とみなすか


def onto(v, m, aim, off, one: Picture, goal: Picture, rules: Rules, net: bool = False) -> tuple[np.ndarray, AL.Laid, float] | None:
    """v（見えない所 m）を、aim（見えない所 off）の場所と明るさへ。(値, 重ね方, 照明のむらとみなして引いた分 %)。見えない所は NaN。位置を合わせられなければ None。
    net は、同じ設計の良品どうしの時：照明のゆるいむらを、網でも合わせる（白黒の絵だけ。色の写真では、部品に広く付いた汚れや焼けまで吸い取る）"""
    laid = AL.align(v, aim, m, off, loose=rules.loose, vague=EN.vague(one, goal, rules))
    if rules.tilt:
        laid = TL.tilt(v, aim, m, off, laid)
    if laid.how == "確かめられない":
        return None
    if rules.bend:
        laid = AL.bend(v, _for_bend(v, aim, m, off, laid, one, goal, rules), m, off, laid, rules.loose)
    m0 = m
    v, m = AL.lay(v, m, laid, aim.shape[:2])
    v = v if v.ndim == 3 else v[..., None]
    see, lost, uneven = ~(m | off), EN.blown(one, goal, laid, m0, aim.shape[:2]), 0.
    if rules.light == "fit" and see.sum() >= 400:
        v, told = zip(*[LI.match(np.where(m, 0, v[..., c]), np.where(off, 0, aim[..., c]), q if (q := see & ~lost[..., c]).sum() >= 400 else see, net=net and aim.shape[2] == 1) for c in range(aim.shape[2])])
        v, uneven = np.dstack(v), max(t["uneven"] for t in told)
        v = np.where(lost & see[..., None], aim, v)           # どちらも振り切れた所は、明るさを合わせた後も、同じ「分からない」のまま
    return np.where(m[..., None], np.nan, v).astype(np.float32), laid, uneven


def build(pictures: list[Picture], light: str = "fit", bend: bool = True, tilt: bool = True, people: bool = False, thing: bool = False) -> Picture:
    """戻り値は、compare の基準にそのまま渡せる絵。spread に揺れ、count に枚数が入る。

    people は、同じ物の撮り直しでなく、別の人たち（形が一つずつ違う物）の時。形のなだらかな違いを大きく直し、真ん中の形へ重ね直す（1 枚目の人の形に寄らないように）。
    左右がそろった絵なら、一人ずつの左右差も覚える（左右の比較 mirror で使う）。
    thing は、物の上だけを見る時。物の外（台や布）は「比べていない所」になる"""
    rules = Rules(light=light, bend=bend, tilt=tilt and not people, loose=people)
    if len(pictures) < 2:
        raise CompareError("正常データには、2 枚以上要ります（5 枚以上がおすすめ）")
    if people and len(pictures) < 3:
        raise CompareError("別の人たちの正常データには、3 人以上要ります（8 人以上がおすすめ）")
    raw = [B0.prepare(p) for p in pictures]
    if len({v.shape for v, _ in raw}) > 1:
        raise CompareError("正常の画像の大きさか、色の持ち方がそろっていません")
    if len({p.ratio for p in pictures}) > 1:
        raise CompareError("正常の画像の、縮め方がそろっていません")
    if len({p.unit for p in pictures if p.unit}) > 1:
        raise CompareError("正常の画像の、値の単位がそろっていません")
    if any(p.colours == "色と透け" for p in pictures):
        raise CompareError("透けのある画像は、正常データにまだ使えません")
    shape, notes = raw[0][0].shape, []
    aim, off = raw[0]
    stack, ends, uneven = [], [np.atleast_3d(pictures[0].ends)], []
    stack.append(np.where(off[..., None], np.nan, aim).astype(np.float32))
    for k, got in enumerate(each(lambda k: onto(*raw[k], aim, off, pictures[k], pictures[0], rules, not people), range(1, len(raw)), off.size), 1):                  # 1 枚目の場所へ重ねる
        if got is None:
            raise CompareError(phrase("正常の {0} 枚目（{1}）は、ほかの画像と位置を合わせられません", k + 1, pictures[k].name))
        stack.append(got[0])
        uneven.append(got[2])
        ends.append(_ends_on(pictures[k], got[1], raw[k][1], off.shape))
    stack = np.stack(stack)
    aim, spread, count, odd = _sum_up(stack, ends)
    laids = None
    if people:
        whole = Picture((aim if shape[2] > 1 else aim[..., 0]).astype(np.float32), unit=pictures[0].unit, edges=_share(ends))
        again = each(lambda k: onto(*raw[k], aim, count < max(2, len(raw) // 2), pictures[k], whole, rules), range(len(raw)), off.size)
        if all(g is not None for g in again):
            stack, laids = np.stack([g[0] for g in again]), [g[1] for g in again]
            ends = [_ends_on(p, l, m, off.shape) for p, l, (_, m) in zip(pictures, laids, raw)]
            aim, spread, count, odd = _sum_up(stack, ends)
    off = count < max(2, len(raw) // 2)
    if thing:
        ground = _ground(stack, aim, count)
        if ground is None:
            notes.append("どの画像にも共通の模様が見つからず、物と台を見分けられない。画像の全体を比べる")
        else:
            off |= ground
            notes.append(phrase("物の外（良品どうしで模様がそろわず、画像の縁につながる所。台や布）とみなした、画像の {0:.0%} は比べない", ground.mean()))
    aim = np.where(off[..., None], 0, aim)
    for k, o in enumerate([] if people else odd):             # 別の人たちは、形が一人ずつ違う。違う所がある事は、知らせにならない
        lab, n = ndimage.label(ndimage.binary_opening(o))
        big = [s for s, c in zip(ndimage.find_objects(lab), np.bincount(lab.ravel())[1:]) if c >= 9]
        if big:
            s = big[0]
            notes.append(phrase("正常の {0} 枚目（{1}）に、ほかと違う所が {2} か所（一つは ({3}, {4}) あたり）。傷のある画像が混ざっていないか見てください。そこは使っていません", k + 1, pictures[k].name, len(big), (s[1].start + s[1].stop) // 2, (s[0].start + s[0].stop) // 2))
    if len(raw) < FEW:
        notes.append(phrase("正常が {0} 枚と少ないので、場所ごとの揺れはまだ粗い", len(raw)))
    first = pictures[0]
    out = Picture((aim if shape[2] > 1 else aim[..., 0]).astype(np.float32), unit=next((p.unit for p in pictures if p.unit), None), spacing=first.spacing, missing=off if off.any() else None,
                  colours=first.colours, inverted=first.inverted, name=phrase("正常 {0} 枚", len(raw)), notes=notes, edges=_share(ends))
    out.spread, out.count = np.where(off[..., None], 0, spread).astype(np.float32), len(raw)
    out.goods = np.nan_to_num(stack - aim, nan=0.).astype(np.float32) * (len(raw) / (len(raw) - 1))        # 自分も真ん中に入っている分、外れは小さく出る。その分を戻す
    out.goods[:, off] = 0
    out.loose = people
    out.uneven = None if people or light != "fit" else np.float32(uneven)
    if not people:
        clear = ~off & (cv2.dilate(np.uint8((np.abs(np.stack(ends)) > .02).any((0, -1))), np.ones((9, 9), np.uint8)) == 0)                # 振り切れた縁は、ぼけの手がかりにならない
        sharp = [q[0] for q in each(lambda v: FO.read(aim, np.where(np.isfinite(v), v, aim), clear & np.isfinite(v).all(-1)), stack, off.size) if q]
        out.sharp = float(median(sharp)) if len(sharp) > len(raw) / 2 else 0.
    out.ratio = first.ratio
    if first.ratio != 1 and not people and len(raw) >= CL.FEW and all(p.whole is not None for p in pictures):
        CL.learn(out, np.where(off[..., None], 0, aim).astype(np.float32), off, [(v, m, p.whole) for (v, m), p in zip(raw, pictures)], first.ratio)
    if people and not (laids and laids[0].strip):             # 帯（溶接など）には、左右が無い
        from .mirror import learn                             # 左右の比較は、この台帳を使う側なので、ここで読む
        learn(out, pictures, laids)
    return out


def _ground(S, mean, count) -> np.ndarray | None:
    """物の外（台・布・糸くず）：良品どうしで細かい模様がそろわず、絵の縁につながる所。模様がそろっていなければ、平均には、一枚ずつの外れの 1/√枚数 しか残らない。
    物の中の、模様の無い所は、まわりを物に囲まれているので入らない。物と台を見分けられなければ None"""
    n, full = len(S), count == len(S)
    fine = lambda v: v - cv2.GaussianBlur(v, (0, 0), 3.).reshape(v.shape)                              # noqa: E731
    power = lambda v: cv2.GaussianBlur((fine(np.float32(v)) ** 2).sum(-1), (0, 0), 6.)                 # noqa: E731
    differ = np.mean([power(np.where(np.isfinite(q), q - mean, 0)) for q in S], 0) * n / (n - 1)
    alike = power(mean) > ALIKE ** 2 / n * differ
    if not alike.all():                                       # 置くたびに向きの変わる部品（足の付いたランプなど）は、模様はそろわないが、台よりずっと大きく違う
        alike |= differ > LIVELY ** 2 * median(differ[~alike])
    alike &= cv2.erode(np.uint8(full), np.ones((25, 25), np.uint8), borderValue=1) > 0
    alike = ndimage.binary_fill_holes(cv2.morphologyEx(np.uint8(alike), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0)
    lab, k = ndimage.label(alike)
    if not k:
        return None
    px = np.bincount(lab.ravel())
    px[0] = 0
    return ~np.isin(lab, np.flatnonzero(px >= .05 * px.max())) if .02 < px.max() / alike.size else None


def _ends_on(p: Picture, laid, m, shape) -> np.ndarray:
    """p の振り切れた所を、重ね先の場所で"""
    e = np.atleast_3d(p.ends)
    if not e.any():
        return np.zeros((*shape, e.shape[2]), np.float32)
    return np.atleast_3d(AL.lay(e.astype(np.float32), np.zeros(m.shape, bool), laid, shape, cv2.INTER_CUBIC)[0])


def _share(ends) -> np.ndarray:
    """何割の絵で振り切れているか（上の端は正、下の端は負）。一枚でも振り切れていれば、そこの平均は、本当の値より内側に寄っている"""
    out = np.mean(np.stack(ends), 0, dtype=np.float32)
    return out if out.shape[2] > 1 else out[..., 0]


def _sum_up(S: np.ndarray, ends):
    """場所ごとの (平均, 揺れ, 枚数, 絵ごとの外れた所)。ends：一枚ずつの、振り切れた所"""
    n = np.isfinite(S[..., 0]).sum(0)
    odd = np.zeros(S.shape[:3], bool)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                   # 一枚も無い場所
            if len(S) >= 4:                                   # 外れた値が混ざっても、真ん中の値は動かない
                mid = np.nanmedian(S, 0)
                near = 1.4826 * np.nanmedian(np.abs(S - mid), 0)
                near = np.maximum(np.maximum(cv2.GaussianBlur(np.nan_to_num(near), (0, 0), 2.).reshape(near.shape), np.nan_to_num(near)), 1e-6 * float(np.nanmax(np.abs(mid))) + 1e-12)
                odd = (np.abs(S - mid) > ODD * near).any(-1)
                lost = (np.abs(np.stack(ends)) > .02).any((0, -1))                       # 振り切れた絵が混じる所の揺れは、値が端に揃うので小さく見える。外れとは言えない
                odd[:, cv2.dilate(np.uint8(lost), np.ones((3, 3), np.uint8)) > 0] = False
                odd[:, 2 * odd.sum(0) >= n] = False                                      # 半分より多くが外れる事は無い。みな外すと、そこの平均が無くなる
                S = np.where(odd[..., None], np.nan, S)
            mean, sd = np.nanmean(S, 0), np.nanstd(S, 0, ddof=1)
    return np.nan_to_num(mean), np.nan_to_num(sd), n, odd


def _pack(v) -> tuple:
    """(16 bit に詰めた物, いちばん大きい値)"""
    if v is None:
        return np.zeros(0, np.int16), 0.
    most = float(np.abs(v).max())
    return np.int16(np.rint(v * (32000 / (most + 1e-30)))), most


def _open(z, name, most) -> np.ndarray | None:
    return z[name].astype(np.float32) * (float(z[most]) / 32000) if name in z.files and z[name].size else None      # 前の版で作った台帳には、無い


def save(p: Picture, path) -> None:
    (goods, most), (gaps, most_gap) = _pack(p.goods), _pack(p.gaps)
    with open(path, "wb") as f:
        np.savez_compressed(f, kind="zreso-normal-1", goods=goods, most=most, gaps=gaps, most_gap=most_gap, loose=p.loose, sharp=np.float64(p.sharp), uneven=np.zeros(0, np.float32) if p.uneven is None else p.uneven, mean=p.stored, spread=p.spread, count=p.count, ends=p.ends.astype(np.float16), missing=np.zeros(p.stored.shape[:2], bool) if p.missing is None else p.missing,
                            spacing=np.float64(p.spacing or ()), unit=p.unit or "", colours=p.colours, inverted=p.inverted, notes=np.array(p.notes, str), ratio=p.ratio,
                            **({} if p.fine is None else {"fine": p.fine, "fine_gone": p.fine_gone, "fine_most": p.fine_most}))


def load(path) -> Picture:
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["kind"]) != "zreso-normal-1":
                raise KeyError
            miss = z["missing"]
            p = Picture(z["mean"], unit=str(z["unit"]) or None, spacing=tuple(z["spacing"].tolist()) or None, missing=miss if miss.any() else None, colours=str(z["colours"]),
                        inverted=bool(z["inverted"]), name=path.name, notes=[str(n) for n in z["notes"]])
            p.spread, p.count = z["spread"], int(z["count"])
            p.loose = "loose" in z.files and bool(z["loose"])
            p.goods, p.gaps = _open(z, "goods", "most"), _open(z, "gaps", "most_gap")
            p.sharp = float(z["sharp"]) if "sharp" in z.files else 0.
            p.uneven = z["uneven"] if "uneven" in z.files and z["uneven"].size else None
            p.edges = z["ends"].astype(np.float32) if "ends" in z.files else None
            p.ratio = float(z["ratio"]) if "ratio" in z.files else 1.
            if "fine" in z.files:
                p.fine, p.fine_gone, p.fine_most = z["fine"], z["fine_gone"], z["fine_most"]
            return p
    except (FileNotFoundError, MemoryError):
        raise
    except Exception as error:                                # noqa: BLE001  壊れた所によって、いろいろな失敗になる
        raise ReadError(phrase("{0}：正常データとして読めません", path.name)) from error


def unrest(mean: np.ndarray, spread: np.ndarray, use: np.ndarray) -> np.ndarray:
    """その場所が、同じ明るさのほかの場所より、どれだけ余分に揺れるか（値の単位）。1 色分。"""
    v = cv2.GaussianBlur(spread.astype(np.float32) ** 2, (0, 0), 1.5)              # 枚数が少ないので、近くの画素と合わせて測る
    m = cv2.GaussianBlur(mean.astype(np.float32), (0, 0), 1.)
    at = np.flatnonzero(use)
    edges = np.unique(np.quantile(m.ravel()[at], np.linspace(0, 1, 25)))
    if len(edges) < 3:
        usual = np.full(m.shape, median(v.ravel()[at]))
    else:
        k = np.clip(np.searchsorted(edges, m.ravel()[at], "right") - 1, 0, len(edges) - 2)
        mids = .5 * (edges[1:] + edges[:-1])
        usual = np.interp(m, mids, ndimage.median(v.ravel()[at], k, np.arange(len(mids))))
    return np.sqrt(np.maximum(v - 1.3 * usual, 0)).astype(np.float32)
