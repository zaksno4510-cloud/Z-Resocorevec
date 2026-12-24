"""基準の絵と調べる絵の、違う所を見つけて測る。物差しは、決まった数でなく、その絵の雑音。

  合わせる   基準の方だけを動かす（align）。全体の明るさの違いも当てはめ、合わせた分を必ず答えに書く（変化を黙って消さないため）
  雑音      差のばらつきを、明るさごとに測る（明るい所ほどざらつく絵もある）。急な縁には、重ね残りの分を足す
  見つける   丸い窓 5 段と、細長い窓 16 方向 2 長さで、弱く広い差も細い差も集める。いちばん確かな所から一つずつ取り出し、
            その分を差し引いてから次を探す（強い傷のすそを、別の傷と数えないため）
  しきい値   「傷の無い絵 1 枚あたり、偶然の知らせを何回まで許すか」から決める。値の単位にも分野にも関係しない
  言う事    違う所のほかに、比べていない所・振り切れて見えない所・この絵で見つけられる一番弱い差
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage

from . import align as AL, base as B0, cause as CA, closer as CL, ends as EN, focus as FO, goods as GO, habit as HB, light as LI, noise as NO, palette as PL, parts as PA, places as PC, rarity as RA, seek as SE, size as Z0, tilt as TL, trait as TR, waver as WV, windows as WI
from .base import CompareError, Rules
from .read import Picture, shrink
from .say import phrase
from .work import each

MANY = .05                               # 見える所のこれだけ以上が違えば、位置の間違いも疑う
TWO = .8                                # 画素のこれだけ以上が白か黒の端にある絵は、2 値の絵とみなす
FAINT = .1                              # 2 値の絵で、白と黒の差の何割より小さい差を、雑音とみなすか
LEFT = (.05, .15)                        # 直したずれのうち、直し残りとみなす分（px, 直した量に対する割合）
LITTLE = .7                              # 重なりがこれより少ない時も
WIDE = .35                               # 見える所のこれだけ以上が違えば、同じ物の前後とは言わない
UNEVEN = 1.5                             # 広くゆるい濃さの違いが、良品どうしの一番大きい物の何倍なら、書いて知らせるか
APART = 4.               # px：別の物どうし（人と人・右と左）で、なだらかなずれを直した後にも残る、縁の場所の違い
DOUBT = .6                               # 重ねた後の形の似かたが、これより低ければ、向きを疑って、全部の向きから探し直す


def compare(ref: Picture, test: Picture, rules: Rules | None = None, leave: np.ndarray | None = None, laid: AL.Laid | None = None, goods: np.ndarray | None = None) -> dict:
    """基準の絵 ref と、調べる絵 test の、違う所。leave は比べない範囲（調べる絵と同じ大きさの真偽）。laid は、もう分かっている重ね方（あれば、位置を探さない）。
    goods は、良品どうし（正常どうし）の違い（枚, 高さ, 幅, 色）で、調べる絵の場所と明るさに直した物。台帳（normal）が基準の時は、台帳が持っている"""
    rules = rules or Rules()
    if ref.loose and not rules.loose:
        rules = replace(rules, loose=True, tilt=False)        # 人ごとに形の違う台帳
    if ref.fine is not None and test.whole is None and test.ratio == 1:          # 縮めて作った台帳：今の絵も同じだけ縮めて比べ、怪しい所だけ元の大きさで見る
        test = shrink(test, ref.ratio)
        leave = leave if leave is None else cv2.resize(np.float32(leave), test.stored.shape[1::-1], interpolation=cv2.INTER_AREA) > .01
    got = _compare(ref, test, rules, leave, False, laid, goods)
    if rules.turned and laid is None and not rules.loose and got.get("place", {}).get("agree", 1.) < DOUBT and not got.get("place_matters"):
        got = _turned(ref, test, rules, leave, goods, got)
    whole = 1. if ref.missing is None else 1 - float(ref.missing.mean())          # 台を見ない台帳などで、初めから見えない分は、重なりの少なさに数えない
    if rules.turned and (got.get("place_matters") or got.get("differs", 0) > MANY or got.get("seen", 1) < LITTLE * whole):
        # 違う所が多過ぎる時・重なりが少ない時は、位置の間違いを疑う。大きく回した答えの方が、はっきりよく合えばそちら
        again = _compare(ref, test, rules, leave, True, None, goods)
        a, b = (g.get("place", {}).get("agree", -1.) for g in (got, again))
        if again["verdict"] != "比べられない" and 1 - b < .5 * (1 - a):
            got = again
    turn = got.get("place", {}).get("turn", 0.)
    if abs(turn) > AL.NEAR:
        got["notes"].append(phrase("絵が大きく回っていた（{0:g} 度）ので、回して合わせた", turn))
    got.pop("place_matters", None)
    return got


def _turned(ref, test, rules, leave, goods, got) -> dict:
    """形の似かたが弱いまま重なっている時：逆さ・横向きなど、全部の向きから探し直す。似た部品が並ぶ物は、逆さでも半端に合ってしまう。
    はっきりよく合う向きがあった時だけ、そちらで比べ直す"""
    (a, ma), (b, mb) = B0.prepare(ref), B0.prepare(test)
    laid = AL.align(a, b, ma, mb if leave is None else mb | np.asarray(leave, bool), True, False, EN.vague(ref, test, rules))
    if laid.how != "重ねた" or 1 - laid.agree >= .5 * (1 - got["place"]["agree"]):
        return got
    again = _compare(ref, test, rules, leave, True, None, goods)
    return got if again["verdict"] == "比べられない" else again


def _for_bend(a, b, ma, mb, laid, ref, test, rules):
    """なだらかなずれを見るための b。照明のむらと、雑音のくせを引いた絵。どちらも、縁の無い所を何 px も曲げて見せるため"""
    A, gone = AL.lay(a, ma, laid, mb.shape)
    use = ~(gone | mb)
    if use.sum() < 400:
        return b
    A, out, lost, whole = A.reshape(b.shape), b.copy(), EN.blown(ref, test, laid, ma, mb.shape), use

    def one(c):
        use = whole & ~lost[..., c] if (whole & ~lost[..., c]).sum() >= 400 else whole
        A0, b0 = np.where(gone, np.median(A[..., c][use]), A[..., c]), np.where(mb, 0, b[..., c])
        fit, light = LI.match(A0, b0, use, ref.count, B0.least(ref, test, A0), net=not rules.loose and a.shape[2] == 1) if rules.light == "fit" else (A0, None)
        r = np.where(use, b0 - fit, 0)
        sigma, _ = NO.measure(r, cv2.GaussianBlur((fit + np.where(use, b0, fit)) / 2, (0, 0), 1.), NO.steep(fit), use, B0.least(ref, test, fit))
        habit = HB.find(r / sigma, use, 5.5, fit / sigma)
        r = r - habit.lines * sigma if habit else r
        if light and light["times"] > .05:
            out[..., c] = np.where(use, A0 + r / light["times"], b[..., c])
        elif habit:
            out[..., c] = np.where(use, fit + r, b[..., c])
        if use is not whole:                                  # どちらも振り切れた所には、ずれの手がかりが無い。違いは無い事にする
            out[..., c] = np.where(whole & ~use, A0, out[..., c])
    each(one, range(b.shape[2]))                              # 色ごとに別の場所へ書くので、並べてよい
    return out


def _lay(a, ma, b, mb, ref, test, rules, leave, far, laid, base):
    """重ねて、細かさをそろえる：(重ね方, なだらかなずれを直す前の重ね方, 基準の絵, 調べる絵, 基準の無い所, 見える所, 細かさをそろえる前の二枚)"""
    given = laid is not None
    laid = laid or AL.align(a, b, ma, mb | leave, far, rules.loose, EN.vague(ref, test, rules))
    if laid.how == "動かさない":
        base["notes"].append("同じ形がくり返す絵で、位置が一つに決まらない。動かさなくても一か所を除いて合うので、動かさずに比べた")
    if rules.tilt and not given and laid.how != "動かさない":
        laid = TL.tilt(a, b, ma, mb | leave, laid)
    stiff = laid
    if rules.bend:
        laid = AL.bend(a, _for_bend(a, b, ma, mb | leave, laid, ref, test, rules), ma, mb | leave, laid, rules.loose)
    A, gone = AL.lay(a, ma, laid, mb.shape)
    A = A if A.ndim == 3 else A[..., None]
    see, keen = ~(gone | mb | leave), None                    # keen：ぼけをそろえる前の二枚
    if rules.focus and see.sum() >= 400 and not (rules.loose and ref.count <= 1) and (laid.M.shape != (2, 3) or laid.bend is not None or not np.array_equal(laid.M, np.eye(2, 3))):
        clear = see                                           # 振り切れた縁は、頭が平らに切れて、ぼけた縁や、くっきりした縁に見える
        if rules.clip:
            lost = EN.solid((np.abs(EN.both(ref, test, laid, ma, mb.shape)[0]) > .02) | (np.atleast_3d(test.ends) != 0)).any(-1)
            clear = see & (cv2.dilate(lost.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        s0, s1 = FO.differ(A, b, clear, ref.sharp)
        s1 = 0. if rules.loose and ref.count > 1 else s1      # 別の物どうしの平均は、形の違いの分だけ必ずぼやける。今の絵が細かいのは、撮り方の違いではない
        if max(s0, s1) > 0:
            keen, A, b = (A, b), (FO.soften(A, gone, s0) if s0 else A), (FO.soften(b, mb, s1) if s1 else b)
            base["focus"] = {"was_px": round(s0, 2), "now_px": round(s1, 2)}
    return laid, stiff, A, b, gone, see, keen


def _blind(b, mb, ma, ref, test, laid, see, rules, base):
    """振り切れて、本当の値がどちらも分からない所：(その所, 2 値の絵で数えない差, 振り切れた所の図)"""
    blind, coarse, ends = np.zeros(mb.shape, bool), 0., None
    if rules.clip:
        if all((e != 0).all(-1).mean() > TWO and min((e > 0).mean(), (e < 0).mean()) > .01 for e in (np.atleast_3d(p.ends) for p in (ref, test))):
            base["notes"].append("白と黒だけの絵（2 値）。振り切れではなく、そういう値の絵として比べた。濃さの弱い違いは、絵になる前に消えていて分からない")
            coarse = FAINT * float(np.ptp(b[see]))            # 縁のまわりの、圧縮やぼけによるちらつきを、違いと言わない
        else:                                                 # 分からないのは、二枚とも同じ端に振り切れた所だけ。白が黒に変わった所は、一番大きい変化
            ends = EN.both(ref, test, laid, ma, mb.shape)
            same = ((ends[0] > .5) & (ends[1] > 0)) | ((ends[0] < -.5) & (ends[1] < 0))
            blind = same.all(-1) & see
            base["clipped"] = round(float((same.any(-1) & see)[see].mean()), 4)
    return blind, coarse, ends


def _differ(a, A, b, ma, mb, gone, see, use, ends, coarse, ref, test, rules, laid, base):
    """明るさを合わせて引き、雑音の物差しと、くせを出す。色ごとに"""
    C = a.shape[2]
    shaky = None
    if ref.spread is not None:                                # 正常の台帳が基準の時：場所ごとの、余分な揺れ
        from .normal import unrest
        shaky = np.dstack([unrest(a[..., c], ref.spread[..., c], ~ma) for c in range(C)])
        shaky = AL.lay(shaky, ma, laid, mb.shape)[0].reshape(*mb.shape, C)
        base["normals"] = ref.count
    b0 = np.where(mb[..., None], 0, b)
    own = None                                                # 良品どうしの違い（この絵の場所に置いた物）。これを大きく越えた所は、くせとして引かない。色の写真だけ（白黒の鋳物では、弱い傷の候補が減った）
    if ref.goods is not None and not rules.loose and C > 1:
        own = np.stack([AL.lay(g, ma, laid, mb.shape)[0].reshape(b0.shape) for g in ref.goods])
    R, sig, tilt, lines, shade = (np.zeros_like(b0) for _ in range(5))

    def one(c):
        A0 = np.where(gone, np.median(A[..., c][see]), A[..., c])
        fit, told = LI.match(A0, b0[..., c], use, ref.count, max(B0.least(ref, test, A0), coarse), net=ref.goods is not None and not ref.loose and C == 1) if rules.light == "fit" else (A0, None)
        if told and told["uneven"] >= 1:                      # 場所によるむらを直した分。一つの倍と足しだけで合わせた時との違い
            shade[..., c] = fit - told["times"] * A0
            shade[..., c] -= np.median(shade[..., c][use])
        r = raw = np.where(use, b0[..., c] - fit, 0)
        firm = use
        if ends is not None:                                  # 雑音は、振り切れの分を 0 に直す前の差で測る。まとまって振り切れた所には、ゆれが写らないので使わない
            lift, now = (e[..., c] for e in ends)
            r = EN.bounded(raw, lift, now).astype(np.float32)
            q = use & ~EN.solid((np.abs(lift) > .5) | (now != 0))
            firm = q if q.sum() >= 400 else use
        level, steep = cv2.GaussianBlur((fit + np.where(use, b0[..., c], fit)) / 2, (0, 0), 1.), NO.steep(fit)      # 明るさは二枚の平均で。片方だけで見ると、その絵の雑音に引かれる
        floor = max(B0.least(ref, test, fit), coarse)
        sigma, k = NO.measure(raw, level, steep, firm, floor)
        # 別の物どうし（人と人・右と左）では、形の違いそのものが、くり返しやむらに見える。引くと、本当の違いまで減る
        habit = None if rules.loose else HB.find(r / sigma, use, WI.threshold(rules.false_per_picture, int(use.sum()), C), odd=None if own is None else GO.odd(r / sigma, own[..., c] / sigma, use))
        if habit:                                             # くせを引き、残りの雑音で物差しを作り直す
            lines[..., c] = np.where(use, habit.lines * sigma, 0)
            r, raw, was = np.where(use, r - lines[..., c], 0), np.where(use, raw - lines[..., c], 0), sigma
            sigma, k = NO.measure(raw, level, steep, firm, floor)
            habit = habit, float(np.median((was / sigma)[use]))
        R[..., c], sig[..., c], tilt[..., c] = r, sigma, k * steep if shaky is None else np.maximum(k * steep, np.maximum(shaky[..., c], 0))
        return told, habit
    light, habits = (list(v) for v in zip(*each(one, range(C))))
    habits = [v for v in habits if v]
    noise = sig.copy()                                        # 絵の雑音だけの物差し（良品のばらつきを足す前）
    base["light"] = light if rules.light == "fit" else None
    if ref.uneven is not None and base["light"] and (most := max(light, key=lambda t: t["uneven"]))["uneven"] > UNEVEN * max(1., float(ref.uneven.max())):
        base["notes"].append(phrase("広くゆるい濃さの違いが、良品どうしの違い（{0:.1f} % まで）より大きい：{1:g} %、({2}, {3}) あたり。照明のむらとみなして引いたが、広い範囲の厚み・濃さの違いかもしれない", float(ref.uneven.max()), most['uneven'], most['uneven_at'][0], most['uneven_at'][1]))
    if any(t and t.get("unsure") for t in light):
        base["notes"].append("明るさを合わせる手がかりの物が 1〜2 個しか無い。照明が変わったのか、その物の濃さが変わったのかは、この絵だけでは分けられない（照明が同じと分かっている時は、分野の決まりの light を keep に）")
    if habits:
        h = max((v.told for v, _ in habits), key=lambda v: v["share"])
        base["habit"] = h
        base["notes"].append(phrase("雑音にくせ（{0}）があり、引いてから比べた。差のばらつきの {1:.0%} がくせ。絵の全体に同じように出る変化は、くせに見えて引かれる事がある", h['kind'], h['share']))
    return SimpleNamespace(b0=b0, R=R, sig=sig, noise=noise, light=light, tilt=tilt, habits=habits, lines=lines, shade=shade)


def _apart(Z, use) -> tuple[np.ndarray, np.ndarray]:
    """色どうしの、雑音のつながりを外す：(外した差, 外し方)"""
    C = Z.shape[-1]
    turn = np.eye(C, dtype=np.float32)
    if C > 1:                                                 # 色どうしの雑音のつながりを外す
        q = Z[use][:: max(1, int(use.sum()) // 50000)]
        q = q[(np.abs(q) < 4).all(1)]
        if len(q) > 100:
            w, U = np.linalg.eigh(np.cov(q.T) + 1e-3 * np.eye(C))
            turn = np.float32(U @ np.diag(w ** -.5) @ U.T)
            Z = Z @ turn
    return Z, turn


def _parts(a, ma, b, mb, ref, test, laid, use) -> tuple[list, dict | None]:
    """(部品ごとの答え, 絵全体の、良品からの外れ)。良品の台帳の場所と明るさに、今の絵を置いて見る。逆に良品を今の絵へ置くと、良品だけが二度写し直されてぼけ、境目が消えたように見える。
    なだらかなずれは直さない（直すと、曲がった部品がまっすぐに戻る）"""
    home = AL.back(laid)
    v, gone = AL.lay(b, mb, home, ma.shape)
    see, lost = ~(gone | ma), EN.blown(test, ref, home, mb, ma.shape)
    if see.sum() < 400:
        return [], None
    fit = lambda c: LI.match(np.where(gone, 0, v[..., c]), np.where(ma, 0, a[..., c]), q if (q := see & ~lost[..., c]).sum() >= 400 else see)[0]     # noqa: E731
    v = np.where(lost & see[..., None], a, np.dstack([fit(c) for c in range(a.shape[2])]))
    plain = np.where(ma[..., None], 0, np.nan_to_num(a)).astype(np.float32)
    now, goods = np.where(see[..., None], v, plain).astype(np.float32), plain + ref.goods
    seen = PA.look(now, goods, ~ma)
    if seen is None:
        return [], None
    found = PA.tell(now, goods, ~ma, seen)
    for r in found:
        r["where"] = (AL.lay(r["where"].astype(np.float32), np.zeros(ma.shape, bool), laid, use.shape, cv2.INTER_LINEAR)[0] > .5) & use
    return [r for r in found if r["where"].any()], PA.whole(seen)


def _sift(rows, maybe, d, use, why, usual, laid, ma, ref, goods, rules, base, K):
    """直し残り・良品の範囲の中の物を、理由を付けて灰色へ下げ、良品から分かる見方（形・珍しさ・色）を足す：(確か, 候補, 形, 良品どうしの違い, 似た違いのある良品の数)"""
    b0, R, sig, light, lines = d.b0, d.R, d.sig, d.light, d.lines
    (h, w), C, alike = use.shape, R.shape[-1], None
    slack = laid.slack                                        # 何枚もまとめた絵だけ。二枚だけの時にも使うと、線画の線に乗った傷まで消えた（80 個中 3 個）
    if slack is None and rules.loose:                         # 別の物どうしは、なだらかなずれを直しても、縁の場所が少しずつ違う
        slack = np.full((h, w), APART, np.float32)
    if slack is not None:                                     # まとめると雑音が減り、縁に重ねた時の直し残りが目立つ。その範囲で説明できる物は、違いと言わず灰色で見せる
        worn = NO.worn(np.float32(b0 - R / 2)) / sig
        slope = [g.reshape(R.shape) / sig for g in NO.slopes(b0 - R / 2)]
        left = [r for r in rows + maybe if SE.slip(r["where"], R / sig, slope, slack, worn, use)]
        for r in left:
            usual |= r["where"]
            why[r["where"]] = CA.SLIP
        rows, maybe = ([r for r in q if not any(r is s for s in left)] for q in (rows, maybe))
        if left:
            base["slips"] = len(left)
    if ref.goods is not None:                                 # 良品どうしでも、これくらいは違う、という範囲の中なら、違いと数えず灰色で見せる
        lay = lambda g: np.dstack([LI.change(v, light[c]) for c, v in enumerate(np.moveaxis(AL.lay(g, ma, laid, use.shape)[0].reshape(h, w, C), -1, 0))])          # noqa: E731
        goods = np.stack([lay(g) for g in ref.goods])
    if goods is not None:
        inside, sure = (float(np.interp(len(goods), GO.GOODS[0], v)) for v in GO.GOODS[1:])
        for r in rows + maybe:
            r["beyond"] = GO.beyond(r["where"], R, goods, GO.FAR if rules.loose else GO.WANDER, laid.strip)
            r["rank"] = min(r["strength"] / K, r["beyond"] / sure)                       # 雑音に対しても、良品の違いに対しても、はっきりしている順
        left, alike = [r for r in rows + maybe if r["beyond"] < inside], np.zeros((h, w), np.uint16)
        for r in left:
            usual |= r["where"]
            why[r["where"]], alike[r["where"]] = CA.GOODS, GO.alike(r["where"], R, goods, GO.FAR if rules.loose else GO.WANDER)
        rows, maybe = [r for r in rows if r["beyond"] >= sure], [r for r in rows if inside <= r["beyond"] < sure] + [r for r in maybe if r["beyond"] >= inside]
        base["within_goods"] = len(left)
        if left:
            base["notes"].append(phrase("良品 {0} 枚の中でも、同じ所が同じくらい違う {1} か所は、違いと数えず灰色で見せた", len(goods), len(left)))
    shapes = GO.shapes(ref, goods, b0 - R, b0, use, laid, rules, base) if ref.goods is not None and C == 1 else []
    if not ref.loose or laid.strip:                           # 同じ設計の物・帯：平均の良品との差で、形も大きさも測れる。差で見つけた物と、同じ列に並べる
        rows, maybe, shapes = *GO.mix(rows, maybe, shapes, R, K, bool(laid.strip)), []
    if ref.goods is not None and not ref.loose:               # 同じ設計の良品：良品から引いた線で、残りをもう一度見る
        rows, maybe = GO.rare(rows, maybe, RA.find(R, sig, goods, b0 - R, use, rules.false_per_picture, rules.maybe_per_picture), R, goods, K)
    if ref.goods is not None and C == 3 and not rules.loose and len(goods) >= PL.FEW:                      # 差の大きさでなく、色そのもので見る：良品のどの一枚にも無い色が乗った所
        rows, maybe = GO.tinted(rows, maybe, b0, b0 - R - lines, goods, use, R + lines, K)
    return rows, maybe, shapes, goods, alike


def _told(rows, maybe, shapes, A, first, d, use, see, numbers, laid, ref, test, rules, K, slipped=None):
    """場所ごとに、名前・大きさ・動いた先を付けて並べる：(確か, 候補, 場所ごとの番号, 候補の本当の場所)"""
    b0, R, sig, lines, C, (h, w) = d.b0, d.R, d.sig, d.lines, d.R.shape[-1], use.shape
    out = PC.places(rows, A, first, b0, R, sig, see, test, numbers, ref.loose)
    sizes = Z0.Sizes(first - lines, b0 - lines, R, sig, use, numbers, test.spacing, laid.error if laid and np.isfinite(laid.error) else 0., rules.through, ref.loose)
    sizes.put(out)
    for r in out:                                             # 前にも今にも同じ所に物があるなら、新しい物・消えた物ではなく、形が変わった
        if r["kind"] in ("増えた", "消えた") and "move" in r.get("size", {}):
            r["kind"] = "形が変わった"
    if not ref.loose:
        PC.moved(out, A, b0, numbers)
    sizes.put([r for r in out if "move" in r])
    for r in out:
        if "to" in r or "came_from" in r:
            r["move"] = [round(v, 1) for v in r["size"]["move"][0]] if "move" in r.get("size", {}) else r["move"]
    if shapes and out:                                        # 差でも見つかった物は、二度言わない。そのまわりに出る影も
        away = ndimage.distance_transform_edt(numbers == 0)
        shapes = [s for s in shapes if away[s["where"]].min() > .5 * s["diameter_px"]]
    for s in shapes:
        if s["strength"] >= 1:
            out.append(PC.shape_row(s, len(out) + 1, K, test.spacing))
            numbers[s["where"]] = len(out)
    for r, m in PC.slid(slipped, laid.bend, A, sig, use, numbers, K, laid.error) if slipped is not None else ():
        r["difference"] = [0.] * A.shape[2] if A.shape[2] > 1 else 0.
        out.append({"no": len(out) + 1, **r, **PC.levels(m, A, b0)})
        numbers[m] = len(out)
    faint = [s for s in shapes if s["strength"] < 1]
    maybe = [r for r in maybe if not any((r["where"] & s["where"]).any() for s in shapes)]
    busy = np.zeros((h, w), np.uint8)
    for r in rows + maybe:
        busy[r["where"]] = 1
    # 色の図・見る画面のため：違う所ひとつずつの番号（1〜：確か、そのあと：候補）
    marks, guess, own = numbers.copy(), [], {}                 # own：候補の、本当の場所（色は、先の番号に隠れる事がある）
    for r in sorted(maybe, key=lambda r: -r.get("rank", r["strength"])):
        no = len(out) + len(guess) + 1
        marks[r["where"] & (marks == 0)], own[no] = no, r["where"]
        ys, xs = np.nonzero(r["where"])
        kind = PC.OUTSIDE if ref.loose else PC.PART[r["part"]["what"]] if "part" in r else PC.name_of(r["where"], first, b0, see, busy)
        line = TR.of(r["where"], first, b0, r["diff"], ref.loose)
        guess.append({"no": no, "kind": kind, **({"trait": line} if line else {}), "at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": PC.box(r["where"]), "px": len(ys),
                      "strength": r["strength"], **({"times_goods": round(r["beyond"], 1)} if "beyond" in r else {}), **({"times_near": round(r["near"], 1)} if r.get("near") else {}), **({"rarity": float(phrase("{0:.2g}", r['rate']))} if "rate" in r else {}), **({k: r[k] for k in ("form", "tint") if k in r}), "difference": round(float(r["diff"][0]), 4) if C == 1 else [round(float(v), 4) for v in r["diff"]],
                      **({k: r[k] for k in ("part", "close") if k in r}), **PC.levels(r["where"], A, b0), **({"mm2": round(len(ys) * test.spacing[0] * test.spacing[1], 4)} if test.spacing else {})})
    for s in faint:
        guess.append(PC.shape_row(s, len(out) + len(guess) + 1, K, test.spacing))
        marks[s["where"] & (marks == 0)], own[guess[-1]["no"]] = guess[-1]["no"], s["where"]
    return out, guess, marks, own


def _compare(ref, test, rules, leave, far, laid=None, goods=None) -> dict:
    """場所は全部、調べる絵の画素で言う（左上の画素のまん中が 0, 0）。"_" の中は、図を描くための配列。"""
    a, ma = B0.prepare(ref)
    b, mb = B0.prepare(test)
    base = {"size": [b.shape[1], b.shape[0]], "unit": test.unit, "spacing_mm": test.spacing, "rules": rules.name, "notes": [*(phrase("基準：{0}", n) for n in ref.notes), *test.notes]}
    cannot = lambda why, **more: {"verdict": "比べられない", "why": why, **base, "changes": [], **more, "_": {}}          # noqa: E731
    if a.shape[2] != b.shape[2]:
        if 1 in (a.shape[2], b.shape[2]):
            return cannot("片方は灰、片方は色の絵です")
        return cannot("透けのある絵と、無い絵です")
    if ref.unit != test.unit and ref.unit and test.unit:
        return cannot(phrase("値の単位が違います（{0} と {1}）", ref.unit, test.unit))
    if ref.stored.shape == test.stored.shape and ref.stored.dtype == test.stored.dtype and (ref.slope, ref.intercept) == (test.slope, test.intercept) \
            and np.array_equal(ref.stored, test.stored, equal_nan=ref.stored.dtype.kind == "f"):
        return {"verdict": "同じ", **base, "changes": [], "seen": round(float((~mb).mean()), 4), "_": {}}
    if ma.all() or mb.all():
        return cannot("値のある画素がありません")
    leave = np.zeros(mb.shape, bool) if leave is None else np.asarray(leave, bool)
    if leave.shape != mb.shape:
        raise CompareError("比べない範囲の大きさが、調べる絵と違います")
    laid, stiff, A, b, gone, see, keen = _lay(a, ma, b, mb, ref, test, rules, leave, far, laid, base)
    base["place"], base["seen"] = laid.told, round(float(see.mean()), 4)
    if see.sum() < 400:
        return cannot("重なる所が、ほとんどありません", place_matters=True)
    blind, coarse, ends = _blind(b, mb, ma, ref, test, laid, see, rules, base)
    use = see & ~blind
    if use.sum() < 400:
        return cannot("ほとんどの所が、振り切れています")
    if laid.how == "確かめられない":
        flat = [max(NO.mad(cv2.GaussianBlur(v[..., 0], (0, 0), 4)[m]) / (NO.mad((v[..., 0] - cv2.GaussianBlur(v[..., 0], (0, 0), 1))[m]) + 1e-9), 0) for v, m in ((np.nan_to_num(a), ~ma), (np.nan_to_num(b), use))]
        if max(flat) > 1. or a.shape != b.shape:
            return cannot("同じ形が見つからず、位置を合わせられません", place_matters=True)
        base["notes"].append("位置を確かめる手がかりが無い絵。ずれていないものとして比べた")


    d = _differ(a, A, b, ma, mb, gone, see, use, ends, coarse, ref, test, rules, laid, base)
    b0, R, sig, light, habits, C = d.b0, d.R, d.sig, d.light, d.habits, d.R.shape[-1]
    Z = np.where(use[..., None], R / sig, 0).astype(np.float32)
    waver, shook = WV.find(b0 - R, b0, sig, use, coarse > 0) if rules.waver else None, np.zeros(use.shape, bool)
    if waver:                                                 # 縁がゆれただけの所は、取り出す前に外す。後から外すと、数百か所のゆれが、傷より先に上限を使い切る
        still = waver.pop("where")
        shook = still & (np.abs(Z) > WV.MOVED).any(-1)
        Z[still] = 0
        base["waver"] = {**waver, "places": int(ndimage.label(shook, np.ones((3, 3)))[1])}
        base["notes"].append(phrase("物の縁が、絵の全体で {0:g} px ほどゆれている（縁のある所の {1:.0%}）。縁がこの範囲で動いただけの {2} か所は、違いと数えず灰色で見せた", waver['px'], waver['share'], base['waver']['places']))
    Z, turn = _apart(Z, use)
    rough = np.where(use, np.sqrt(((d.tilt / sig) ** 2).mean(-1)), 0).astype(np.float32)
    K, weak = (WI.threshold(a, int(use.sum()), C) for a in (rules.false_per_picture, rules.false_per_picture + rules.maybe_per_picture))
    calm = use & ~still if waver else use                      # 縁のゆれを外した所は 0 が並ぶので、雑音を測るのに使わない
    seeker = SE.Seeker(Z, rough, calm, habits)
    unit = seeker.unit
    least = max(float(rules.least or 0), coarse) or None      # 2 値の絵では、白と黒の差のごく一部しかない差に、意味は無い
    hot = float((np.maximum(seeker.score(0), seeker.score(1)) > K)[use].mean())          # 広い窓は、強い傷のまわりまで広がって見えるので、細かい窓で数える
    base["differs"] = round(hot, 4)
    # ただの雑音よりは違うが、縁の重ね残りや、ふだんの揺れの範囲に入る所。数えないが、消さずに見せる
    usual = shook | use & (np.max([np.sqrt((seeker.F[n] ** 2).sum(-1)) / unit[n] for n in range(3)], 0) > K)
    why = np.where(shook, CA.SHOOK, np.where(usual, CA.EDGE, 0)).astype(np.uint8)            # 灰色の理由
    h, w = use.shape
    # ゆるやかなずれを直す前なら、違いに見えた所。直して消えた分も、黙って消さずに「ずれ」として見せる
    eased, first = np.zeros((h, w), bool), b0 - R             # first：明るさだけを合わせ、ずれは直す前の基準。変わり方の名前は、これと見比べて決める

    def without(more, ok):
        """差が more だけ違っていたら（その直しをしなかったら）、違いに見えた所"""
        plain = np.where(ok[..., None], R + more, 0) / sig
        plain = (plain @ turn if C > 1 else plain).astype(np.float32)
        q = [np.dstack([WI.apply(plain[..., c], WI.KERNELS[n]) for c in range(C)]) for n in range(3)]
        return ok & (np.max([np.sqrt((v ** 2).sum(-1)) / unit[n] for n, v in enumerate(q)], 0) > K)

    lit = lambda v: np.dstack([LI.change(v[..., c], light[c]) for c in range(C)])                                       # noqa: E731
    if (d.shade != 0).any():
        why[without(d.shade, use) & (why == 0)] = CA.SHADE
    if habits:                                                # くせとして引いた分も、引いた事を場所で見せる
        why[without(d.lines, use) & (why == 0)] = CA.HABIT
    if keen is not None:
        why[without(lit(A - keen[0]) - np.where(mb[..., None], 0, b - keen[1]), use) & (why == 0)] = CA.BLUR
    before, off = AL.lay(a, ma, stiff if rules.bend else laid, mb.shape)                          # なだらかなずれ・ぼけ・明るさを直す前の基準（見る人が、直しの前と後を見比べるため）
    before = before.reshape(A.shape)
    if laid.bend is not None:
        ok = use & ~off
        more = np.where(ok[..., None], lit((A if keen is None else keen[0]) - before), 0)
        first = first - more
        eased = without(more, ok)
        why[eased & (why == 0)] = CA.BEND
    if hot > WIDE:
        return {**cannot(phrase("見える所の {0:.0%} が違います。別の物か、位置が合っていません", hot), place_matters=True), "_": {"ref": A, "see": see}}
    whole = Z.copy() if C == 1 else None                       # 線をたどるのは、取り出す前の差で
    rows, maybe, small, more, picked = seeker.run(R, use, K, weak, least, rules.least_px)
    if whole is not None and min(h, w) >= 32:
        found = SE.trace(whole[..., 0], R, use, seeker.soft, seeker.unit, seeker.down, rows, K, WI.heavy(SE.LINES, int(use.sum())))
        for r in found:                                       # 線として見つかった所に重なる候補は、二度言わない
            maybe = [m for m in maybe if not (m["where"] & cv2.dilate(r["where"].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)).any()]
        rows += found
    above = np.any([r["where"] for r in rows], 0) if rows else np.zeros((h, w), bool)             # 雑音の線を超えた所
    rows, maybe, shapes, goods, alike = _sift(rows, maybe, d, use, why, usual, laid, ma, ref, goods, rules, base, K)
    if ref.goods is not None and C == 3 and not ref.loose and not rules.loose and len(goods) >= PA.FEW:
        found, unlike = _parts(a, ma, b if keen is None else keen[1], mb | leave, ref, test, stiff, use)
        rows, maybe = GO.parted(rows, maybe, found, R, goods, K)
        if unlike:
            base["unlike_goods"] = unlike
    if ref.fine is not None and test.whole is not None:
        rows, maybe = GO.closer(rows, maybe, CL.look(ref, ma, test.whole, stiff, [r["where"] for r in rows + maybe], ref.ratio))
        base["shrunk"] = ref.ratio
        base["notes"].append(phrase("{0:g} 倍に縮めて比べ、見つけた所だけを元の大きさで見直した。場所と大きさの px は、縮めた絵での値", ref.ratio))
    usual_down = [float(np.median(d[use])) if np.ndim(d) else float(d) for d in seeker.down]         # ふつうの所の物差し（縁の上・隠した所は、これより大きい）
    base["limit"] = PC.limits(sig, use, usual_down, K, test, [v for v, _ in habits])
    numbers = np.zeros((h, w), np.int32)
    out, guess, marks, own = _told(rows, maybe, shapes, A, first, d, use, see, numbers, laid, ref, test, rules, K, eased if ref.goods is None and ref.count == 1 and not rules.loose and laid.bend is not None else None)
    causes, firm = CA.Causes(R, sig, b0 - R, use), None if goods is None else float(np.interp(len(goods), GO.GOODS[0], GO.GOODS[2]))
    rare = ref.goods is not None and not ref.loose and len(goods) >= RA.FEW
    for r in out + guess:                                     # どの見方で、違うと言えたか（True・False。None は、その見方では測れない）
        on = own.get(r["no"], marks == r["no"])
        slipped = "move_px" in r.get("trait", {})             # ずれを直す段で見つけたずれ：直した後の差は無いので、「ずれで説明できるか」は問わない
        r["cause"] = {} if slipped else causes.of(on)
        r["views"] = {"noise": bool((above & on).any()) or "tint" in r or "part" in r or slipped, "goods": None if firm is None or "times_goods" not in r else r["times_goods"] >= round(firm, 1),
                      "rarity": None if not rare or "rarity" not in r and GO.brink(r["box"], use) else r.get("rarity", 9.) <= rules.false_per_picture,
                      "form": True if "form" in r or "shape" in r else None, "tint": True if "tint" in r else None, "close": r["close"]["times"] >= 1 or (None if r["close"]["times"] else False) if "close" in r else None, "taking": r["cause"]["all"] < CA.HALF if r["cause"] else None}
        r["trust"] = CA.trust(r["views"], r["no"] <= len(out))
    why[(picked > 0) & (marks == 0) & (why == 0)] = CA.LEFT
    if ref.count > 1 or not rules.loose:
        why[SE.faint(R / sig if ref.loose or rules.loose else R, R / d.noise, use) & (marks == 0) & np.isin(why, (0, CA.SHADE, CA.BLUR, CA.BEND))] = CA.FAINT          # 「直したら合った」と言う理由は、直した後もこれだけ残っているなら当たらない
    eased_at = PC.eased(eased & (marks == 0), laid.bend)
    return {"eased": eased_at, "verdict": "違う所がある" if out else "違いは見つからない", **base, "changes": out, "maybe": guess, "small": small, "more": more, "threshold": round(K, 2),
            "_": {"picked": np.float32(picked), "alike": None if goods is None else (alike, len(goods)), "ref": A, "see": see, "blind": blind, "numbers": numbers, "leave": leave, "marks": marks, "usual": usual & (marks == 0), "eased": eased & (marks == 0), "bend": laid.bend, "diff": R, "laid": laid, "base": ma.shape, "dull": GO.dull(sig, use, usual_down, seeker.down, K, goods, firm), "why": np.where(marks > 0, 0, np.where(blind, CA.BLOWN, np.where(~see, CA.UNSEEN, why))).astype(np.uint8), "before": before}}
