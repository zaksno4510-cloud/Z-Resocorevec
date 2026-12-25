"""見方：見つけた所の一つずつについて、「どの見方で、違うと言えたか」と「撮り方の違いだけで、どこまで説明できるか」を調べる。

知らせを減らすためには使わない。明るさだけが変わった焼け跡のように、撮り方の違いでも説明できてしまう本物がある。見方で答えが割れた事を、割れたまま人に渡す。
"""
from __future__ import annotations

import cv2
import numpy as np

MARGIN = 4                                # px：違う所のまわりを、少なくともどれだけ一緒に見るか。ずれとぼけは、この近さまで（縁の一部だけが動く事がある）。明るさは、違う所と同じ広さのまわりまで（まわりが変わっていないなら、照明ではない）
MANY = 40000                              # 広い所は、この数まで間引いて計算する
EDGE, SHOOK, SLIP, GOODS, SHADE, BLUR, BEND, HABIT, LEFT, FAINT, UNSEEN, BLOWN = range(1, 13)          # 灰色と斜線の理由
WHY = {EDGE: "縁の重ね残りの範囲（重ねる時に、いつも少し残る分）", SHOOK: "物の縁が、ふだんゆれる範囲で動いただけ", SLIP: "縁のわずかなずれだけで説明できる", GOODS: "良品どうしでも、同じ所が同じくらい違う",
       SHADE: "明るさのむらを直したら合った", BLUR: "ぼけをそろえたら合った", BEND: "なだらかなずれを直したら合った", HABIT: "画像のくせ（しま・むら・ざらつき）とみなして引いた分。画像の広い所に付いた変化が混ざる事がある",
       LEFT: "弱いか小さいので、違いとも候補とも数えなかった差。撮影条件では説明できていない", FAINT: "弱い差。この画像の中では大きい方の差だが、傷とも、良品のばらつきとも言えない。人の目で確かめる所",
       UNSEEN: "比べていない（写っていない・重ならない・比べないと決めた）", BLOWN: "比べられない（二枚とも白飛びか黒つぶれ）"}
SMEAR = 1.                                # 撮り方のぼけとして認める量（σ 1.3 px ほどまで）。もっとぼかせば、細い線や小さな物は消せてしまう
HALF = .5                                 # 撮り方の違いだけで、これ以上説明できるなら、「撮り方では説明できない」とは言わない
NAMES = {"noise": "ノイズより大きい", "goods": "良品どうしの違いより大きい", "rarity": "良品ではめったに出ない", "form": "まわりから浮いた形", "tint": "良品のどの一枚にも無い色", "taking": "撮影条件（明るさ・ずれ・ぼけ）では説明できない", "close": "近くで見ても、ふつうの良品より大きい",
         "peers": "並んだ仲間どうしの違いより大きい", "plain": "面にもとからある模様より強い"}
# その見方が「違う」と言えない時に、代わりに考えられる事
DOUBTS = {"noise": "ノイズ", "goods": "良品どうしのばらつき", "rarity": "良品にもときどき出る差", "taking": "撮影条件の違い（明るさ・ずれ・ぼけ）", "close": "良品のばらつき（近くで見た時）", "peers": "並んだ仲間どうしのばらつき", "plain": "面にもとからある模様"}


class Causes:
    """R 差・sig 雑音・fit 基準の絵・use 比べた所（どれも、調べる絵の場所と明るさで）"""

    def __init__(self, R, sig, fit, use):
        c = R.shape[-1]
        sig = np.maximum(sig, 1e-9)
        fit = np.where(use[..., None], fit, np.median(fit[use], 0)).astype(np.float32)
        each = lambda f: np.dstack([f(fit[..., k]) for k in range(c)]) / sig                                              # noqa: E731
        soft = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)                                                                # noqa: E731
        self.z, self.use = np.where(use[..., None], R / sig, 0), use
        self.light = [np.where(np.arange(c) == k, 1 / sig, 0) for k in range(c)] + [fit / sig]                           # 色ごとの足しと、全部の色に同じ倍
        slide = lambda v, x, y: cv2.warpAffine(v, np.float32([[1, 0, -x], [0, 1, -y]]), v.shape[1::-1], borderMode=cv2.BORDER_REPLICATE) - v        # noqa: E731
        self.move = [[each(lambda v, x=x: slide(v, x, 0)), each(lambda v, y=y: slide(v, 0, y))] for x in (1, -1) for y in (1, -1)]                   # 1 px までのずれは、となりの画素との間の値になる。左右・上下のどちらへ動いたかの 4 通り
        self.blur = [each(lambda v: soft(v, 1.5) - soft(v, .7))]

    def of(self, where) -> dict:
        """その場所の差のうち、明るさ・ずれ・ぼけだけで説明できる割合（0〜1）。all は、三つを合わせて"""
        ys, xs = np.nonzero(where)
        if not len(ys):
            return {}
        far = MARGIN + int(max(np.ptp(ys), np.ptp(xs)))
        box = np.s_[max(0, ys.min() - far):ys.max() + far + 1, max(0, xs.min() - far):xs.max() + far + 1]
        at = np.flatnonzero(self.use[box])
        at = at[:: max(1, len(at) // MANY)]
        pick = lambda v: v[box].reshape(-1, v.shape[-1])[at].ravel()                                                      # noqa: E731
        r, on = pick(self.z), np.repeat(where[box].ravel()[at], self.z.shape[-1])
        near = np.repeat((cv2.dilate(where[box].astype(np.uint8), np.ones((2 * MARGIN + 1,) * 2, np.uint8)) > 0).ravel()[at], self.z.shape[-1])
        whole = float((r[on] ** 2).sum())
        if whole <= 0:
            return {}

        light, blur, *move = ([pick(v) * (near if k else 1) for v in ways] for k, ways in enumerate((self.light, self.blur, *self.move)))

        def told(ways, last=False):
            """ways の足し合わせで説明できる割合。last：いちばん後ろがぼけ。ぼけの量は SMEAR までに抑える"""
            A = np.stack(ways, 1).astype(np.float64)
            long = np.sqrt((A ** 2).sum(0)) + 1e-9
            A /= long
            solve = lambda A, r: np.linalg.solve(A.T @ A + .01 * np.eye(A.shape[1]), A.T @ r)                              # noqa: E731
            much = solve(A, r)
            e = r - A @ much
            if last and abs(much[-1]) > SMEAR * long[-1]:
                e = r - A[:, -1] * np.sign(much[-1]) * SMEAR * long[-1]
                e -= A[:, :-1] @ solve(A[:, :-1], e) if len(ways) > 1 else 0
            return round(float(np.clip(1 - (e[on] ** 2).sum() / whole, 0, 1)), 2)
        # 足しと倍を一緒に使うと「差が縮んだ」と言えてしまい、物が消えたのも明るさのせいになる。別々に当てて、よく合う方を採る
        lit = light[:-1], light[-1:]
        out = {"light": max(told(v) for v in lit), "move": max(told(m) for m in move), "blur": told(blur, True)}
        return {**out, "all": max(*out.values(), *(told([*v, *m, *blur], True) for v in lit for m in move))}


def trust(views: dict, sure: bool) -> str:
    """色を決める：red 測れた見方が全部、違うと言った（二つ以上）・purple 見方で答えが違う・yellow 弱い候補"""
    if not sure:
        return "yellow"
    said = [v for v in views.values() if v is not None]
    return "red" if len(said) >= 2 and all(said) else "purple"
