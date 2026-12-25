"""どの比べ方でも使う土台：分野の決まり・失敗の知らせ・絵を計算の形に直す。"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .read import Picture
from .say import phrase


class CompareError(ValueError):
    pass


@dataclass
class Rules:
    """分野の決まり。書いていない所は、どの分野でも使える値。"""
    name: str = "general"
    false_per_picture: float = .05       # 傷の無い絵 1 枚あたり、偶然の知らせをここまで許す
    maybe_per_picture: float = 1.        # 「候補」（弱くて言い切れない所）を、偶然だけなら 1 枚あたり何個まで見せるか。0 なら見せない
    least: float | None = None           # これより小さい差は、違いと数えない（値の単位で）
    light: str = "fit"                   # fit：全体の明るさの違いを合わせる　keep：合わせない（値そのものに意味がある時）
    least_px: int = 1                    # これより小さい所は数えない
    bend: bool = True                    # 呼吸や置き方による、広い範囲のなだらかなずれを直す（直した量は答えに書く）
    tilt: bool = True                    # 斜めから撮った分（パース）を直す。平らな面の絵で効く（何度傾いていたかは答えに書く）
    loose: bool = False                  # 別の物どうし（人と人・右と左）を比べる。形のなだらかな違いそのものを、大きく直してから比べる
    focus: bool = True                   # 二枚の細かさ（ぼけ方）が違う時、細かい方を粗い方にそろえる
    waver: bool = True                   # 縁が絵の全体で 1〜2 px ゆれている時、その範囲の動きを、違いでなく「ふだんの揺れ」（灰）とみなす
    habit: bool = True                   # 雑音のくせ（横しま・網目の干渉・ゆるいむら）を引いてから比べる
    clip: bool = True                    # いちばん上・下の値は「振り切れて分からない」とみなす。塗った色そのものの絵では False
    turned: bool = True                  # そのままで比べられない時は、大きく回した位置も試す
    through: bool = False                # 透かして見た絵（X 線など）。丸い穴や塊は縁ほど薄く写るので、大きさを球とみて測る
    evidence: tuple = ()                 # 本物の絵で確かめた記録

    def __post_init__(self):
        """値の種類と範囲を確かめる。間違った決まりのまま比べて、もっともらしい答えを出さないように"""
        number = lambda v, lo, hi: isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and lo <= v <= hi                  # noqa: E731
        odd = [k for k in ("bend", "tilt", "loose", "focus", "waver", "habit", "clip", "turned", "through") if not isinstance(getattr(self, k), (bool, np.bool_))]
        odd += [k for k, lo, hi in (("false_per_picture", 1e-9, 10), ("maybe_per_picture", 0, 100), ("least_px", 1, 1e12)) if not number(getattr(self, k), lo, hi)]
        if self.least is not None and not number(self.least, 0, 1e300):
            odd.append("least")
        if self.light not in ("fit", "keep"):
            odd.append("light")
        if odd:
            raise CompareError(phrase("設定の値が、使えない物か範囲の外です（{0}）", "・".join(odd)))


FEW = 400                                # 画素：これより小さい絵は、位置も雑音も決まらない
BROAD = .5                                # 絵のこの割合より広い変化は「絵の全体」とみなす：大きさや形は言わず、その中の小さい変化を隠さない
REACH = 1e-12, 1e15                      # いちばん大きい値が、この間にあれば計算できる。外れると、2 乗した時に桁があふれ、もっともらしい間違いになる


def prepare(p: Picture) -> tuple[np.ndarray, np.ndarray]:
    v = p.values.astype(np.float32)
    if v.shape[0] * v.shape[1] < FEW:
        raise CompareError(phrase("画像が小さ過ぎます（{0}×{1}）。比べるには、{2} 画素（20×20 ほど）が要ります", v.shape[1], v.shape[0], FEW))
    if p.colours == "色と透け":                                # 透けた所の下に隠れた色は、見えないので比べない
        top = p.limits[1] if p.limits else 1.
        v = np.dstack([v[..., :-1] * v[..., -1:] / top, v[..., -1]])
    v = v[..., None] if v.ndim == 2 else v
    miss = ~np.isfinite(v).all(-1)
    top = float(np.abs(v[~miss]).max(initial=0))
    if top and not REACH[0] < top < REACH[1]:
        raise CompareError(phrase("値が大き過ぎるか小さ過ぎて、計算できません（いちばん大きい値 {0:.3g}）。単位を変えるか、「値なし」の印の数なら NaN にしてください", top))
    return v, miss


def digits(v, least: int = 4) -> float:
    """答えに書く値：小数 least 桁。それでは 0 に見えてしまう小さい値（単位の大きい絵の、濃度や速さ）は、3 桁の数字が残る所まで"""
    v = float(v)
    return round(v, max(least, 2 - int(np.floor(np.log10(abs(v)))))) if v and np.isfinite(v) else v


def least(ref, test, fit) -> float:
    """雑音は、丸めの分より小さくは言わない"""
    return max(.29 * max(abs(ref.step), abs(test.step)) * np.sqrt(2), 1e-7 * float(np.abs(fit).max() + 1e-30))
