"""どの比べ方でも使う土台：分野の決まり・失敗の知らせ・絵を計算の形に直す。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .read import Picture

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
    clip: bool = True                    # いちばん上・下の値は「振り切れて分からない」とみなす。塗った色そのものの絵では False
    turned: bool = True                  # そのままで比べられない時は、大きく回した位置も試す
    through: bool = False                # 透かして見た絵（X 線など）。丸い穴や塊は縁ほど薄く写るので、大きさを球とみて測る
    evidence: tuple = ()                 # 本物の絵で確かめた記録


def prepare(p: Picture) -> tuple[np.ndarray, np.ndarray]:
    v = p.values.astype(np.float32)
    if p.colours == "色と透け":                                # 透けた所の下に隠れた色は、見えないので比べない
        top = p.limits[1] if p.limits else 1.
        v = np.dstack([v[..., :-1] * v[..., -1:] / top, v[..., -1]])
    v = v[..., None] if v.ndim == 2 else v
    miss = ~np.isfinite(v).all(-1)
    return v, miss


def least(ref, test, fit) -> float:
    """雑音は、丸めの分より小さくは言わない"""
    return max(.29 * max(abs(ref.step), abs(test.step)) * np.sqrt(2), 1e-7 * float(np.abs(fit).max() + 1e-30))
