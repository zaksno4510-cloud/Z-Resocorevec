"""一枚だけの検査：比べる絵が無い時に、その絵の中だけから、まわりと違う所を探す。

  peers  同じ形の物が 4 個以上並んでいれば、仲間どうしを比べる（peers.py）
  plain  なめらかな一つの面なら、面にもとからある模様と比べる（plain.py）

どちらも使えない絵には、「比べられない」と答える。部品がばらばらに並ぶ絵で、あるはずの物が無い・ずれた、は、前の絵か良品が無いと分からない。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import enlarge as EL, peers as PE, plain as PN
from .base import CompareError, Rules
from .read import Picture, shrink
from .say import phrase, phrases

WAYS = {"peers": PE.compare, "plain": PN.compare}
ENOUGH = .1                  # 仲間くらべで見られた所がこれより狭くて、何も出なかった時は、面くらべへ進む
LARGE = 1200                 # px：長い辺がこれより大きい絵は、ここまで縮めて調べる


def compare(p: Picture, rules: Rules | None = None, by: str = "auto", leave=None, large: int = LARGE) -> dict:
    """by：auto は、仲間が並んでいれば peers、無ければ plain。答えの形は compare.compare と同じで、どちらで調べたかを by に書く。場所は、いつも渡された絵の画素"""
    if by != "auto" and by not in WAYS:
        raise CompareError(phrase("「{0}」という調べ方はありません。使えるのは {1}", by, "・".join(["auto", *WAYS])))
    size = p.stored.shape[:2]
    if leave is not None:
        if np.shape(leave) != size:
            raise CompareError("比べない範囲の大きさが、検査する画像と違います")
        p = replace(p, missing=np.asarray(leave, bool) | (False if p.missing is None else p.missing))
    small = shrink(p, max(.1, large / max(size))) if max(size) > large else p
    said, rest = {}, None

    def tell(got, name):
        got["by"] = name
        got["notes"].append("一枚の中だけを見た。もとからある模様や印刷も「違う所」になり、どこも同じように悪い時は分からない。前の画像か良品があれば、それと比べる方が確か")
        return EL.answer(got, replace(small, full=size), None) if small is not p else got

    for name in WAYS if by == "auto" else (by,):
        try:
            got = WAYS[name](small, rules)
        except CompareError as error:
            got = {"verdict": "比べられない", "why": error.args[0]}
        if got["verdict"] != "比べられない":
            if by == "auto" and name == "peers" and got["seen"] < ENOUGH and not got["changes"]:
                rest = got                                    # 見られた所が少しだけで、はっきりした物が出なかった。「違いなし」とは言わず、面も見る
                continue
            return tell(got, name)
        said[name] = got["why"]
    if rest:
        return tell(rest, "peers")
    return {"verdict": "比べられない", "why": phrases("。", dict.fromkeys(said.values())), "size": [size[1], size[0]], "unit": p.unit, "spacing_mm": p.spacing, "rules": (rules or Rules()).name, "changes": [], "maybe": [], "by": by,
            "notes": ["前の画像か良品と比べれば、この画像でも調べられる"], "_": {}}
