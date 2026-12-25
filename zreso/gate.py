"""解析の外側の、薄い層：測った答え（compare などの答え）に、使う人が決めた基準を当てる。

解析は、基準を知らない。基準は、解析の中身を変えない。だから、同じ答えに別の基準を何度でも当てられる。
答えは三つ：基準の中・基準を超えた物がある・人が見る。
  測れなかった所がある時、± を入れると線をまたぐ時、弱い候補が線を超えそうな時は、「基準の中」と言わず、人に渡す。"""
from __future__ import annotations

import json
from pathlib import Path

from .base import CompareError
from .say import IDS, phrase

SIZES = ("length", "width", "diameter", "area")            # px の時は後ろに何も付けず、mm の時は _mm（広さは _mm2）を付ける
KNOWN = {"name", "about", "most", "count", "seen"}
SEEN = .95                                                # 見えた所が、絵のこの割合より少なければ、「基準の中」とは言わない
INSIDE, OVER, ASK = "基準の中", "基準を超えた物がある", "人が見る"


def read(path) -> dict:
    """基準のファイル：{"name": 名前, "most": {"length_mm": 3, "area_mm2": 2}, "count": 0 個まで（無くてもよい）, "seen": 見えた割合の下限（既定 0.95）}"""
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:                               # JSON の形でない・文字の種類が違う
        raise CompareError(phrase("{0}：JSON として読めません（{1}）", Path(path).name, error)) from None
    return check(got)


def check(rule: dict) -> dict:
    names = {q + e for q in SIZES for e in ("", "_mm2" if q == "area" else "_mm")}
    most = rule.get("most", {}) if isinstance(rule, dict) else None
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0                    # noqa: E731
    if not isinstance(most, dict) or set(rule) - KNOWN or set(most) - names or not all(number(v) for v in most.values()) or not number(rule.get("count", 0)) or not (number(rule.get("seen", SEEN)) and rule.get("seen", SEEN) <= 1):
        raise CompareError(phrase("基準の書き方が違います。most に使えるのは {0}", "・".join(sorted(names))))
    if not most and "count" not in rule:
        raise CompareError("基準が空です。most（大きさの上限）か count（個数の上限）を書いてください")
    return rule


def _one(row: dict, most: dict) -> tuple[str, list]:
    """一つの所に基準を当てる：(超えた over・またぐ near・測れない blank・中 in, わけ)"""
    size, state, why = row.get("size") or {}, "in", []
    rank = {"in": 0, "blank": 1, "near": 2, "over": 3}
    for key, top in most.items():
        got = size.get(key)
        if got is None and key == "length" and "diameter" in size:          # 丸い物は、直径が長さ
            got = size["diameter"]
        if got is None and key == "length_mm" and "diameter_mm" in size:
            got = size["diameter_mm"]
        if got is None and key.startswith("area"):
            v = row.get("mm2") if key.endswith("mm2") else row.get("px")
            got = None if v is None else [v, .5 * v]          # 縁を測れなかった所の広さは、画素を数えただけ。大きく見込む
        if got is None:
            said = "blank"
        else:
            v, e = float(got[0]), 2 * float(got[1] or 0)
            said = "over" if v - e > top else "near" if v + e > top else "in"
        if said != "in":
            why.append({"what": key, "limit": top, "measured": None if got is None else [round(float(got[0]), 4), round(float(got[1] or 0), 4)], "state": said})
        state = max(state, said, key=rank.get)
    return state, why


def judge(got: dict, rule: dict) -> dict:
    """got：compare・past・mirror の答え（どの言語で書き出した JSON でもよい）。戻り値：verdict と、そのわけ（番号つき）"""
    rule = check(rule)
    if not isinstance(got, dict):
        raise CompareError("結果データ（compare・past・mirror が書き出した JSON）ではありません")
    out = {"name": rule.get("name", ""), "rule": rule, "over": [], "ask": [], "unsized": 0, "notes": []}
    said = got.get("verdict_id") or IDS.get(got.get("verdict"), "")
    if said == "identical":
        return {**out, "verdict": INSIDE}
    if said == "cannot_compare" or not isinstance(got.get("changes"), list):
        return {**out, "verdict": ASK, "notes": [phrase("比べられなかった：{0}", got.get("why", ""))]}
    most, sure = rule.get("most", {}), got["changes"]
    for rows, certain in ((sure, True), (got.get("maybe", []), False)):
        for r in rows:
            state, why = _one(r, most)
            if state == "over" and certain:
                out["over"].append({"no": r["no"], "why": why})
            elif state in ("over", "near") or state == "blank" and certain:
                out["ask"].append({"no": r["no"], "why": why, "certain": certain})
            elif state == "blank":                            # 弱い候補の、大きさが測れないだけの物まで全部渡すと、見る物だらけになる。数だけは知らせる
                out["unsized"] += 1
    if "count" in rule and len(sure) > rule["count"]:
        out["over"].append({"no": None, "why": [{"what": "count", "limit": rule["count"], "measured": [len(sure), 0], "state": "over"}]})
    seen = got.get("seen", 1.) * (1 - got.get("clipped", 0.))
    if seen < rule.get("seen", SEEN):
        out["notes"].append(phrase("画像の {0:.1%} は、写っていないか、白飛びか黒つぶれで、調べていない", 1 - seen))
    if got.get("more"):
        out["notes"].append("違う所が多過ぎて、全部は並べていない")
    out["verdict"] = OVER if out["over"] else ASK if out["ask"] or out["notes"] else INSIDE
    return out
