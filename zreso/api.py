"""ほかのソフトに組み込む時の、決まった呼び出し口。ここの名前と、答えの項目の名前は、版が変わっても勝手に変えない。

    from zreso import api
    book = api.learn([絵, 絵, …])                       # 良品の台帳
    got = api.inspect(今の絵, normal=book, spacing_mm=.1)
    api.judge(got, {"most": {"length_mm": 3}})         # 基準は、組み込む側が決める

絵は、ファイルの場所か numpy の配列（高さ, 幅[, 赤・緑・青]。16 bit・小数もそのまま）。答えは、JSON にそのまま書ける辞書だけ。
解析は、合格・不合格を決めない。比べられない時は、例外でなく status が "cannot_compare" の答えを返す（黙って「違い無し」にしない）。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__, alone as ON, bundle as BU, compare as C, gate as J, names as NA, normal as N, report as R, say as W, square as Q
from .fields import rules as read_rules
from .read import Picture, ReadError, holes, read, shrink

SCHEMA = 1                                # 答えの形の番号。項目を足しても変えず、意味や名前を変える時だけ上げる
STATUS = {"同じ": "no_difference", "違いは見つからない": "no_difference", "違う所がある": "different"}
Error = (ReadError, C.CompareError)       # 絵が読めない・頼み方が違う時に出る例外


def picture(image, spacing_mm: float | None = None, limits: tuple | None = None, name: str = "") -> Picture:
    """ファイルの場所か配列 → 絵。limits：その機械の値の下と上の端（振り切れを見分けるため。8・16 bit の配列なら、書かなくてよい）"""
    if isinstance(image, Picture):
        return image
    if isinstance(image, (str, Path)):
        return read(image, spacing=spacing_mm)
    if spacing_mm is not None and not spacing_mm > 0:
        raise ReadError("1 画素の大きさは、0 より大きい数（mm）です")
    v = np.asarray(image)
    if v.dtype.kind not in "uif" or v.ndim not in (2, 3) or v.ndim == 3 and v.shape[2] != 3 or 0 in v.shape:
        raise ReadError("配列は、高さ×幅（灰）か、高さ×幅×3（赤・緑・青）の数です")
    if limits is None and v.dtype.kind == "u" and v.dtype.itemsize <= 2:
        limits = (0, int(np.iinfo(v.dtype).max))
    return Picture(v, name=name, limits=limits, missing=holes(v), spacing=(float(spacing_mm),) * 2 if spacing_mm else None, colours="色" if v.ndim == 3 else "灰")


def learn(goods, spacing_mm: float | None = None, shrink_to: float | None = None, object_only: bool = False) -> Picture:
    """良品を何枚か → 良品データ。save・load で、ファイルに残せる。object_only は、物の上だけを見る時（台や布は「比べていない所」になる）"""
    pics = [picture(p, spacing_mm, name=f"good_{k + 1}") for k, p in enumerate(goods)]
    return N.build([shrink(p, shrink_to) if shrink_to else p for p in pics], thing=object_only)


save, load = N.save, N.load


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(w) for k, w in v.items() if k != "_"}
    if isinstance(v, (list, tuple)):
        return [_plain(w) for w in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def inspect(image, before=None, normal: Picture | None = None, alone: str | None = None, spacing_mm: float | None = None, field: str = "general", ignore=None, lang: str = "en", masks: bool = False, points: tuple | None = None, names=None, **rules) -> dict:
    """今の絵を、前の絵（before）か良品の台帳（normal）と比べる。どちらも無い時は、一枚の中だけを見る（alone="auto"。並んだ仲間とくらべる "peers"、なめらかな面の "plain" も選べる）。

    field：分野の決まりの名前（general・watch・xray・cel・values）。ignore：比べない所（真偽の配列）。lang：文の言葉だけが変わり、項目と数は変わらない。
    points：自動で重ならない時に、同じ四つの角などの場所（(前の絵の四つ, 今の絵の四つ)。(右, 下) を同じ順に。台帳なら、一枚目の良品での場所）。
    names：部品の名前と場所。[(名前, x, y, 幅, 高さ), …]（前の絵か、一枚目の良品の画素）か、CSV の場所。findings の names・near と、parts（部品ごとの表）が付く。
    rules：決まりを一つずつ変える（例 maybe_per_picture=5）。masks：真なら masks に、所の番号の絵（numpy。0 は違い無し）と、比べた所の絵を付ける。
    答え：schema・version・status（different・no_difference・cannot_compare）・findings（certain：確かか、弱い候補か）・seen・clipped・notes ほか
    bundles：同じ所の findings をまとめた表（no・rows・lead・sort）。人に見せる件数は、こちらを使うと読みやすい。findings の行は減らない"""
    if sum(q is not None for q in (before, normal, alone)) != 1:
        raise C.CompareError("before（前の画像）・normal（良品データ）・alone（一枚だけ）の、どれか一つを渡してください")
    names = None if names is None else NA.read(names) if isinstance(names, (str, Path)) else NA.check(list(names))
    now = picture(image, spacing_mm, name="now")
    try:
        said = replace(read_rules(field), **rules)
    except TypeError:
        raise C.CompareError("その種類はありません") from None
    ignore = None if ignore is None else np.asarray(ignore, bool)
    if alone is not None:
        got = ON.compare(now, said, alone, ignore)
    else:
        ref, laid = normal if normal is not None else picture(before, spacing_mm, name="before"), None
        if points is not None:
            ref, laid = Q.start(ref, now, *points, said)
        got = C.compare(ref, now, said, ignore, laid)
    if names:
        NA.add(got, names)
    BU.add(got, R.sorts(got))
    out = _plain(W.to(lang, W.ids({k: v for k, v in got.items() if k not in ("_", "changes", "maybe", "eased")})))
    rows = [{**_plain(W.to(lang, W.ids(r))), "certain": sure} for sure, many in ((True, got.get("changes", [])), (False, got.get("maybe", []))) for r in many]
    answer = {"schema": SCHEMA, "engine": "Z-Resocorevec", "version": __version__, "status": STATUS.get(got["verdict"], "cannot_compare"), "findings": rows, **out}
    if masks and got["_"].get("marks") is not None:
        answer["masks"] = {"findings": got["_"]["marks"].astype(np.int32), "compared": np.asarray(got["_"]["see"], bool)}
    return answer


def judge(answer: dict, rule: dict, lang: str = "en") -> dict:
    """inspect の答えに、使う側の基準を当てる。result：within_limits・over_limits・needs_a_person"""
    rows = answer.get("findings", [])
    got = J.judge({**answer, "verdict_id": {"cannot_compare": "cannot_compare"}.get(answer["status"], answer.get("verdict_id")), "changes": [r for r in rows if r["certain"]], "maybe": [r for r in rows if not r["certain"]]}, rule)
    return {"result": W.IDS[got["verdict"]], **_plain(W.to(lang, {k: got[k] for k in ("over", "ask", "unsized", "notes")}))}
