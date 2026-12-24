"""使い方：python -m zreso compare 基準 調べる絵 ／ mirror 絵 ／ past 古い絵 … 今の絵 ／ motion 前の絵 今の絵 ／ things 絵 ／ follow 古い絵 … 新しい絵

終わりの番号（compare・mirror・past）：0 違いなし　1 違う所がある　2 比べられない・失敗
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, align as AL, compare as C, gap as G, gate as J, ledger as L, look as LO, mirror as I, motion as M, normal as N, palette as PL, past as P, report as R, sheet as H, solid as S, square as Q, tree as E, view as V, say as W
from .shots import pile
from .read import ReadError, read, shrink
from .volume import Volume, read as read_volume
from .say import phrase, phrases

FIELDS = Path(__file__).parent / "fields"


def rules(name: str) -> C.Rules:
    path = Path(name) if name.endswith(".json") else FIELDS / phrase("{0}.json", name)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ReadError(phrase("分野の決まり {0} がありません（ある物：{1}）", name, phrases('・', sorted(p.stem for p in FIELDS.glob('*.json'))))) from None
    except json.JSONDecodeError as error:
        raise ReadError(phrase("{0}：JSON として読めません（{1}）", path.name, error)) from None
    known = {f.name for f in dataclasses.fields(C.Rules)}
    odd = sorted(k for k in raw if k not in known | {"about"})
    if odd:
        raise ReadError(phrase("{0}：知らない決まりがあります（{1}）", path.name, phrases('・', odd)))
    got = C.Rules(**{k: v for k, v in raw.items() if k in known})
    if got.light not in ("fit", "keep") or not 0 < got.false_per_picture <= 10 or not 0 <= got.maybe_per_picture <= 100 or (got.least is not None and got.least < 0):
        raise ReadError(phrase("{0}：決まりの値が範囲の外です", path.name))
    return got


def _clean(v):
    """JSON に書ける形へ。配列（"_" で始まる物）は落とす。"""
    if isinstance(v, dict):
        return {k: _clean(w) for k, w in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_clean(w) for w in v]
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


LANG = "ja"                               # 答えを出す言葉。main が決める


def _tell(v, **more) -> None:
    print(W.to(LANG, v), **more)


def _name(name: str) -> str:
    """書き出すファイルの名前"""
    return W.to(LANG, name)


def _speak(parser) -> None:
    """命令の説明も、同じ言葉で"""
    for p in (parser, *(q for a in parser._actions if isinstance(a, argparse._SubParsersAction) for q in a.choices.values())):
        p.description = p.description and W.to(LANG, p.description)
        for a in p._actions:
            a.help = a.help and W.to(LANG, a.help)
            for c in getattr(a, "_choices_actions", []):
                c.help = c.help and W.to(LANG, c.help)


def _out(a, stem, data, pictures):
    if not a.out:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if "changes" in data:                                    # 種類ごとの番号（見る画面と同じ分け方）
        data = {**data, "sorts": R.sorts(data)}
    (a.out / f"{_name(stem)}.json").write_text(json.dumps({"version": __version__, "language": LANG, **W.to(LANG, W.ids(_clean(data)))}, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, p in pictures:
        R.save(a.out / _name(name), p)
    _tell(phrase("書き出し：{0}", a.out))


def _days(words) -> list | None:
    """日付（2024-05-01）か数。日付なら、日数に直す"""
    if not words:
        return None
    try:
        return [float(w) for w in words]
    except ValueError:
        pass
    try:
        return [datetime.date.fromisoformat(w).toordinal() for w in words]
    except ValueError:
        raise ReadError("日付は 2024-05-01 の形か、数（日数）で書いてください") from None


def _sheet(a, got, ref, test, own=False) -> list:
    """シートを貼り、表と図にする。own：前の絵でなく、調べる絵そのものに貼る（左右の比較）"""
    if got["_"].get("marks") is None:
        return []
    try:
        lab = L.things_in(test)["labels"] if a.things else None
        x = got["_"]
        mine = {**got, "_": {**x, "laid": AL.Laid(np.eye(2, 3), "そのまま", 0., 1.), "base": x["marks"].shape}} if own else got
        H.add(mine, ref, test, a.cell, lab)
        if own:
            got.update({k: mine[k] for k in ("cells", "sheet")})
            x["cells"] = mine["_"]["cells"]
    except ValueError as error:
        raise ReadError(error.args[0]) from None
    return [("シートの図.png", R.sheet_picture(got, test))]


def _solid(a, load) -> int:
    """立体どうしの比較"""
    if a.more:
        raise C.CompareError("続けて撮った絵（--more）は、立体にはまだ使えません")
    if a.leave or str(a.ref).lower().endswith(".npz"):
        raise C.CompareError("立体では、比べない範囲（--leave）と正常の台帳は、まだ使えません")
    ref, test = load(a.ref), load(a.test)
    if not isinstance(ref, Volume):
        raise C.CompareError("立体と平面は比べられません。両方に、断面のフォルダを渡してください")
    got = S.compare(ref, test, rules(a.field))
    _tell(R.say_changes(got))
    drawn = got["_"].get("marks") is not None
    _out(a, "比べた答え", got, [("違う断面.png", R.solid_picture(got, test))] if drawn else [])
    if a.out and drawn:
        V.save_solid(got, ref, test, a.out / _name("見る画面.html"), LANG)
        _tell(phrase("ブラウザで開くと、断面を送って見られる：{0}", a.out / _name('見る画面.html')))
    return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)


def main(argv=None) -> int:
    top = argparse.ArgumentParser(prog="zreso", description="画像の構造と変化を測る（分野を選ばない・AI なし）。診断や合否の判断はしない")
    top.add_argument("--version", action="version", version=__version__)
    top.add_argument("--lang", choices=W.languages(), help="答えの言葉（ja・en）。書かなければ、この機械の言葉")
    sub = top.add_subparsers(dest="what", required=True)
    c = sub.add_parser("compare", help="二枚の違う所を見つける")
    c.add_argument("ref", help="基準（前の絵・良品、または normal で作った台帳 .npz）")
    c.add_argument("test", help="調べる絵（今の絵）")
    c.add_argument("--more", nargs="+", default=[], metavar="IMAGE", help="調べる物を、続けて撮り直した絵。重ねて平均し、雑音に埋もれた弱い傷を見やすくする（4 枚で雑音は半分）")
    c.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    c.add_argument("--leave", help="比べない範囲の絵（黒でない所を比べない。調べる絵と同じ大きさ）")
    n = sub.add_parser("normal", help="正常な絵を何枚か覚えて、compare の基準（.npz）を作る")
    n.add_argument("pictures", nargs="+", help="同じ物を、同じ撮り方で撮った正常な絵（5 枚以上がおすすめ）")
    n.add_argument("-o", "--out", type=Path, required=True, help="書き出す台帳（名前.npz）")
    n.add_argument("--people", action="store_true", help="同じ物の撮り直しでなく、別の人たち（形が一つずつ違う物）の時。形のなだらかな違いを直して重ね、左右差も覚える（8 人以上がおすすめ）")
    n.add_argument("--shrink", type=float, metavar="RATIO", help="この倍に縮めて比べ、見つけた所だけを元の大きさで見直す（例 0.4。大きな色の写真に。良品 5 枚以上）。比べる絵は、自動で同じだけ縮む")
    n.add_argument("--thing", action="store_true", help="物の上だけを見る。台や布（良品どうしで模様がそろわず、絵の縁につながる所）は比べない。何割を見ていないかは、答えに必ず書く")
    i = sub.add_parser("mirror", help="左右の比較：一枚の絵を左右に返して重ね、左右で違う所を見つける（過去の絵が無くても使える）")
    i.add_argument("test", help="左右がそろった物（体の正面など）の絵")
    i.add_argument("--normals", help="normal --people で作った台帳（.npz）。正常な人にもある左右差は、違いに数えない")
    i.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    i.add_argument("--leave", help="比べない範囲の絵（黒でない所を比べない。同じ大きさ）")
    u = sub.add_parser("past", help="同じ物を何度も撮った絵を全部使い、今だけ・途中から・少しずつの変化を見つける")
    u.add_argument("pictures", nargs="+", help="古い順。最後が今の絵（3 枚以上がおすすめ）")
    u.add_argument("--when", nargs="+", help="撮った日（2024-05-01）か日数を、絵と同じ数だけ")
    u.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    for q in (c, u, i):
        q.add_argument("--cell", type=float, help="シートのマスの大きさ（px。間隔が分かる時は mm）。書かなければ、長い辺をおよそ 16 に分ける")
        q.add_argument("--things", action="store_true", help="シートの表に、今の絵の物の番号も入れる（少し時間がかかる）")
    m = sub.add_parser("motion", help="動きの地図：どこが・どちらへ・何 px 動いたか")
    m.add_argument("ref", help="前の絵")
    m.add_argument("test", help="今の絵")
    m.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    m.add_argument("--still", help="動かない所（基準点）の枠 x,y,幅,高さ（今の絵の画素）")
    e = sub.add_parser("tree", help="階層の番号：物の動き・太り・回りを差し引いて、その物の上の変化を見る")
    e.add_argument("ref", help="前の絵")
    e.add_argument("test", help="今の絵")
    e.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    e.add_argument("--normal", nargs="+", help="変わっていないと分かっている絵（3 枚以上）。物ごとの、いつもの範囲を作る")
    g = sub.add_parser("gap", help="間隔：物の縁から、となりの物の縁まで。二枚なら、広がったか狭くなったか")
    g.add_argument("ref", help="前の絵（一枚だけ測る時も、ここ）")
    g.add_argument("test", nargs="?", help="今の絵")
    g.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    g.add_argument("--line", action="append", metavar="x1,y1,x2,y2", help="測る場所。前の絵の上で、片方の物の中から、もう片方の物の中まで。何本でも")
    g.add_argument("--band", type=float, default=16., help="線の幅（px。既定 16）。この中の、いちばん狭い所と平均を測る")
    t = sub.add_parser("things", help="一枚（一つの立体）の中の物に番号を付けて測る")
    t.add_argument("ref")
    o = sub.add_parser("look", help="いくつもの見方（モード）を一度に動かし、どの見方で見えたかを付けて並べる")
    o.add_argument("test", help="調べる絵（今の絵）")
    o.add_argument("--before", nargs="+", default=[], metavar="IMAGE", help="同じ所を前に撮った絵（古い順）")
    o.add_argument("--normal", metavar="NPZ", help="normal で作った良品の台帳（.npz）")
    o.add_argument("--more", nargs="+", default=[], metavar="IMAGE", help="調べる物を、続けて撮り直した絵。重ねて平均する")
    o.add_argument("--mode", default="auto", help="auto＝渡した物に合わせて選ぶ（既定）、all＝動かせる物を全部、または before,goods,tint,part,past,line,mirror,base から , で並べて選ぶ")
    o.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    k = sub.add_parser("colour", help="一枚の色の写真を、下地の色と、その上に乗った色に分ける（皮膚・臓器など、同じ場所の良品が無い物）")
    k.add_argument("ref")
    k.add_argument("--before", metavar="IMAGE", help="同じ所を前に撮った絵。重ねて、同じ場所の線（血管・ひび・配線など）の太さを比べる")
    j = sub.add_parser("judge", help="測った答え（JSON）に、自分で決めた基準を当てる。解析はやり直さない")
    j.add_argument("answer", type=Path, help="compare・past・mirror が書き出した答えの JSON")
    j.add_argument("rule", type=Path, help='基準の JSON。例：{"name": "3 mm まで", "most": {"length_mm": 3}, "seen": 0.95}')
    j.add_argument("-o", "--out", type=Path, help="答え（JSON）を入れるフォルダ")
    w = sub.add_parser("app", help="画面を開く：ブラウザで、絵を置いて調べる。この機械の中だけで動き、外へは何も送らない")
    w.add_argument("--home", type=Path, help="答えと台帳を残すフォルダ（既定は、使う人のフォルダの Z-Resocorevec）")
    w.add_argument("--port", type=int, default=0, help="使う番号（既定は、空いている番号）")
    w.add_argument("--no-open", action="store_true", help="ブラウザを自分では開かない")
    f = sub.add_parser("follow", help="古い順に並べて、同じ物を追う（変化の台帳）")
    f.add_argument("pictures", nargs="+")
    for q in (c, m, e, g):
        q.add_argument("--points", nargs=8, metavar="x,y", help="自動で重ならない時：同じ四つの角などの場所を、前の絵で四つ、続けて今の絵で同じ順に四つ")
    for q in (m, e, g):
        q.add_argument("--straighten", action="store_true", help="撮った向きの違い（斜め）を先に直す。物が一方向に伸びた変化も一緒に消える事があるので、頼まれた時だけ")
    u.add_argument("--leave", help="比べない範囲の絵（黒でない所を比べない。最後の絵と同じ大きさ）")
    for q in (c, i, u, m, e, g, t, f, k, o):
        q.add_argument("-o", "--out", type=Path, help="答え（JSON）と図を入れるフォルダ")
    for q in (c, i, u, m, e, g, t, f, n, k, o):
        q.add_argument("--spacing", type=float, help="画素の間隔 mm（ファイルに無い時）")
        q.add_argument("--unit", help="値の単位（ファイルに無い時）")
        q.add_argument("--page", type=int, help="何枚も入ったファイルの、何枚目か（0 から）")
    for q in (c, t, f):
        q.add_argument("--solid", action="store_true", help="立体として読む（断面のフォルダ・npy・複数枚の DICOM）")
    for q in (t, f):
        q.add_argument("--apart", type=float, default=5., help="雑音の何倍違えば別の物か（既定 5）")
    global LANG
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--lang")
    LANG = W.pick(first.parse_known_args(argv)[0].lang)
    _speak(top)
    a = top.parse_args(argv)

    def load(path):
        if a.what == "compare" and str(path).lower().endswith(".npz"):
            return N.load(path)
        if a.what in ("past", "motion", "tree", "gap") and Path(path).is_dir():
            raise ReadError(phrase("{0} は平面の絵だけです。断面のフォルダどうしは compare で比べてください", a.what))
        if getattr(a, "solid", False) or Path(path).is_dir():
            v = read_volume(path, a.spacing)
            v.unit = a.unit or v.unit
            return v
        return read(path, a.page, a.spacing, a.unit)

    def before(ref, test):
        """前の絵を、今の絵の見え方へ先に置き直す（頼まれた時だけ）"""
        if a.points:
            try:
                p, q = ([tuple(float(v) for v in w.split(",")) for w in many] for many in (a.points[:4], a.points[4:]))
            except ValueError:
                p = q = []
            return Q.by_points(ref, test, p, q)
        return Q.by_itself(ref, test, rules(a.field)) if getattr(a, "straighten", False) else ref

    def left_out():
        if not a.leave:
            return None
        v = read(a.leave).stored
        return (v if v.ndim == 2 else v.max(-1)) > 0
    try:
        if a.what == "mirror":
            p = read(a.test, a.page, a.spacing, a.unit)
            got = I.compare(p, rules(a.field), left_out(), N.load(a.normals) if a.normals else None)
            laid = _sheet(a, got, p, p, own=True)
            _tell(R.say_changes(got))
            _out(a, "左右の答え", got, [("比べた図.png", R.changes_picture(got, p)), ("差の色.png", R.colour_picture(got, p)), *laid])
            if a.out and got["_"].get("marks") is not None:
                V.save(got, I.flip(p), p, a.out / _name("見る画面.html"), LANG)
                _tell(phrase("ブラウザで開くと、切り替えて見られる：{0}", a.out / _name('見る画面.html')))
            return {"同じ": 0, "左右の違いは見つからない": 0, "左右で違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "compare":
            if a.solid or Path(a.test).is_dir():
                return _solid(a, load)
            ref, test = load(a.ref), pile([read(p, a.page, a.spacing, a.unit) for p in (a.test, *a.more)])
            ref = before(ref, test)
            got = C.compare(ref, test, rules(a.field), left_out())
            laid = _sheet(a, got, ref, test)
            _tell(R.say_changes(got))
            _out(a, "比べた答え", got, [("比べた図.png", R.changes_picture(got, test)), ("差の色.png", R.colour_picture(got, test)), *laid])
            if a.out and got["_"].get("marks") is not None:
                V.save(got, ref, test, a.out / _name("見る画面.html"), LANG)
                _tell(phrase("ブラウザで開くと、切り替えて見られる：{0}", a.out / _name('見る画面.html')))
            return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "look":
            test = pile([read(p, a.page, a.spacing, a.unit) for p in (a.test, *a.more)])
            before, book = [read(p, a.page, a.spacing, a.unit) for p in a.before], N.load(a.normal) if a.normal else None
            got = LO.look(test, before, book, a.mode, rules(a.field))
            _tell(R.say_look(got))
            _out(a, "見た答え", got, [("見た図.png", R.look_picture(got, test)), ("群の色分け.png", R.groups_picture(got, test))])
            return {"違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "app":
            from .app import main as show
            return show(a.home, a.port, LANG, not a.no_open)
        if a.what == "judge":
            try:
                got = J.judge(json.loads(a.answer.read_text(encoding="utf-8")), J.read(a.rule))
            except json.JSONDecodeError as error:
                raise ReadError(phrase("{0}：JSON として読めません（{1}）", a.answer.name, error)) from None
            _tell(R.say_judge(got))
            _out(a, "基準の答え", got, [])
            return {J.INSIDE: 0, J.OVER: 1}.get(got["verdict"], 2)
        if a.what == "colour":
            p = read(a.ref, a.page, a.spacing, a.unit)
            old = read(a.before, a.page, a.spacing, a.unit) if a.before else None
            got = PL.together(old, p) if old else PL.answer(p)
            _tell(R.say_colour(got))
            _out(a, "色の答え", got, [("乗った色の図.png", R.tint_picture(got, p)), ("近くと違う色の図.png", R.tint_picture(got, p, "near")), *([("線の太さの変化.png", R.ages_picture(got, p))] if old else [])])
            return 1 if got["spots"] or got["near"]["spots"] else 0
        if a.what == "past":
            series = [load(p) for p in a.pictures]
            if len({p.name for p in series}) < len(series):
                for p, path in zip(series, a.pictures):
                    p.name = str(path)
            got = P.compare(series, _days(a.when), rules(a.field), left_out())
            laid = _sheet(a, got, next((p for p in series if "times" in got and p.name == got["times"][0]["name"]), series[0]), series[-1])
            _tell(R.say_past(got))
            if a.out:
                strip = R.past_picture(got, got["_"]["stack"], series[-1].inverted) if "stack" in got["_"] else None
                _out(a, "流れの答え", got, [("差の色.png", R.colour_picture(got, series[-1])), *([("流れの図.png", strip)] if strip is not None else []), *laid])
                if got["_"].get("marks") is not None:
                    V.save(got, series[0], series[-1], a.out / _name("見る画面.html"), LANG)
                    _tell(phrase("ブラウザで開くと、切り替えて見られる：{0}", a.out / _name('見る画面.html')))
            return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "motion":
            ref, test, still = load(a.ref), load(a.test), None
            if a.still:
                try:
                    x, y, w, h = (int(v) for v in a.still.split(","))
                except ValueError:
                    raise ReadError("--still は x,y,幅,高さ の四つの数です") from None
                still = np.zeros(test.stored.shape[:2], bool)
                still[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = True
            ref = before(ref, test)
            got = M.measure(ref, test, rules(a.field), still)
            _tell(R.say_motion(got))
            keep = {k: v for k, v in got.items() if not isinstance(v, np.ndarray)}
            keep["tiles"] = [{"at": [round(float(got[q][i, j]), 1) for q in "xy"], "move": [round(float(v), 3) for v in got["move"][i, j]], "error": [round(float(v), 3) for v in got["error"][i, j]], "moved": bool(got["moved"][i, j]),
                              "stretch": None if not np.isfinite(got["stretch"][i, j]) else [round(float(got["stretch"][i, j]), 4), round(float(got["stretch_error"][i, j]), 4)]} for i, j in np.argwhere(got["known"])]
            _out(a, "動きの答え", keep, [("動きの地図.png", R.motion_picture(got, test))])
            return 1 if got["parts"] else 0
        if a.what == "tree":
            test = load(a.test)
            got = E.tree(before(load(a.ref), test), test, rules(a.field), [load(p) for p in a.normal] if a.normal else None)
            _tell(R.say_tree(got))
            _out(a, "階層の答え", got, [("階層の図.png", R.tree_picture(got, test))])
            return int(any(n["history"][0] not in ("同じ", E.NOT_LAID, E.UNCLEAR) for n in got["nodes"][1:]))
        if a.what == "gap":
            lines = None
            if a.line:
                try:
                    lines = [tuple(float(v) for v in q.split(",")) for q in a.line]
                except ValueError:
                    lines = [()]
                if any(len(q) != 4 for q in lines):
                    raise ReadError("--line は x1,y1,x2,y2 の四つの数です")
            ref, test = load(a.ref), load(a.test) if a.test else None
            ref = before(ref, test) if test else ref
            got = G.measure(ref, test, rules(a.field), lines, a.band)
            _tell(R.say_gaps(got))
            _out(a, "間隔の答え", got, [("間隔の図.png", R.gaps_picture(got, test or ref))])
            return int(any(q["history"] in ("広がった", "狭くなった") for q in got["gaps"]))
        if a.what == "normal":
            got = N.build([shrink(load(p), a.shrink) if a.shrink else load(p) for p in a.pictures], people=a.people, thing=a.thing)
            N.save(got, a.out)
            _tell(phrase("正常 {0} {1}を覚えました", got.count, '人' if a.people else '枚') + (phrase("（左右差は {0} 人分）", len(got.gaps)) if got.gaps is not None else "") + phrase(" → {0}", a.out))
            for note in got.notes:
                _tell(phrase("注意：{0}", note))
            return 0
        if a.what == "things":
            p = load(a.ref)
            got = L.things_in(p, a.apart)
            _tell(R.say_things(got["rows"], got["left_out"], got["labels"].ndim, p.unit))
            _out(a, "物の一覧", {"unit": p.unit, "spacing_mm": p.spacing, "noise": got["noise"], "things": got["rows"], "left_out": got["left_out"], "notes": p.notes},
                 [("物の番号.png", R.things_picture(got["values"], got["labels"], getattr(p, "inverted", False), {r["no"] for r in got["rows"] if r["edge"]}))])
            return 0
        series = [load(p) for p in a.pictures]
        book = L.follow(series, None if len({p.name for p in series}) == len(series) else [str(p) for p in a.pictures], a.apart)
        _tell(R.say_ledger(book))
        edge = {e["no"] for e in book["things"] if e["rows"][0]["edge"]}
        _out(a, "変化の台帳", book, [(phrase("番号_{0:02d}.png", k + 1), R.things_picture(L._grey(p)[0], t["_labels"], getattr(p, "inverted", False), edge)) for k, (p, t) in enumerate(zip(series, book["times"]))])
        return 0
    except (ReadError, C.CompareError, L.LedgerError) as error:
        _tell(phrase("できません：{0}", error), file=sys.stderr)
        return 2
    except OSError as error:
        _tell(phrase("できません：{0}（{1}）", error.filename, error.strerror), file=sys.stderr)
        return 2
