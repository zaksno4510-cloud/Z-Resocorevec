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

from . import __version__, compare as C, gap as G, ledger as L, mirror as I, motion as M, normal as N, past as P, report as R, sheet as H, solid as S, tree as E, view as V
from .read import ReadError, read
from .volume import Volume, read as read_volume

FIELDS = Path(__file__).parent / "fields"


def rules(name: str) -> C.Rules:
    path = Path(name) if name.endswith(".json") else FIELDS / f"{name}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ReadError(f"分野の決まり {name} がありません（ある物：{'・'.join(sorted(p.stem for p in FIELDS.glob('*.json')))}）") from None
    except json.JSONDecodeError as error:
        raise ReadError(f"{path.name}：JSON として読めません（{error}）") from None
    known = {f.name for f in dataclasses.fields(C.Rules)}
    odd = sorted(k for k in raw if k not in known | {"about"})
    if odd:
        raise ReadError(f"{path.name}：知らない決まりがあります（{'・'.join(odd)}）")
    got = C.Rules(**{k: v for k, v in raw.items() if k in known})
    if got.light not in ("fit", "keep") or not 0 < got.false_per_picture <= 10 or not 0 <= got.maybe_per_picture <= 100 or (got.least is not None and got.least < 0):
        raise ReadError(f"{path.name}：決まりの値が範囲の外です")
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


def _out(a, stem, data, pictures):
    if not a.out:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{stem}.json").write_text(json.dumps({"version": __version__, **_clean(data)}, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, p in pictures:
        R.save(a.out / name, p)
    print(f"書き出し：{a.out}")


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


def _sheet(a, got, ref, test) -> list:
    """シートを貼り、表と図にする"""
    if got["_"].get("marks") is None:
        return []
    try:
        lab = L.things_in(test)["labels"] if a.things else None
        H.add(got, ref, test, a.cell, lab)
    except ValueError as error:
        raise ReadError(str(error)) from None
    return [("シートの図.png", R.sheet_picture(got, test))]


def _solid(a, load) -> int:
    """立体どうしの比較"""
    if a.leave or str(a.ref).lower().endswith(".npz"):
        raise C.CompareError("立体では、比べない範囲（--leave）と正常の台帳は、まだ使えません")
    ref, test = load(a.ref), load(a.test)
    if not isinstance(ref, Volume):
        raise C.CompareError("立体と平面は比べられません。両方に、断面のフォルダを渡してください")
    got = S.compare(ref, test, rules(a.field))
    print(R.say_changes(got))
    drawn = got["_"].get("marks") is not None
    _out(a, "比べた答え", got, [("違う断面.png", R.solid_picture(got, test))] if drawn else [])
    if a.out and drawn:
        V.save_solid(got, ref, test, a.out / "見る画面.html")
        print(f"ブラウザで開くと、断面を送って見られる：{a.out / '見る画面.html'}")
    return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)


def main(argv=None) -> int:
    top = argparse.ArgumentParser(prog="zreso", description="画像の構造と変化を測る（分野を選ばない・AI なし）。診断や合否の判断はしない")
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(dest="what", required=True)
    c = sub.add_parser("compare", help="二枚の違う所を見つける")
    c.add_argument("ref", help="基準（前の絵・良品、または normal で作った台帳 .npz）")
    c.add_argument("test", help="調べる絵（今の絵）")
    c.add_argument("--field", default="general", help="分野の決まり（名前か JSON）")
    c.add_argument("--leave", help="比べない範囲の絵（黒でない所を比べない。調べる絵と同じ大きさ）")
    n = sub.add_parser("normal", help="正常な絵を何枚か覚えて、compare の基準（.npz）を作る")
    n.add_argument("pictures", nargs="+", help="同じ物を、同じ撮り方で撮った正常な絵（5 枚以上がおすすめ）")
    n.add_argument("-o", "--out", type=Path, required=True, help="書き出す台帳（名前.npz）")
    n.add_argument("--people", action="store_true", help="同じ物の撮り直しでなく、別の人たち（形が一つずつ違う物）の時。形のなだらかな違いを直して重ね、左右差も覚える（8 人以上がおすすめ）")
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
    for q in (c, u):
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
    f = sub.add_parser("follow", help="古い順に並べて、同じ物を追う（変化の台帳）")
    f.add_argument("pictures", nargs="+")
    for q in (c, i, u, m, e, g, t, f):
        q.add_argument("-o", "--out", type=Path, help="答え（JSON）と図を入れるフォルダ")
    for q in (c, i, u, m, e, g, t, f, n):
        q.add_argument("--spacing", type=float, help="画素の間隔 mm（ファイルに無い時）")
        q.add_argument("--unit", help="値の単位（ファイルに無い時）")
        q.add_argument("--page", type=int, help="何枚も入ったファイルの、何枚目か（0 から）")
    for q in (c, t, f):
        q.add_argument("--solid", action="store_true", help="立体として読む（断面のフォルダ・npy・複数枚の DICOM）")
    for q in (t, f):
        q.add_argument("--apart", type=float, default=5., help="雑音の何倍違えば別の物か（既定 5）")
    a = top.parse_args(argv)

    def load(path):
        if a.what == "compare" and str(path).lower().endswith(".npz"):
            return N.load(path)
        if a.what in ("past", "motion", "tree", "gap") and Path(path).is_dir():
            raise ReadError(f"{a.what} は平面の絵だけです。断面のフォルダどうしは compare で比べてください")
        if getattr(a, "solid", False) or Path(path).is_dir():
            v = read_volume(path, a.spacing)
            v.unit = a.unit or v.unit
            return v
        return read(path, a.page, a.spacing, a.unit)

    def left_out():
        if not a.leave:
            return None
        v = read(a.leave).stored
        return (v if v.ndim == 2 else v.max(-1)) > 0
    try:
        if a.what == "mirror":
            p = read(a.test, a.page, a.spacing, a.unit)
            got = I.compare(p, rules(a.field), left_out(), N.load(a.normals) if a.normals else None)
            print(R.say_changes(got))
            _out(a, "左右の答え", got, [("比べた図.png", R.changes_picture(got, p)), ("差の色.png", R.colour_picture(got, p))])
            if a.out and got["_"].get("marks") is not None:
                V.save(got, I.flip(p), p, a.out / "見る画面.html")
                print(f"ブラウザで開くと、切り替えて見られる：{a.out / '見る画面.html'}")
            return {"同じ": 0, "左右の違いは見つからない": 0, "左右で違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "compare":
            if a.solid or Path(a.test).is_dir():
                return _solid(a, load)
            ref, test = load(a.ref), read(a.test, a.page, a.spacing, a.unit)
            got = C.compare(ref, test, rules(a.field), left_out())
            laid = _sheet(a, got, ref, test)
            print(R.say_changes(got))
            _out(a, "比べた答え", got, [("比べた図.png", R.changes_picture(got, test)), ("差の色.png", R.colour_picture(got, test)), *laid])
            if a.out and got["_"].get("marks") is not None:
                V.save(got, ref, test, a.out / "見る画面.html")
                print(f"ブラウザで開くと、切り替えて見られる：{a.out / '見る画面.html'}")
            return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "past":
            series = [load(p) for p in a.pictures]
            if len({p.name for p in series}) < len(series):
                for p, path in zip(series, a.pictures):
                    p.name = str(path)
            got = P.compare(series, _days(a.when), rules(a.field))
            laid = _sheet(a, got, next((p for p in series if "times" in got and p.name == got["times"][0]["name"]), series[0]), series[-1])
            print(R.say_past(got))
            if a.out:
                strip = R.past_picture(got, got["_"]["stack"], series[-1].inverted) if "stack" in got["_"] else None
                _out(a, "流れの答え", got, [("差の色.png", R.colour_picture(got, series[-1])), *([("流れの図.png", strip)] if strip is not None else []), *laid])
                if got["_"].get("marks") is not None:
                    V.save(got, series[0], series[-1], a.out / "見る画面.html")
                    print(f"ブラウザで開くと、切り替えて見られる：{a.out / '見る画面.html'}")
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
            got = M.measure(ref, test, rules(a.field), still)
            print(R.say_motion(got))
            keep = {k: v for k, v in got.items() if not isinstance(v, np.ndarray)}
            keep["tiles"] = [{"at": [round(float(got[q][i, j]), 1) for q in "xy"], "move": [round(float(v), 3) for v in got["move"][i, j]], "error": [round(float(v), 3) for v in got["error"][i, j]], "moved": bool(got["moved"][i, j]),
                              "stretch": None if not np.isfinite(got["stretch"][i, j]) else [round(float(got["stretch"][i, j]), 4), round(float(got["stretch_error"][i, j]), 4)]} for i, j in np.argwhere(got["known"])]
            _out(a, "動きの答え", keep, [("動きの地図.png", R.motion_picture(got, test))])
            return 1 if got["parts"] else 0
        if a.what == "tree":
            test = load(a.test)
            got = E.tree(load(a.ref), test, rules(a.field), [load(p) for p in a.normal] if a.normal else None)
            print(R.say_tree(got))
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
            got = G.measure(ref, test, rules(a.field), lines, a.band)
            print(R.say_gaps(got))
            _out(a, "間隔の答え", got, [("間隔の図.png", R.gaps_picture(got, test or ref))])
            return int(any(q["history"] in ("広がった", "狭くなった") for q in got["gaps"]))
        if a.what == "normal":
            got = N.build([load(p) for p in a.pictures], people=a.people, thing=a.thing)
            N.save(got, a.out)
            print(f"正常 {got.count} {'人' if a.people else '枚'}を覚えました" + (f"（左右差は {len(got.gaps)} 人分）" if got.gaps is not None else "") + f" → {a.out}")
            for note in got.notes:
                print(f"注意：{note}")
            return 0
        if a.what == "things":
            p = load(a.ref)
            got = L.things_in(p, a.apart)
            print(R.say_things(got["rows"], got["left_out"], got["labels"].ndim, p.unit))
            _out(a, "物の一覧", {"unit": p.unit, "spacing_mm": p.spacing, "noise": got["noise"], "things": got["rows"], "left_out": got["left_out"], "notes": p.notes},
                 [("物の番号.png", R.things_picture(got["values"], got["labels"], getattr(p, "inverted", False), {r["no"] for r in got["rows"] if r["edge"]}))])
            return 0
        series = [load(p) for p in a.pictures]
        book = L.follow(series, None if len({p.name for p in series}) == len(series) else [str(p) for p in a.pictures], a.apart)
        print(R.say_ledger(book))
        edge = {e["no"] for e in book["things"] if e["rows"][0]["edge"]}
        _out(a, "変化の台帳", book, [(f"番号_{k + 1:02d}.png", R.things_picture(L._grey(p)[0], t["_labels"], getattr(p, "inverted", False), edge)) for k, (p, t) in enumerate(zip(series, book["times"]))])
        return 0
    except (ReadError, C.CompareError, L.LedgerError) as error:
        print(f"できません：{error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"できません：{error.filename}（{error.strerror}）", file=sys.stderr)
        return 2
