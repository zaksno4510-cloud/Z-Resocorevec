"""使い方：python -m zreso compare 基準 調べる絵 ／ things 絵 ／ follow 古い絵 … 新しい絵

終わりの番号（compare）：0 違いなし　1 違う所がある　2 比べられない・失敗
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, compare as C, ledger as L, normal as N, report as R, solid as S, view as V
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
    t = sub.add_parser("things", help="一枚（一つの立体）の中の物に番号を付けて測る")
    t.add_argument("ref")
    f = sub.add_parser("follow", help="古い順に並べて、同じ物を追う（変化の台帳）")
    f.add_argument("pictures", nargs="+")
    for q in (c, t, f):
        q.add_argument("-o", "--out", type=Path, help="答え（JSON）と図を入れるフォルダ")
    for q in (c, t, f, n):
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
        if getattr(a, "solid", False) or Path(path).is_dir():
            v = read_volume(path, a.spacing)
            v.unit = a.unit or v.unit
            return v
        return read(path, a.page, a.spacing, a.unit)
    try:
        if a.what == "compare":
            if a.solid or Path(a.test).is_dir():
                return _solid(a, load)
            ref, test, leave = load(a.ref), read(a.test, a.page, a.spacing, a.unit), None
            if a.leave:
                leave = read(a.leave).stored
                leave = (leave if leave.ndim == 2 else leave.max(-1)) > 0
            got = C.compare(ref, test, rules(a.field), leave)
            print(R.say_changes(got))
            _out(a, "比べた答え", got, [("比べた図.png", R.changes_picture(got, test)), ("差の色.png", R.colour_picture(got, test))])
            if a.out and got["_"].get("marks") is not None:
                V.save(got, ref, test, a.out / "見る画面.html")
                print(f"ブラウザで開くと、切り替えて見られる：{a.out / '見る画面.html'}")
            return {"同じ": 0, "違いは見つからない": 0, "違う所がある": 1}.get(got["verdict"], 2)
        if a.what == "normal":
            got = N.build([load(p) for p in a.pictures])
            N.save(got, a.out)
            print(f"正常 {got.count} 枚を覚えました → {a.out}")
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
