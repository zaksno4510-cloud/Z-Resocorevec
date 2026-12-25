"""言葉：言語を替えても、答えは変わらない。訳の抜けがあれば、ここで分かる。"""
from __future__ import annotations

import ast
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import zreso
from zreso import report as R, say as W
from zreso.cli import main

HOME = Path(zreso.__file__).parent
JA = re.compile("[ぁ-んァ-ヶ一-龥]")


def _texts() -> set:
    """プログラムの中の、日本語の文（説明書きのほか全部）"""
    out = set()
    for path in HOME.glob("*.py"):
        if path.name == "say.py":
            continue
        tree, about = ast.parse(path.read_text(encoding="utf-8")), set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr):
                about.add(id(n.body[0].value))
        out |= {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in about and JA.search(n.value)}
    page = (HOME / "view.html").read_text(encoding="utf-8")
    top, code = page.split("<script>")
    app, more = re.sub(r"<option.*?</option>", "", (HOME / "app.html").read_text(encoding="utf-8")).split("<script>")
    out |= {q for q in re.findall(r"'([^'\n]*)'", re.sub(r"/\*.*?\*/", "", more, flags=re.S)) if JA.search(q)}              # 画面の入口では、日本語の文は全部 t() を通る
    return out | set(re.findall(r"\bt\('([^']+)'", code)) | {m.strip() for m in re.findall(r">([^<>]+)<", top + app) if JA.search(m)}


@pytest.mark.parametrize("lang", [k for k in W.languages() if k != "ja"])
def test_nothing_is_left_untranslated(lang):
    book, texts = W.words(lang), _texts()
    assert len(texts) > 400 and not sorted(texts - set(book))
    for form, said in book.items():                          # 数や名前の入る所が、一つも抜けていない
        assert sorted(re.findall(r"\{(\d+)", form)) == sorted(re.findall(r"\{(\d+)", said)), form
    assert not [v for v in book.values() if JA.search(v)]


def test_say():
    a = W.phrase("位置：{0}", "重ねた") + W.phrase("（{0} か所）", 3)
    assert a == "位置：重ねた（3 か所）" and W.to("ja", a) == a and W.to("en", a) == "Position: aligned (3 places)"
    assert W.to("en", pickle.loads(pickle.dumps(a))) == W.to("en", a)
    assert W.to("en", "正常が 4 枚と少ないので、場所ごとの揺れはまだ粗い") == "There are only 4 normal images, so the spread at each place is still rough"        # 台帳から読み戻した文
    assert W.to("en", {"kind": "増えた", "name": "画像（1）.png", "v": [1, None]}) == {"kind": "added", "name": "画像（1）.png", "v": [1, None]}
    assert W.ids({"changes": [{"kind": "増えた"}]}) == {"changes": [{"kind": "増えた", "kind_id": "added"}]}
    assert set(W.IDS) <= set(W.words("en"))


def test_the_answer_is_the_same_in_every_language(tmp_path, capsys):
    r = np.random.default_rng(3)
    a, b = np.float32(r.normal(100, 2, (160, 200))), np.float32(r.normal(100, 2, (160, 200)))
    b[60:70, 80:92] += 25
    np.save(tmp_path / "a.npy", a)
    np.save(tmp_path / "b.npy", b)
    got = {}
    for lang, name in (("ja", "結果データ.json"), ("en", "comparison.json")):
        assert main(["--lang", lang, "compare", str(tmp_path / "a.npy"), str(tmp_path / "b.npy"), "-o", str(tmp_path / lang)]) == 1
        got[lang] = json.loads((tmp_path / lang / name).read_text(encoding="utf-8"))
    said = capsys.readouterr().out

    def bare(v, key=""):                                     # 言葉を抜いて、数と、言語によらない名前だけに
        if isinstance(v, dict):
            return {k: bare(w, k) for k, w in v.items() if k != "language"}
        if isinstance(v, list):
            return [bare(w, key) for w in v]
        return v if not isinstance(v, str) or key.endswith("_id") else "文"
    assert bare(got["ja"]) == bare(got["en"]) and got["en"]["verdict_id"] == "different" and got["en"]["changes"][0]["kind_id"] == "added"
    assert not JA.search(json.dumps(got["en"], ensure_ascii=False)) and not JA.search(said[said.index("Result"):])
    assert set(got["en"]["sorts"]) == set(R.SORTS) - {"usual"}
    assert (tmp_path / "en/results.html").exists()


def test_help_speaks_too(capsys):
    with pytest.raises(SystemExit):
        main(["--lang", "en", "compare", "--help"])
    assert not JA.search(capsys.readouterr().out)


def test_every_answer_can_be_said_in_english():
    """命令ごとの答えの文に、日本語が残らない（文を切ったりつないだりすると、訳せなくなる）"""
    from zreso import compare, gap, ledger, mirror, motion, normal, past, tree
    from zreso.read import Picture
    r = np.random.default_rng(5)
    y, x = np.mgrid[:200, :240]
    base = 100. + 60 * (np.hypot(x - 80, y - 90) < 30) + 40 * (np.hypot(x - 170, y - 110) < 25)
    shot = lambda more=0.: Picture(np.float32(base + more + r.normal(0, 2, base.shape)))        # noqa: E731
    spot = 30 * (np.hypot(x - 170, y - 110) < 6)
    many = [shot(), shot(), shot(), shot(spot)]
    told = [R.say_past(past.compare(many, [0., 10., 20., 30.])), R.say_past(past.compare(many)), R.say_motion(motion.measure(many[0], many[3])), R.say_tree(tree.tree(many[0], many[3])),
            R.say_gaps(gap.measure(many[0], many[3])), R.say_changes(mirror.compare(many[3])), R.say_ledger(ledger.follow([many[0], many[3]], ["a.png", "b.png"])),
            R.say_changes(compare.compare(normal.build(many[:3]), many[3]))]
    for one in told:
        said = W.to("en", one)
        assert said and not JA.search(said), said
