"""言葉：答えの文を、日本語のまま組み立て、外へ出す時だけ、ほかの言語に替える。

計算はどの言語でも同じ。替えるのは、表示の言葉だけ。組み込む側は、言葉でなく `kind_id` などの決まった名前を見る。
言語を足す時は、locales/<言語>.json を一枚足す（日本語の文 → その言語の文。{0} {1} は、数や名前が入る所）。
"""
from __future__ import annotations

import json
import locale
import os
import re
from functools import lru_cache
from pathlib import Path

HOME = Path(__file__).parent / "locales"
# 言語によらない名前（JSON と API で使う）
IDS = {"増えた": "added", "消えた": "removed", "変わった": "changed", "形が変わった": "reshaped", "動いた（元の所）": "moved_from", "動いた（来た所）": "moved_to", "左右で違う": "asymmetric", "丸い影": "round_shadow", "範囲の外": "outside_range",
       "ここだけ小さい": "smaller_than_peers", "ここだけ大きい": "larger_than_peers", "ここだけ、様子が違う": "unlike_peers", "ここだけ、全体の濃さが違う": "tone_unlike_peers", "並びの中で、ここだけ無い": "missing_from_row", "並びから外れている": "out_of_row", "縦横": "grid", "一列": "row", "円": "ring",
       "同じ": "identical", "違いは見つからない": "no_difference_found", "違う所がある": "different", "比べられない": "cannot_compare",
       "基準の中": "within_limits", "基準を超えた物がある": "over_limits", "人が見る": "needs_a_person", "重ねた": "aligned", "そのまま": "as_is", "動かさない": "kept_still", "確かめられない": "unconfirmed"}
MARKS = str.maketrans({"（": " (", "）": ")", "、": ", ", "。": ". ", "・": ", ", "：": ": ", "　": "  ", "〜": "–", "「": "“", "」": "”", "［": "[", "］": "] ", "！": "!", "？": "?"})


class Say(str):
    """文と、その組み立て方。ふだんは、ただの日本語の文字として使える"""
    how: tuple | None = None

    def __new__(cls, text="", how=None):
        out = str.__new__(cls, text)
        out.how = how
        return out

    def __add__(self, other):
        return Say(str.__add__(self, other), ("join", "", (self, other)))

    def __radd__(self, other):
        return Say(other + str(self), ("join", "", (other, self)))


def phrase(form: str, *put) -> Say:
    """form の {0} {1} … に put を入れた文"""
    return Say(form.format(*put), ("put", form, put))


def own(name: str) -> Say:
    """使う人が付けた名前。どの言語でも、訳さずそのまま出す（部品表と突き合わせられるように）"""
    return Say(name, ("own", "", ()))


def phrases(between: str, many) -> Say:
    many = tuple(many)
    return Say(between.join(many), ("join", between, many))


@lru_cache
def words(lang: str) -> dict:
    path = HOME / f"{lang}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def languages() -> list[str]:
    return ["ja", *sorted(p.stem for p in HOME.glob("*.json"))]


def to(lang: str, v):
    """v（文・並び・辞書）の中の文を、lang の言葉に。訳の無い文は、日本語のまま（黙って落とさない）"""
    if isinstance(v, dict):
        return {k: to(lang, w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(to(lang, w) for w in v)
    if isinstance(v, Exception) and len(v.args) == 1:
        return to(lang, v.args[0])
    if not isinstance(v, str):
        return v
    if lang == "ja":
        return str(v)
    book, how = words(lang), getattr(v, "how", None)
    if how is None:
        return book.get(str(v)) or _again(lang, str(v)) or _marks(str(v))
    way, text, many = how
    if way == "own":
        return str(v)
    if way == "join":
        return _marks(text).join(to(lang, w) for w in many)
    return (book.get(text) or _marks(text)).format(*(to(lang, w) for w in many))


@lru_cache
def _forms(lang: str) -> list:
    """{0} の入った文の型。長い（はっきりした）物から"""
    out = []
    for form, said in words(lang).items():
        if "{" in form and sum(c.isalpha() for c in re.sub(r"\{[^}]*\}", "", form)) >= 6:
            bits = re.split(r"(\{\d+[^}]*\})", form)
            out.append((re.compile("".join(f"(?P<n{i}>.+?)" if b.startswith("{") else re.escape(b) for i, b in enumerate(bits)), re.S), [int(re.match(r"\{(\d+)", b).group(1)) for b in bits if b.startswith("{")], re.sub(r"\{(\d+)[^}]*\}", r"{\1}", said)))
    return sorted(out, key=lambda q: -len(q[0].pattern))


@lru_cache(4096)
def _again(lang: str, text: str) -> str | None:
    """台帳などに書いて読み戻した文は、組み立て方を失っている。文の型と見比べて、読み直す"""
    if not any("ぁ" <= c <= "ん" for c in text):
        return None
    for form, order, said in _forms(lang):
        got = form.fullmatch(text)
        if got:
            put = dict(zip(order, got.groups()))
            return said.format(*(to(lang, put[k]) for k in range(len(put))))
    return None


def _marks(text: str) -> str:
    """記号だけのつなぎ（訳の表に入れるまでも無い物）。文字の入った物は、ファイルの名前かもしれないので触らない"""
    return text if any(c.isalpha() for c in re.sub(r"\{[^}]*\}|\b(px|mm)\b", "", text)) else text.translate(MARKS)


def pick(name: str | None = None) -> str:
    """使う言語：名前の指定 → ZRESO_LANG → この機械の言語（日本語でなければ英語）"""
    name = name or os.environ.get("ZRESO_LANG") or (locale.getlocale()[0] or os.environ.get("LANG") or "")
    return "ja" if name.lower().startswith("ja") else name if name in languages() else "en"


def ids(v):
    """辞書の kind・verdict・how のとなりに、言語によらない名前（kind_id など）を足す"""
    if isinstance(v, dict):
        out = {k: ids(w) for k, w in v.items()}
        return {**out, **{f"{k}_id": IDS[v[k]] for k in ("kind", "verdict", "how", "order") if isinstance(v.get(k), str) and v[k] in IDS}}
    return [ids(w) for w in v] if isinstance(v, (list, tuple)) else v
