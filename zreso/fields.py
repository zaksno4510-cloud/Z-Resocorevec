"""分野の決まり（fields/*.json）を読む"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from .compare import CompareError, Rules
from .read import ReadError
from .say import phrase, phrases

FIELDS = Path(__file__).parent / "fields"


def rules(name: str) -> Rules:
    path = Path(name) if name.endswith(".json") else FIELDS / f"{name}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ReadError(phrase("画像の種類 {0} がありません（ある物：{1}）", name, phrases('・', sorted(p.stem for p in FIELDS.glob('*.json'))))) from None
    except ValueError as error:                               # JSON の形でない・文字の種類が違う
        raise ReadError(phrase("{0}：JSON として読めません（{1}）", path.name, error)) from None
    if not isinstance(raw, dict):
        raise ReadError(phrase("{0}：設定は、名前と値の組で書いてください", path.name))
    known = {f.name for f in dataclasses.fields(Rules)}
    odd = sorted(k for k in raw if k not in known | {"about"})
    if odd:
        raise ReadError(phrase("{0}：知らない設定があります（{1}）", path.name, phrases("・", odd)))
    try:
        return Rules(**{k: v for k, v in raw.items() if k in known})
    except CompareError as error:
        raise ReadError(phrase("{0}：{1}", path.name, error.args[0])) from None
