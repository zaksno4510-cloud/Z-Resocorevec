"""今の zreso を、台（bench.py）に載せる。bench.py run 素材 --detector scripts/engine.py:detect"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from zreso.compare import compare  # noqa: E402
from zreso.read import read  # noqa: E402

cv2.setNumThreads(1)


def detect(ref, test):
    got = compare(read(ref), read(test))
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"]]


def detect_with_maybe(ref, test):
    """「候補」も数えた時（人が全部見る使い方。分野の決まり watch）"""
    from zreso.cli import rules
    got = compare(read(ref), read(test), rules("watch"))
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"] + got["maybe"]]


def detect_normal(ref, test, most=99):
    """正常を何枚か覚えた時。素材は bench.py make-normal"""
    from zreso.normal import build
    ref = Path(ref)
    many = sorted(ref.parent.glob(ref.name.replace("_ref.", "_normal*.")))[:most - 1]
    got = compare(build([read(p) for p in [ref, *many]]), read(test))
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"]]


def detect_normal5(ref, test):
    return detect_normal(ref, test, 5)
