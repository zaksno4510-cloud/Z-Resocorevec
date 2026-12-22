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
