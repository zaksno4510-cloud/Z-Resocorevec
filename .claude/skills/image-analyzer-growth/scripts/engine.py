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


def _dated(test):
    """素材は bench.py make-series。(古い順の絵のパス, 日)"""
    import json
    test = Path(test)
    stem = test.name.rsplit("_p", 1)[0]
    days = json.loads((test.parent / f"{stem}.json").read_text())["days"]
    return [test.parent / f"{stem}_p{k}.png" for k in range(len(days))], days


def series_first(ref, test):
    """何枚もある時に、最初の 1 枚と今だけを比べる（比べる相手）"""
    return detect(_dated(test)[0][0], test)


def series_mean(ref, test):
    """何枚もある時に、過去の平均と今を比べる（比べる相手）"""
    from zreso.normal import build
    got = compare(build([read(p) for p in _dated(test)[0][:-1]]), read(test))
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"]]


def series(ref, test):
    """何枚もある時に、全部を使う"""
    from zreso.past import compare as past
    names, days = _dated(test)
    got = past([read(p) for p in names], days)
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"]]


def motion(ref, test):
    """動きの地図。素材は bench.py make-motion"""
    import numpy as np
    from zreso.motion import measure
    got = measure(read(ref), read(test))
    return {"at": np.stack([got["x"].ravel(), got["y"].ravel()], 1), "from": got["whole"].reshape(-1, 2), "error": got["error"].max(-1).ravel(), "known": got["known"].ravel(), "moved": got["moved"].ravel()}


def solid_by_slices(ref, test):
    """立体を、断面 1 枚ずつ比べた時（立体のまま比べる前の、比べる相手）。となりの断面の重なる知らせは、一つに数える"""
    import numpy as np
    from zreso.read import Picture
    a, b = (np.load(p).astype(np.float32) for p in (ref, test))
    lab = np.zeros(b.shape, bool)
    for k in range(len(b)):
        got = compare(Picture(a[k], unit="HU"), Picture(b[k], unit="HU"), _values())
        if "numbers" in got["_"]:
            lab[k] = got["_"]["numbers"] > 0
    return _boxes(lab)


def _values():
    from zreso.cli import rules
    r = rules("values")
    r.bend = False                                            # この素材には、なだらかなずれが無い
    return r


def _boxes(lab):
    from scipy import ndimage
    import numpy as np
    n, _ = ndimage.label(lab, np.ones((3, 3, 3)))
    return [{"box": [s[2].start, s[1].start, s[0].start, *(s[k].stop - s[k].start for k in (2, 1, 0))]} for s in ndimage.find_objects(n)]


def solid(ref, test):
    """立体のまま比べた時"""
    import json
    import numpy as np
    from zreso.solid import compare as whole
    from zreso.volume import Volume
    gap = tuple(json.loads((Path(ref).parent / (Path(ref).name.rsplit("_", 1)[0] + ".json")).read_text())["spacing"])
    got = whole(*(Volume(np.load(p).astype(np.float32), gap, "HU") for p in (ref, test)), _values())
    if got["verdict"] == "比べられない":
        raise ValueError(got["why"])
    return [{"box": c["box"], "score": c["strength"]} for c in got["changes"]]


def sizes(ref, test):
    """大きさ・幅・動きを測る台（sizes.py）用"""
    return compare(read(ref), read(test))["changes"]


def sizes_by_pixels(ref, test):
    """比べる相手：画素を数えるだけ（誤差は出せない）"""
    import numpy as np
    out = sizes(ref, test)
    for c in out:
        long = float(np.hypot(*c["box"][2:]))
        sign = -1 if c["kind"] == "消えた" else 1
        c["size"] = {"area": [c["px"], None], "length": [long, None], "width": [c["px"] / long, None], "area_change": [sign * c["px"], None], **({"move": [c["move"], None]} if "move" in c else {})}
    return out
