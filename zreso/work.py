"""手分け：同じ計算を、いくつかの物に別々に行う所を、CPU の数だけ並べて進める。答えの順番も中身も、一つずつ行った時と同じ。

並べる数は ZRESO_THREADS（無ければ OMP_NUM_THREADS、それも無ければ CPU の数。多くて 8）。1 なら並べない。
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

_inside = threading.local()


def threads() -> int:
    for name in ("ZRESO_THREADS", "OMP_NUM_THREADS"):
        try:
            return max(1, int(os.environ[name]))
        except (KeyError, ValueError):
            pass
    return min(8, os.cpu_count() or 1)


def each(f, items) -> list:
    """[f(x) for x in items] と同じ答え。手分けの中で、さらに手分けはしない"""
    items = list(items)
    n = min(threads(), len(items))
    if n < 2 or getattr(_inside, "on", False):
        return [f(x) for x in items]

    def one(x):
        _inside.on = True
        return f(x)
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(one, items))
