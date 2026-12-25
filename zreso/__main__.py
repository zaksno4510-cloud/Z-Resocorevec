"""命令の入口（zreso・python -m zreso）。

計算の手分けは、こちら（work.each）で行う。線形計算の部品まで自分で手分けすると、互いに待ち合って何倍も遅くなるので、numpy を読む前に一本にしておく。
使う人が自分で決めている時は、そのままにする。
"""
import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from .cli import main                                         # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
