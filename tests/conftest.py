import os
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]

os.environ.setdefault("ZRESO_LANG", "ja")          # 試験は、日本語の答えを見て確かめる（この機械の言葉に左右されないように）
