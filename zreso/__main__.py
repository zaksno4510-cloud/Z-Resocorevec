import sys
import traceback

from .cli import main

try:
    code = main()
except Exception:                                            # 思わぬ失敗の番号が「違う所がある」(1) と同じにならないように
    traceback.print_exc()
    code = 2
sys.exit(code)
