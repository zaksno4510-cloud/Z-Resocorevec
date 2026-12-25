"""Windows 版（入れる作業の要らないフォルダと zip）を組む。Linux でも Windows でも動く。

    python windows/build.py 出す所 [--cache 取っておく所]

中身：Python（NuGet の公式の配布物）＋ NumPy・SciPy・OpenCV（PyPI の Windows 用）＋ このソフト。版と中身の印（sha256）は下に固定してあり、違えば止まる。
使わない物は抜く：OpenCV の動画の部品（FFmpeg、LGPL）・pip・試験・開発用のファイル。それぞれの LICENSE は残す。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PYTHON = "3.13.17"
NAME = "Z-Resocorevec"
WANT = {                                  # 名前 → sha256
    f"python.{PYTHON}.nupkg": "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5",
    "numpy-2.5.5-cp313-cp313-win_amd64.whl": "e0608d1585557b68dcb6a70a41654f7536567960afad79d91752d2863b242b68",
    "scipy-1.18.1-cp313-cp313-win_amd64.whl": "559ed65f60c1af5a03f3912605a1b5114f522c7c32fb23c3376ae8f03219fe28",
    "opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl": "2fd11ce2e88feb28869ad5762a31546ce0062e7c55c130c425ccd3918a19e4fa",
}
DROP_PYTHON = re.compile(r"^(include|libs|Tools)/|^Lib/(site-packages|ensurepip|idlelib|tkinter|turtledemo|test|venv|pydoc_data|lib2to3)/|\.pdb$|^DLLs/(_?tkinter|tcl|tk|_test)")
DROP_WHEEL = re.compile(r"(^|/)tests/|\.pyi$|\.lib$|\.a$|^cv2/opencv_videoio_ffmpeg|^numpy/_core/include/|^numpy/f2py/|\.dist-info/RECORD$")


def fetch(name: str, cache: Path) -> Path:
    path = cache / name
    if not path.exists():
        if name.endswith(".nupkg"):
            url = f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/{name}"
        else:
            project, version = name.split("-")[:2]
            with urllib.request.urlopen(f"https://pypi.org/pypi/{project.replace('_', '-')}/{version}/json") as r:
                url = next(f["url"] for f in json.load(r)["urls"] if f["filename"] == name)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.rename(path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != WANT[name]:
        raise SystemExit(f"{name}：中身の印が違います（{got}）。使いません")
    return path


def unpack(path: Path, to: Path, drop: re.Pattern, inside: str = "") -> None:
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.is_dir() or not i.filename.startswith(inside):
                continue
            name = i.filename[len(inside):]
            goal = (to / name).resolve()
            if drop.search(name) or not goal.is_relative_to(to.resolve()):
                continue
            goal.parent.mkdir(parents=True, exist_ok=True)
            goal.write_bytes(z.read(i))


def build(out: Path, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    root = out / NAME
    if root.exists():
        raise SystemExit(f"{root} がもうあります。別の所を選ぶか、片付けてからにしてください")
    got = [fetch(n, cache) for n in WANT]
    home, more = root / "python", root / "python" / "Lib" / "site-packages"
    unpack(got[0], home, DROP_PYTHON, "tools/")
    for path in got[1:]:
        unpack(path, more, DROP_WHEEL)
    # この並びだけから読む。使う人の機械に別の Python や設定があっても、混ざらない
    dll = "python" + "".join(PYTHON.split(".")[:2])
    (home / f"{dll}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n", encoding="ascii")
    shutil.copytree(HERE / "zreso", more / "zreso", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "NOTICE"):
        shutil.copy(HERE / name, root / f"{name}.txt")
    shutil.copy(Path(__file__).with_name("はじめに.txt"), root / "はじめに.txt")
    shutil.copy(Path(__file__).with_name("README.txt"), root / "README.txt")
    (root / f"{NAME}.bat").write_bytes(f'@echo off\r\ntitle {NAME}\r\ncd /d "%~dp0"\r\npython\\python.exe -X utf8 -m zreso app\r\nif errorlevel 1 pause\r\n'.encode("ascii"))
    (root / "zreso.bat").write_bytes(b'@echo off\r\n"%~dp0python\\python.exe" -X utf8 -m zreso %*\r\n')
    pack = out / f"{NAME}-windows-x64.zip"
    with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out))
    return pack


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", type=Path)
    a.add_argument("--cache", type=Path, default=Path("windows-cache"))
    o = a.parse_args()
    pack = build(o.out, o.cache)
    print(pack, f"{pack.stat().st_size / 1e6:.0f} MB", hashlib.sha256(pack.read_bytes()).hexdigest())
