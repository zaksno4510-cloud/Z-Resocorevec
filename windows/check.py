"""組んだ Windows 版を、本物の Windows で、使う人と同じ順に動かして確かめる：展開 → 命令 → 画面を開く → 見本を解析 → 結果を見る。

    python windows/check.py Z-Resocorevec-windows-x64.zip 出す所

日本語と空白の入ったフォルダに展開し、日本語の名前の画像を使う。画面は、Windows に入っている Edge で開く（要る物：playwright）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

NAME = "Z-Resocorevec"


def command(root: Path, *words, want=(0,)) -> str:
    # PATH を Windows だけにして、この機械に入っている別の Python を使っていない事も見る
    bare = {**{k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}, "PATH": r"C:\Windows\System32;C:\Windows"}
    r = subprocess.run(["cmd", "/c", str(root / "zreso.bat"), *map(str, words)], capture_output=True, encoding="utf-8", errors="replace", env=bare, timeout=600)
    if r.returncode not in want:
        raise SystemExit(f"{words}：終わりの番号 {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    return r.stdout


def screen(root: Path, out: Path) -> None:
    from playwright.sync_api import sync_playwright
    user = out / "使う人の 置き場"
    user.mkdir()
    log = out / "画面の窓.txt"
    with open(log, "wb") as f:
        # ダブルクリックと同じ：.bat をそのまま動かす。結果の置き場だけ、確かめ用の「使う人のフォルダ」にする
        desk = subprocess.Popen(["cmd", "/c", str(root / f"{NAME}.bat")], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "USERPROFILE": str(user), "PYTHONUNBUFFERED": "1"})
    try:
        for _ in range(120):
            url = next((w for w in log.read_text(encoding="utf-8", errors="replace").replace("：", " ").split() if w.startswith("http")), None)
            if url:
                break
            time.sleep(.5)
        else:
            raise SystemExit("画面が開かない\n" + log.read_text(encoding="utf-8", errors="replace"))
        with sync_playwright() as p:
            edge = p.chromium.launch(channel="msedge")
            page = edge.new_page(viewport={"width": 1400, "height": 800})
            wrong = []
            page.on("pageerror", lambda e: wrong.append(str(e)))
            page.add_init_script("localStorage.setItem('zreso_lang','ja')")
            page.goto(url)
            page.wait_for_selector("#run")
            page.screenshot(path=out / "1_開いた所.png")
            page.get_by_role("button", name="見本で試す").click()
            page.wait_for_function("screen==='out' && document.querySelector('#seen')?.style.visibility==='visible'", timeout=300_000)
            page.wait_for_timeout(800)
            page.screenshot(path=out / "2_結果.png")
            seen = next(f for f in page.frames if "/answers/" in f.url)
            said = seen.inner_text("body")
            seen.evaluate("choose(null)")
            whole = seen.evaluate("() => { for (const r of D.rows) done.set(r.no, 'seen'); paint(); tour(); return unseen(); }")          # 検出を全部見た後は、まだ大きく見ていない所へ案内する
            page.wait_for_timeout(1600)
            if not 0 < seen.evaluate("unseen()") < whole or "まだ大きく見ていない所へ" not in seen.inner_text("#next"):
                wrong.append("まだ大きく見ていない所への案内が動かない")
            page.screenshot(path=out / "3_まだ見ていない所.png")
            page.evaluate("window.zresoHost.back()")
            page.get_by_role("button", name="終わる").click()
            try:
                desk.wait(20)                                 # 画面の「終わる」で、黒い窓も閉じる
            except subprocess.TimeoutExpired:
                wrong.append("「終わる」を押しても終わらない")
            edge.close()
        if wrong or "4 か所" not in said:
            raise SystemExit(f"結果の画面がおかしい：{wrong}\n{said[:800]}")
        if not list(user.rglob("結果データ.json")):
            raise SystemExit("結果が保存されていない")
        print(f"画面：{NAME}.bat → 見本 → 結果（変化 4 か所）→ 終わる")
    finally:
        if desk.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(desk.pid)], capture_output=True)


def main(pack: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    at = out / "展開 した所"
    with zipfile.ZipFile(pack) as z:
        z.extractall(at)
    root = at / NAME
    print("版", command(root, "--version").strip())
    make = "import sys;sys.path.insert(0,sys.argv[1]);from zreso import sample,app;from pathlib import Path;d=Path(sys.argv[2]);(d/'まえ.png').write_bytes(app._png(sample.picture()));(d/'いま.png').write_bytes(app._png(sample.picture(True)))"
    subprocess.run([str(root / "python" / "python.exe"), "-X", "utf8", "-c", make, str(root), str(out)], check=True)
    began = time.time()
    command(root, "--lang", "ja", "compare", out / "まえ.png", out / "いま.png", "-o", out / "結果", want=(1,))
    got = json.loads((out / "結果" / "結果データ.json").read_text(encoding="utf-8"))
    if len(got["bundles"]) != 4 or not (out / "結果" / "結果を見る.html").exists():
        raise SystemExit(f"見本の答えが違う：{len(got['bundles'])} か所")
    print(f"命令：変化 {len(got['bundles'])} か所・{time.time() - began:.0f} 秒")
    command(root, "--lang", "ja", "compare", out / "まえ.png", out / "まえ.png", want=(0,))
    screen(root, out)
    print("全部よし")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
