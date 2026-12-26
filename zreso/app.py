"""画面から使う入口：この機械の中だけで動く小さなサーバーと、ブラウザの画面。

外へは何も送らない。つなげるのは、この機械の中のブラウザだけで、始めるたびに変わる合い言葉も要る。
解析は、命令（zreso compare など）をそのまま別の処理として動かす。画面から使っても、命令から使っても、答えは同じ。
答えと良品の台帳は、使う人のフォルダ（書かなければ Z-Resocorevec）に残る。渡された絵の写しは、閉じる時に消す。
"""
from __future__ import annotations

import datetime
import io
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from . import __version__, sample, say as W
from .alone import WAYS
from .read import Picture, ReadError, pages, read
from .say import phrase
from .volume import read as read_volume

HERE = Path(__file__).parent
MOST = 2 << 30                            # バイト：一つのファイルの大きさの上限
KINDS = {".png": "image/png", ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
# 画面の選び方 → 命令。files：渡す絵の役目（名前, 何枚まで）。ここに無い選び方は動かさない
JOBS = {
    "compare": (("ref", 1), ("test", 1)), "book": (("test", 1),), "mirror": (("test", 1),), "colour": (("test", 1),),
    "normal": (("goods", 200),), "past": (("series", 100),), "tree": (("ref", 1), ("test", 1)), "motion": (("ref", 1), ("test", 1)),
    "gap": (("ref", 1), ("test", 1)), "things": (("test", 1),), "follow": (("series", 100),), "alone": (("test", 1),), "look": (("test", 1), ("ref", 1)),
}
SOLID = ("compare", "things")                              # 断面を重ねた立体のまま調べられる物
MAYBE = {("gap", "test"), ("look", "ref")}                 # 無くても動く役目
NOTE, MARKS = ".about.json", ".checked.json"               # 結果のフォルダに一緒に残す物：何を調べたか・見た人の答え。頭が「.」のファイルは、画面には渡さない
SHOWN = 200                                                # これまでの結果に並べる数


class Wrong(ValueError):
    pass


def _clean(name: str, spare: str = "名前なし") -> str:
    """ファイルの名前に使えない字と、道を外れる書き方を除く"""
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", str(name)).strip(" .")[-120:]
    if name.split(".")[0].strip().upper() in {"CON", "PRN", "AUX", "NUL", *(f"{a}{n}" for a in ("COM", "LPT") for n in range(1, 10))}:          # Windows が、別の物の名前に使っている
        name = "_" + name
    return name or spare


def _number(v, low, high) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise Wrong(phrase("数ではありません：{0}", str(v)[:40])) from None
    if not low <= v <= high:
        raise Wrong(phrase("数が範囲の外です：{0:g}（{1:g}〜{2:g}）", v, low, high))
    return f"{v:.10g}"


def _files(folder: Path) -> list:
    """画面で見せるファイル。結果の画面・図・ほか、の順。図は、書いた順"""
    return sorted((p.name for p in folder.iterdir() if p.suffix in KINDS and p.name[0] != "."), key=lambda n: (not n.endswith(".html"), not n.endswith(".png"), (folder / n).stat().st_mtime_ns))


def _png(picture) -> bytes:
    return cv2.imencode(".png", picture)[1].tobytes()


class Desk:
    """渡された絵・動かしている解析・残した答え"""

    def __init__(self, home: Path):
        self.home, self.temp = Path(home).resolve(), Path(tempfile.mkdtemp(prefix="zreso_"))
        self.books, self.answers = self.home / "books", self.home / "answers"
        for p in (self.books, self.answers):
            p.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, Path] = {}
        self.jobs: dict[str, dict] = {}
        self.seen: tuple = (None, None)                       # 最後に見せた、断面のフォルダと中身
        self.lock, self.turn = threading.Lock(), threading.Lock()

    def close(self):
        for job in list(self.jobs.values()):
            self.stop(job)
        shutil.rmtree(self.temp, ignore_errors=True)          # 自分で作った、絵の写しだけ

    # ---- 絵
    def keep(self, name: str, body) -> str:
        """body：(大きさ, 読む関数)"""
        size, take = body
        if not 0 < size <= MOST:
            raise Wrong("ファイルが空か、大き過ぎます")
        no = secrets.token_hex(8)
        path = self.temp / no / _clean(name)
        path.parent.mkdir()
        with open(path, "wb") as f:
            while size > 0:
                part = take(min(size, 1 << 20))
                if not part:
                    raise Wrong("ファイルを最後まで受け取れませんでした")
                f.write(part)
                size -= len(part)
        with self.lock:
            self.files[no] = path
        return no

    def stack(self, nos: list) -> str:
        """一枚ずつ渡された断面を、一つの立体にする"""
        no = secrets.token_hex(8)
        folder = self.temp / no / _clean(f"{self.path(nos[0]).name} … {len(nos)}")
        folder.mkdir(parents=True)
        for k, n in enumerate(nos):
            shutil.copy(self.path(n), folder / f"{k:05d}")
        with self.lock:
            self.files[no] = folder
        return no

    def path(self, no) -> Path:
        """no：渡した時の番号。何枚も入ったファイルなら「番号#3」で三枚目"""
        try:
            no, _, page = no.partition("#")
            return self.files[no].with_name(f"{self.files[no].name}#{int(page)}") if page else self.files[no]
        except (KeyError, TypeError, ValueError, AttributeError):
            raise Wrong("画像がありません。もう一度選んでください") from None

    def show(self, no, most=1400) -> tuple[bytes, dict]:
        """見るための縮めた絵（png）と、元の大きさ"""
        from .draw import look
        path, whole = self.path(no), self.path(str(no).partition("#")[0])
        if whole.is_dir():
            if self.seen[0] != whole:
                self.seen = whole, read_volume(whole)
            v, page = self.seen[1], int(no.partition("#")[2] or 1)
            many = len(v.values)
            if not 1 <= page <= many:
                raise Wrong("その断面はありません")
            p = Picture(v.values[page - 1], spacing=v.spacing[1:] if v.spacing else None)
        else:
            many = pages(whole)
            p = read(path, 0 if many > 1 and "#" not in no else None)
        v = np.nan_to_num(np.asarray(p.values, np.float32))
        h, w = v.shape[:2]
        k = min(1., most / max(h, w))
        img = look(v, inverted=p.inverted)
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img
        return cv2.imencode(".png", img)[1].tobytes(), {"width": w, "height": h, "spacing": p.spacing[0] if p.spacing else None, "pages": many, "stack": whole.is_dir()}

    def sample(self) -> dict:
        """見本の、前の画像・検査する画像・部品の名前の表"""
        raw = {"ref": ("sample_before.png", _png(sample.picture())), "test": ("sample_after.png", _png(sample.picture(True))), "names": ("sample_parts.csv", sample.names().encode())}
        return {role: {"no": self.keep(name, (len(b), io.BytesIO(b).read)), "name": name} for role, (name, b) in raw.items()}

    # ---- 残した結果
    def folder(self, at) -> Path:
        path = (self.answers / str(at)).resolve()
        if path.parent != self.answers or not (path / NOTE).is_file():
            raise Wrong("その結果はありません")
        return path

    def history(self) -> list:
        """新しい順。{at, what, names, when, state, code, total, left（まだ確認していない数。画面で一度も開いていなければ None）}"""
        out = []
        for path in sorted(self.answers.iterdir(), key=lambda p: p.name, reverse=True):
            try:
                note = json.loads((path / NOTE).read_text(encoding="utf-8"))
                left = json.loads((path / MARKS).read_text(encoding="utf-8"))["left"] if (path / MARKS).is_file() else None
                out.append({"at": path.name, "left": left, **{k: note.get(k) for k in ("what", "names", "when", "code")}})
            except (OSError, ValueError, KeyError, TypeError):          # 途中で止めた物・ほかのフォルダ
                continue
            if len(out) == SHOWN:
                break
        return out

    def past(self, at) -> dict:
        """前の結果を、終わった解析と同じ形で"""
        path = self.folder(at)
        note = json.loads((path / NOTE).read_text(encoding="utf-8"))
        return {**{k: note.get(k) for k in ("what", "said", "judged", "code", "names", "when")}, "no": None, "state": "done", "at": path.name, "folder": str(path), "files": _files(path)}

    def marks(self, at, put: dict | None = None) -> dict:
        """見た人の答え。put：{marks: [[番号, 答え], …], left, looked（大きく見た升目。1 が見た所）}"""
        path = self.folder(at) / MARKS
        if put is not None:
            put = {"marks": [[int(n), str(s)] for n, s in put["marks"] if s in ("ok", "again", "seen")], "left": int(put["left"]), **({"looked": put["looked"]} if re.fullmatch("[01]{1,9999}", str(put.get("looked"))) else {})}
            new = path.with_suffix(".new")
            new.write_text(json.dumps(put), encoding="utf-8")
            new.replace(path)                                 # 書いている途中で消えても、前の答えは残る
            return put
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"marks": [], "left": None}

    # ---- 解析
    def order(self, ask: dict) -> tuple[list, Path]:
        """画面の選び方 → 命令の並びと、答えのフォルダ"""
        what, more = ask.get("what"), ask.get("options") or {}
        if what not in JOBS:
            raise Wrong("その調べ方はありません")
        got = {}
        for role, most in JOBS[what]:
            nos = ask.get("files", {}).get(role) or []
            if not nos and (what, role) not in MAYBE or len(nos) > most:
                raise Wrong("画像が足りないか、多過ぎます")
            got[role] = [str(self.path(str(n).partition("#")[0] if more.get("solid") else n)) for n in nos]
        out = self.answers / f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{what}_{secrets.token_hex(2)}"
        args = ["compare" if what == "book" else what]
        if what == "look":
            args += [*got["test"], *(["--before", *got["ref"]] if got["ref"] else [])]
            if more.get("book"):
                args += ["--normal", str(self.book(more["book"]))]
            got = {}
        if what == "book":
            args += [str(self.book(more.get("book", ""))), *got["test"]]
        elif what == "normal":
            args += got["goods"]
            book = self.books / f"{_clean(more.get('name', ''))}.npz"
            if book.exists() and not more.get("replace"):
                raise Wrong("同じ名前の良品データがあります。別の名前にするか、「置き換える」を選んでください")
            args += ["-o", str(book)]
        else:
            args += [p for role, _ in JOBS[what] for p in got.get(role, [])]
        if what != "normal":
            args += ["-o", str(out)]
        if what in ("compare", "book", "alone", "look", "mirror", "past", "tree", "motion", "gap") and more.get("field"):
            if more["field"] not in {p.stem for p in (HERE / "fields").glob("*.json")}:
                raise Wrong("その画像の種類はありません")
            args += ["--field", more["field"]]
        if more.get("solid"):
            if what not in SOLID:
                raise Wrong("立体のまま調べられるのは、「前の画像と」と「物の大きさ」だけです")
            args += ["--solid"]
        if more.get("spacing") not in (None, ""):
            args += ["--spacing", _number(more["spacing"], 1e-6, 1e4)]
        if what == "alone" and more.get("by"):
            if more["by"] not in WAYS:
                raise Wrong("その調べ方はありません")
            args += ["--by", more["by"]]
        if what in ("compare", "book", "alone", "mirror", "past") and more.get("names") and not more.get("solid"):
            args += ["--names", str(self.path(more["names"]))]
        if what in ("compare", "book", "tree", "motion", "gap") and more.get("points") and not more.get("solid"):
            flat = more["points"]
            if len(flat) != 8 or any(len(q) != 2 for q in flat):
                raise Wrong("四つの点は、前の画像と今の画像で、四つずつ要ります")
            args += ["--points", *(",".join(_number(v, -1e6, 1e6) for v in q) for q in flat)]
        if what in ("tree", "motion", "gap") and more.get("straighten"):
            args += ["--straighten"]
        if what == "gap":
            for q in more.get("lines") or []:
                if len(q) != 4:
                    raise Wrong("測る線は、両端の二つの点で決めます")
                args += ["--line=" + ",".join(_number(v, -1e6, 1e6) for v in q)]
        if what == "past" and any(more.get("when") or []):
            if len(more["when"]) != len(got["series"]) or not all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(d)) for d in more["when"]):
                raise Wrong("撮った日は、全部の画像に入れるか、全部空にしてください")
            args += ["--when", *more["when"]]
        if what == "normal":
            args += ["--people"] * bool(more.get("people")) + ["--thing"] * bool(more.get("thing")) + (["--shrink", _number(more["shrink"], .05, 1)] if more.get("shrink") else [])
        return args, out

    def book(self, name) -> Path:
        path = self.books / f"{_clean(name)}.npz"
        if not path.is_file():
            raise Wrong("良品データがありません。先に「正常範囲の登録」で作ってください")
        return path

    def start(self, ask: dict, lang: str) -> str:
        args, out = self.order(ask)
        most = {k: float(_number(v, 0, 1e9)) for k, v in (ask.get("limits") or {}).items() if v not in (None, "") and k in ("length", "length_mm", "width", "width_mm", "area", "area_mm2")}
        no = secrets.token_hex(8)
        job = {"no": no, "what": ask["what"], "state": "wait", "said": "", "judged": "", "code": None, "out": out, "run": None, "stop": False,
               "names": [self.path(n).name for role, _ in sorted(JOBS[ask["what"]], key=lambda j: j[0] != "ref") for n in ask["files"].get(role) or []], "when": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"}
        if ask["what"] == "book":
            job["names"].insert(0, _clean(ask["options"]["book"]))
        with self.lock:
            self.jobs[no] = job
        threading.Thread(target=self._run, args=(job, args, most, lang), daemon=True).start()
        return no

    def _call(self, job, args, lang) -> tuple[int, str]:
        env = {**os.environ, "PYTHONUTF8": "1", "ZRESO_SCREEN": "1", "PYTHONPATH": os.pathsep.join([str(HERE.parent), *filter(None, [os.environ.get("PYTHONPATH")])])}
        more = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with self.lock:
            if job["stop"]:
                return -1, ""
            job["run"] = run = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "zreso", "--lang", lang, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=self.temp, **more)
        said = run.communicate()[0].decode("utf-8", "replace")
        return run.returncode, said

    def _run(self, job, args, most, lang):
        with self.turn:                                       # 一度に一つ。並べると、どれも遅くなる
            if job["stop"]:
                job["state"] = "stopped"
                return
            job["state"] = "run"
            try:
                code, said = self._call(job, args, lang)
                if code in (0, 1) and most and job["what"] in ("compare", "book", "alone", "mirror", "past"):
                    answer = next((p for p in sorted(job["out"].glob("*.json"))), None)
                    if answer:
                        rule = self.temp / f"{job['no']}.json"
                        rule.write_text(json.dumps({"most": most}), encoding="utf-8")
                        job["judged"] = self._call(job, ["judge", str(answer), str(rule)], lang)[1]
                if code in (0, 1) and job["out"].is_dir():
                    (job["out"] / NOTE).write_text(json.dumps({**{k: job[k] for k in ("what", "names", "when", "judged")}, "said": said, "code": code}, ensure_ascii=False), encoding="utf-8")
                job.update(code=code, said=said, state="stopped" if job["stop"] else "done" if code in (0, 1) else "failed")
            except OSError as error:
                job.update(state="failed", said=str(error))

    def stop(self, job):
        with self.lock:
            job["stop"], run = True, job["run"]
        if run and run.poll() is None:
            run.kill()

    def tell(self, no) -> dict:
        job = self.jobs.get(no)
        if job is None:
            raise Wrong("その解析はありません")
        done = job["state"] == "done" and job["out"].is_dir()
        return {**{k: job[k] for k in ("no", "what", "state", "said", "judged", "code", "names", "when")}, "folder": str(job["out"]) if done else None, "files": _files(job["out"]) if done else [], "at": job["out"].name}

    def state(self) -> dict:
        about = {p.stem: json.loads(p.read_text(encoding="utf-8")).get("about", "") for p in sorted((HERE / "fields").glob("*.json"))}
        return {"version": __version__, "books": sorted(p.stem for p in self.books.glob("*.npz")), "fields": about, "home": str(self.home)}


def _page(token: str, lang: str) -> bytes:
    page = (HERE / "app.html").read_text(encoding="utf-8")
    words = {k: {a: b for a, b in W.words(k).items() if a in page} for k in W.languages()}
    return page.replace("/*DATA*/null", json.dumps({"token": token, "lang": lang, "page": words}, ensure_ascii=False).replace("</", "<\\/")).encode("utf-8")


def serve(home: Path | None = None, port: int = 0, lang: str = "ja") -> tuple[ThreadingHTTPServer, Desk, str]:
    """(サーバー, 机, 開く所)。始めるのは serve_forever"""
    desk, token = Desk(home or Path.home() / "Z-Resocorevec"), secrets.token_urlsafe(24)

    class Door(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, kind="application/json; charset=utf-8", **more):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin", **more}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _open(self) -> tuple[list, dict] | None:
            """この機械の画面からの頼みか。ほかのページが、この入口を勝手に使えないように"""
            url = urllib.parse.urlsplit(self.path)
            ask = dict(urllib.parse.parse_qsl(url.query))
            here = {f"{h}:{self.server.server_address[1]}" for h in ("127.0.0.1", "localhost")}
            cookie = dict(q.strip().split("=", 1) for q in self.headers.get("Cookie", "").split(";") if "=" in q)
            given = self.headers.get("X-Zreso") or (ask.get("key") or cookie.get("zreso") if self.command == "GET" else None) or ""
            if self.headers.get("Host") not in here or not secrets.compare_digest(given.encode(), token.encode()):
                self.close_connection = True
                self._send(403, {"error": "forbidden"})
                return None
            return [urllib.parse.unquote(q) for q in url.path.split("/")[1:]], ask

        def _answer(self, f):
            try:
                f()
            except (Wrong, ReadError) as error:
                self.close_connection = True                  # 途中まで読んだ中身が残っているかもしれない
                self._send(400, {"error": W.to(self.headers.get("X-Lang") or lang, error)})
            except (KeyError, TypeError, ValueError, AttributeError, OSError):
                self.close_connection = True
                self._send(400, {"error": W.to(self.headers.get("X-Lang") or lang, "頼み方が違います")})

        def do_GET(self):
            got = self._open()
            if got is None:
                return
            way, ask = got

            def go():
                if way == [""]:
                    self._send(200, _page(token, lang), KINDS[".html"], **{"Set-Cookie": f"zreso={token}; Path=/; HttpOnly; SameSite=Strict"})
                elif way == ["api", "state"]:
                    self._send(200, desk.state())
                elif way[:2] == ["api", "job"] and len(way) == 3:
                    self._send(200, W.to(self.headers.get("X-Lang") or lang, desk.tell(way[2])))
                elif way[:2] == ["api", "show"] and len(way) == 3:
                    png, size = desk.show(way[2])
                    self._send(200, png, KINDS[".png"], **{"X-Size": json.dumps(size)})
                elif way == ["api", "history"]:
                    self._send(200, desk.history())
                elif way[:2] == ["api", "past"] and len(way) == 3:
                    self._send(200, desk.past(way[2]))
                elif way[:2] == ["api", "marks"] and len(way) == 3:
                    self._send(200, desk.marks(way[2]))
                elif way[0] == "answers" and len(way) == 3:
                    path = (desk.answers / way[1] / way[2]).resolve()
                    if path.parent.parent != desk.answers.resolve() or path.suffix not in KINDS or path.name[0] == "." or not path.is_file():
                        raise Wrong("ファイルがありません")
                    self._send(200, path.read_bytes(), KINDS[path.suffix])
                else:
                    self._send(404, {"error": "not found"})
            self._answer(go)

        def do_POST(self):
            got = self._open()
            if got is None:
                return
            way, ask = got
            size = int(self.headers.get("Content-Length") or 0)

            def go():
                if way == ["api", "file"]:
                    return self._send(200, {"no": desk.keep(ask.get("name", ""), (size, self.rfile.read))})
                if size > 1 << 20:
                    raise Wrong("頼み方が違います")
                body = json.loads(self.rfile.read(size) or b"{}")
                if way == ["api", "run"]:
                    say = body.get("lang")
                    self._send(200, {"no": desk.start(body, say if say in W.languages() else lang)})
                elif way == ["api", "stop"]:
                    desk.stop(desk.jobs[body["no"]])
                    self._send(200, {})
                elif way == ["api", "stack"]:
                    self._send(200, {"no": desk.stack(body["nos"])})
                elif way == ["api", "sample"]:
                    self._send(200, desk.sample())
                elif way[:2] == ["api", "marks"] and len(way) == 3:
                    self._send(200, desk.marks(way[2], body))
                elif way == ["api", "open"]:                  # 答えのフォルダを、この機械の画面で開く
                    path = desk.folder(body["at"])
                    if hasattr(os, "startfile"):
                        os.startfile(path)
                    else:
                        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self._send(200, {})
                elif way == ["api", "quit"]:
                    self._send(200, {})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._send(404, {"error": "not found"})
            self._answer(go)

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):      # 画面を閉じた・読み直した時に、途中で切れた話の記録を出さない
            pass

    server = Server(("127.0.0.1", port), Door)
    return server, desk, f"http://127.0.0.1:{server.server_address[1]}/?key={token}"


def main(home: Path | None = None, port: int = 0, lang: str = "ja", show: bool = True) -> int:
    def leave(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, leave)                      # 外から止められた時も、絵の写しを片付ける。画面を開いたと知らせる前に決めておく
    server, desk, url = serve(home, port, lang)
    try:
        print(W.to(lang, phrase("画面を開きました：{0}", url)), flush=True)
        print(W.to(lang, "この窓を閉じるか、Ctrl+C で終わります"), flush=True)
        if show:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        desk.close()
    return 0
