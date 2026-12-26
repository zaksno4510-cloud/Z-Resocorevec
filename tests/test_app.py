"""画面の入口：この機械の画面のほかは入れない・道を外れない・足りない頼みは断る・答えは命令と同じ所から"""
import http.client
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pytest

from zreso import app, normal
from make import dicom
from test_normal import on_a_table
from test_square import _scene, _seen


class Door:
    def __init__(self, home):
        self.server, self.desk, url = app.serve(home)
        self.key, self.port = url.split("key=")[1], self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def ask(self, way, path, body=None, key=True, **heads):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(way, path, json.dumps(body) if isinstance(body, dict) else body, {**({"X-Zreso": self.key} if key else {}), **heads})
        r = c.getresponse()
        got = r.status, r.read()
        c.close()
        return got

    def put(self, name, raw):
        return json.loads(self.ask("POST", "/api/file?name=" + urllib.parse.quote(name), raw)[1])["no"]

    def run(self, what, files, **more):
        code, got = self.ask("POST", "/api/run", {"what": what, "lang": "ja", "files": files, **more})
        assert code == 200, got
        for _ in range(240):
            job = json.loads(self.ask("GET", "/api/job/" + json.loads(got)["no"])[1])
            if job["state"] not in ("wait", "run"):
                return job
            time.sleep(.25)
        raise AssertionError("終わらない")


@pytest.fixture
def door(tmp_path):
    d = Door(tmp_path / "home")
    yield d
    d.server.shutdown()
    d.server.server_close()
    d.desk.close()
    assert not d.desk.temp.exists()


def _png(changed=False, seed=1):
    v = np.clip(_seen(_scene(changed), seed).values, 0, 255)
    return cv2.imencode(".png", np.uint8(np.rint(v)))[1].tobytes()


def test_only_this_screen_gets_in(door):
    assert door.ask("GET", "/api/state")[0] == 200
    assert door.ask("GET", "/api/state", key=False)[0] == 403
    assert door.ask("GET", "/api/state", key=False, **{"X-Zreso": "違う".encode().decode("latin1")})[0] == 403
    assert door.ask("GET", "/api/state", Host="example.com")[0] == 403
    assert door.ask("POST", "/api/quit?key=" + door.key, b"", key=False)[0] == 403           # 場所に書いた合い言葉では、頼みは通さない
    assert door.ask("POST", "/api/quit", b"", key=False, Cookie="zreso=" + door.key)[0] == 403
    assert door.ask("GET", "/api/state")[0] == 200


def test_names_cannot_leave_the_folder(door):
    no = door.put("../../外/a:b.png", _png())
    path = door.desk.path(no).resolve()
    assert path.parent.parent == door.desk.temp.resolve() and path.is_file()
    (door.desk.home / "ひみつ.json").write_text("{}")
    for way in ("/answers/..%2F/ひみつ.json", "/answers/../ひみつ.json", "/answers/x/..%2F..%2Fひみつ.json", "/answers/..%2F..%2Fetc/passwd"):
        assert door.ask("GET", urllib.parse.quote(way, safe="/%"))[0] in (400, 404)


def test_wrong_orders_are_refused(door):
    no = door.put("a.png", _png())
    for bad in ({"what": "rm"}, {"what": "compare", "files": {"ref": [no]}}, {"what": "compare", "files": {"ref": [no], "test": ["無い"]}},
                {"what": "book", "files": {"test": [no]}, "options": {"book": "../a"}}, {"what": "compare", "files": {"ref": [no], "test": [no]}, "options": {"spacing": "x"}},
                {"what": "compare", "files": {"ref": [no], "test": [no]}, "options": {"field": "../en"}}, {"what": "compare", "files": {"ref": [no], "test": [no]}, "options": {"points": [[0, 0]]}}):
        code, got = door.ask("POST", "/api/run", bad)
        assert code == 400 and json.loads(got)["error"], bad
    assert door.ask("POST", "/api/run", b"[")[0] == 400 and not door.desk.jobs


def test_compare_with_limits_and_a_book_of_goods(door):
    old, now = door.put("まえ.png", _png()), door.put("いま.png", _png(True, 2))
    job = door.run("compare", {"ref": [old], "test": [now]}, options={"spacing": ".1"}, limits={"length_mm": ".5"})
    assert job["state"] == "done" and job["code"] == 1 and "基準を超えた物がある" in job["judged"] and "結果を見る.html" in job["files"], job["said"]
    for name in job["files"]:
        assert door.ask("GET", "/answers/" + urllib.parse.quote(job["at"] + "/" + name))[0] == 200
    goods = [door.put(f"良品{k}.png", _png(seed=10 + k)) for k in range(4)]
    assert door.run("normal", {"goods": goods}, options={"name": "板 A"})["state"] == "done"
    assert json.loads(door.ask("GET", "/api/state")[1])["books"] == ["板 A"]
    assert door.ask("POST", "/api/run", {"what": "normal", "files": {"goods": goods}, "options": {"name": "板 A"}})[0] == 400          # 黙って上書きしない
    assert door.run("book", {"test": [now]}, options={"book": "板 A"})["code"] == 1


def test_goods_on_a_table_can_be_learned_without_the_table(door):
    """台の上で撮った良品：「物の上だけを見る」を入れると、台は比べていない所になる。入れなければ、台も比べる"""
    goods = [door.put(f"良品{k}.png", cv2.imencode(".png", np.uint8(np.clip(on_a_table(k), 0, 255)))[1].tobytes()) for k in range(6)]
    missing = {}
    for name, more in (("台も", {}), ("物だけ", {"thing": True})):
        job = door.run("normal", {"goods": goods}, options={"name": name, **more})
        assert job["state"] == "done", job["said"]
        gone = normal.load(door.desk.books / f"{name}.npz").missing
        missing[name] = 0. if gone is None else gone.mean()
    assert missing["台も"] < .1 and missing["物だけ"] > .4, missing


def test_the_sample_answers_and_the_judging_can_be_taken_up_again(door):
    got = json.loads(door.ask("POST", "/api/sample", {})[1])
    job = door.run("compare", {k: [got[k]["no"]] for k in ("ref", "test")}, options={"names": got["names"]["no"]})
    assert job["code"] == 1 and job["names"] == ["sample_before.png", "sample_after.png"], job["said"]
    data = json.loads(door.ask("GET", "/answers/" + urllib.parse.quote(job["at"] + "/結果データ.json"))[1])
    parts = {n["name"] for c in data["changes"] for n in c.get("names", []) if n["of_it"] > .5}
    assert parts == {"R3", "R4"} and len(data["bundles"]) == 4
    one = json.loads(door.ask("GET", "/api/history")[1])[0]
    assert one["at"] == job["at"] and one["left"] is None
    put = {"marks": [[1, "ok"], [2, "again"], [3, "ほかの言葉"]], "left": 2}
    assert door.ask("POST", "/api/marks/" + job["at"], put)[0] == 200
    assert json.loads(door.ask("GET", "/api/marks/" + job["at"])[1]) == {"marks": [[1, "ok"], [2, "again"]], "left": 2}
    assert json.loads(door.ask("GET", "/api/history")[1])[0]["left"] == 2
    for said, kept in (("0110", {"looked": "0110"}), ("<b>", {}), (None, {})):         # 大きく見た升目。0 と 1 の並びだけを覚える
        door.ask("POST", "/api/marks/" + job["at"], {**put, "looked": said})
        assert json.loads(door.ask("GET", "/api/marks/" + job["at"])[1]) == {"marks": [[1, "ok"], [2, "again"]], "left": 2, **kept}
    again = json.loads(door.ask("GET", "/api/past/" + job["at"])[1])
    assert again["files"] == job["files"] and not any(n.startswith(".") for n in again["files"])
    assert door.ask("GET", f"/answers/{job['at']}/.about.json")[0] == 400 and door.ask("GET", "/api/past/..")[0] == 400


def test_one_slice_of_many_or_all_of_them(door, tmp_path):
    """何枚も入ったファイル：選んだ一枚だけか、立体として全部。一枚ずつに分かれた断面は、まとめて一つにする"""
    r = np.random.default_rng(3)
    y, x = np.mgrid[:60, :70]
    v = [100 + 20 * np.sin(x / 9) + 15 * np.cos(y / 8) + 6 * np.sin(np.arange(24)[:, None, None] / 3 + x / 20) + r.normal(0, 1.5, (24, 60, 70)) for _ in "ab"]
    v[1][16:20, 30:36, 40:46] += 40
    raw = []
    for q in v:
        np.save(tmp_path / "v.npy", np.float32(q))
        raw.append((tmp_path / "v.npy").read_bytes())
    a, b = (door.put(n, q) for n, q in zip(("a.npy", "b.npy"), raw))
    assert door.ask("GET", "/api/show/" + urllib.parse.quote(b + "#18"))[0] == 200
    assert door.ask("GET", "/api/show/" + urllib.parse.quote(b + "#99"))[0] == 400
    assert door.run("compare", {"ref": [a + "#2"], "test": [b + "#2"]}, options={"field": "values"})["code"] == 0
    assert door.run("compare", {"ref": [a + "#18"], "test": [b + "#18"]}, options={"field": "values"})["code"] == 1
    assert door.run("compare", {"ref": [a + "#2"], "test": [b + "#2"]}, options={"field": "values", "solid": True})["code"] == 1
    heaps = []
    for q in v:
        nos = []
        for k, s in enumerate(q):
            dicom(tmp_path / "s.dcm", np.int16(np.rint(s * 10)), slope=.1, spacing=(1., 1.), signed=True, position=2. * k)
            nos.append(door.put(f"IM{k:03d}.dcm", (tmp_path / "s.dcm").read_bytes()))
        code, got = door.ask("POST", "/api/stack", {"nos": nos[::-1]})                # 渡す順は問わない。断面の位置で並べる
        assert code == 200
        heaps.append(json.loads(got)["no"])
    job = door.run("compare", {"ref": [heaps[0]], "test": [heaps[1]]}, options={"field": "values", "solid": True})
    assert job["code"] == 1 and "断面 1" in job["said"] and "mm" in job["said"], job["said"]
    assert door.ask("POST", "/api/run", {"what": "motion", "files": {"ref": [a], "test": [b]}, "options": {"solid": True}})[0] == 400


@pytest.mark.skipif(sys.platform == "win32", reason="Windows には、この止め方が無い")
def test_nothing_is_left_when_stopped_from_outside(tmp_path):
    run = subprocess.Popen([sys.executable, "-m", "zreso", "app", "--no-open", "--home", str(tmp_path / "h")], stdout=subprocess.PIPE, text=True, cwd=Path(app.__file__).parent.parent,
                           env={**__import__("os").environ, "TMPDIR": str(tmp_path), "PYTHONUTF8": "1"})
    assert "http://127.0.0.1:" in run.stdout.readline()
    assert list(tmp_path.glob("zreso_*"))
    run.send_signal(signal.SIGTERM)
    assert run.wait(20) == 0 and not list(tmp_path.glob("zreso_*"))
