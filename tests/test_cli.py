import json

import cv2
import numpy as np
import pytest

from make import balls
from zreso.cli import main


@pytest.fixture
def pair(tmp_path):
    a = balls((160, 200), [((80, 60), 20, 1500)], 1000)
    b = a.copy()
    b[60:70, 130:140] += 90
    for s, (n, v) in enumerate((("前", a), ("今", b))):
        cv2.imencode(".png", np.rint(v + np.random.default_rng(s).normal(0, 6, v.shape)).astype(np.uint16))[1].tofile(tmp_path / f"{n}.png")
    return tmp_path


def test_compare(pair, capsys):
    assert main(["compare", str(pair / "前.png"), str(pair / "今.png"), "-o", str(pair / "答え"), "--spacing", "0.2"]) == 1
    said = capsys.readouterr().out
    got = json.loads((pair / "答え/結果データ.json").read_text(encoding="utf-8"))
    assert "増えた" in said and "mm" in said and abs(got["changes"][0]["mm2"] - 4) < 1.2 and "_" not in got
    assert cv2.imdecode(np.fromfile(pair / "答え/前と今を並べた図.png", np.uint8), 1).shape == (160, 408, 3) and (pair / "答え/変化した所.png").exists()
    assert main(["compare", str(pair / "前.png"), str(pair / "前.png")]) == 0


def test_things_and_follow(pair, capsys):
    assert main(["things", str(pair / "前.png"), "-o", str(pair / "t")]) == 0 and (pair / "t/物の番号.png").exists()
    assert main(["follow", str(pair / "前.png"), str(pair / "今.png"), "-o", str(pair / "f")]) == 0
    assert "新しく現れた" in capsys.readouterr().out and (pair / "f/番号_02.png").exists() and json.loads((pair / "f/変化の記録.json").read_text(encoding="utf-8"))["things"]


def test_failures_are_not_mistaken_for_differences(pair, capsys):
    (pair / "file").write_text("x")
    (pair / "bad.json").write_text('{"leest": 3}')
    for extra in (["--field", "nai"], ["--field", str(pair / "bad.json")], ["-o", str(pair / "file")], ["--spacing", "0"], ["--page", "4"]):
        assert main(["compare", str(pair / "前.png"), str(pair / "今.png"), *extra]) == 2, extra
    assert main(["compare", str(pair / "nai.png"), str(pair / "今.png")]) == 2
    assert "できません" in capsys.readouterr().err
