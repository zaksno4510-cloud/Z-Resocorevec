"""同じ所の違いを、一か所にまとめる番号"""
import cv2
import numpy as np

from zreso import api, bundle


def row(no, **more):
    return {"no": no, "kind": "変わった", **more}


def gather(marks, *rows, sorts=None):
    return [b["rows"] for b in bundle.add({"changes": list(rows), "_": {"marks": marks}}, sorts)]


def sheet():
    return np.zeros((300, 400), np.int32)


def test_the_old_and_the_new_outline_of_one_part():
    """ずれた部品の、元の枠の残りと今の枠。どちらも相手の中には入りきらないが、包んだ形はほとんど同じ"""
    m = sheet()
    cv2.rectangle(m, (100, 100), (160, 190), 1, 2)
    m[100:104, 100:160] = 0
    cv2.rectangle(m, (107, 94), (167, 184), 2, 2)
    m[250:254, 60:200] = 3                                    # 離れた傷は、別のまま
    assert gather(m, row(1), row(2), row(3)) == [[1, 2], [3]]


def test_a_shifted_frame_split_in_two_is_one_place():
    """斜めにずれた枠は、左下と右上の二つに割れる。合わせて輪になり、中の文字も同じ所。輪に端が触れた長い傷は、別のまま"""
    m = sheet()
    cv2.polylines(m, [np.int32([(100, 104), (100, 190), (156, 190)])], False, 1, 5)
    cv2.polylines(m, [np.int32([(104, 100), (160, 100), (160, 186)])], False, 2, 5)
    m[140:150, 107:140] = 3                                   # 枠のすぐそば
    cv2.line(m, (166, 150), (330, 220), 4, 3)
    assert gather(m, row(1), row(2), row(3), row(4)) == [[1, 2, 3], [4]]


def test_two_cracks_that_cross_stay_apart():
    m = sheet()
    cv2.line(m, (50, 50), (250, 200), 1, 3)
    cv2.line(m, (50, 200), (250, 50), 2, 3)
    assert gather(m, row(1), row(2)) == [[1], [2]]


def test_frame_body_and_letters_are_one_place():
    m = sheet()
    m[100:200, 100:180] = 1
    cv2.rectangle(m, (97, 97), (182, 202), 2, 2)
    m[140:142, 97:100] = 0                                    # 枠が少し切れていても
    m[140:155, 120:150] = 3
    m[20:30, 20:30] = 4
    assert gather(m, row(1), row(2), row(3), row(4)) == [[1, 2, 3], [4]]


def test_near_but_apart_stays_apart():
    m = sheet()
    m[100:120, 100:120], m[100:120, 124:144] = 1, 2
    assert gather(m, row(1), row(2)) == [[1], [2]]


def test_a_flaw_in_the_bend_of_a_long_crack_stays_apart():
    m = sheet()
    cv2.polylines(m, [np.int32([[50, 250], [60, 60], [300, 50]])], False, 1, 3)
    m[100:112, 100:112] = 2
    assert gather(m, row(1), row(2)) == [[1], [2]]


def test_a_change_of_the_whole_picture_swallows_nothing():
    m = sheet()
    m[2:-2, 2:-2] = 1
    m[100:120, 100:120] = 2
    assert gather(m, row(1), row(2)) == [[1], [2]]


def test_moved_and_named_parts_are_joined_and_every_row_is_kept():
    m = sheet()
    m[50:60, 50:60], m[50:60, 200:210], m[200:205, 50:60], m[200:205, 90:100] = 1, 2, 3, 4
    on = [{"name": "R4", "of_it": 1., "of_part": .2}]
    got = {"changes": [row(1, to=2), row(2, came_from=1), row(3, names=on), row(4, names=on)], "_": {"marks": m}}
    many = bundle.add(got, {"split": [1, 3], "clear": [2, 4], "place": [], "faint": []})
    assert [(b["rows"], b["lead"], b["sort"]) for b in many] == [([1, 2], 1, "place"), ([3, 4], 3, "clear")]
    assert [c["bundle"] for c in got["changes"]] == [1, 1, 2, 2]


def test_api_tells_bundles():
    a = np.random.default_rng(1).normal(150, 2, (200, 260)).astype(np.float32)
    b = np.random.default_rng(2).normal(150, 2, (200, 260)).astype(np.float32)
    b[80:100, 80:110] -= 60
    got = api.inspect(b, before=a)
    rows = [f["no"] for f in got["findings"] if f["certain"]]
    assert rows and sorted(n for q in got["bundles"] for n in q["rows"]) == rows
