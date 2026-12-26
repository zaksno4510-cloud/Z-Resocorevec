import struct

import cv2
import numpy as np
import pytest

from make import dicom
from zreso import dicom as D, volume
from zreso.read import ReadError, pages, read


def png(path, a):
    cv2.imencode(path.suffix, a)[1].tofile(path)


def test_16bit_stays(tmp_path):
    """元の入り口は、CT の 512 段階を 17 段階に、16 bit の連番を真っ白にした"""
    a = np.arange(512, dtype=np.uint16).reshape(16, 32) + 900
    png(tmp_path / "レントゲン.png", a)
    p = read(tmp_path / "レントゲン.png")
    assert np.array_equal(p.stored, a) and p.stored.dtype == np.uint16 and p.spacing is None and p.unit is None


def test_same_value_whatever_the_brightest(tmp_path):
    for top in (200, 255, 256, 60000):
        a = np.full((20, 20), 100, np.uint16)
        a[0, 0] = top
        png(tmp_path / "a.png", a)
        assert read(tmp_path / "a.png").values[5, 5] == 100


def test_float_and_missing(tmp_path):
    a = np.linspace(-1000, 2000, 400, dtype=np.float32).reshape(20, 20)
    a[3, 4] = np.nan
    png(tmp_path / "a.tif", a)
    p = read(tmp_path / "a.tif")
    assert np.array_equal(p.stored, a, equal_nan=True) and p.missing.sum() == 1 and p.limits is None


def test_colour_order_and_grey_in_three(tmp_path):
    a = np.zeros((20, 20, 3), np.uint8)
    a[..., 2] = 200                                          # cv2 では赤
    png(tmp_path / "a.png", a)
    assert read(tmp_path / "a.png").stored[0, 0].tolist() == [200, 0, 0]
    png(tmp_path / "g.png", np.dstack([np.arange(400).reshape(20, 20).astype(np.uint8)] * 3))
    assert read(tmp_path / "g.png").stored.ndim == 2


def test_clipped(tmp_path):
    a = np.random.default_rng(0).integers(500, 3000, (60, 60)).astype(np.uint16)
    a[:10, :10] = 4095                                       # 12 bit の上の端
    png(tmp_path / "a.png", a)
    c = read(tmp_path / "a.png").clipped
    assert c[:10, :10].all() and c.sum() == 100


def test_a_tif_of_slices_can_be_a_solid(tmp_path):
    slices = [np.full((20, 24), k * 1000, np.uint16) for k in range(3)]
    cv2.imencodemulti(".tif", slices)[1].tofile(tmp_path / "m.tif")
    got = volume.read(tmp_path / "m.tif", (2., 1., 1.))
    assert pages(tmp_path / "m.tif") == 3 and got.values.shape == (3, 20, 24) and got.values[2, 5, 5] == 2000 and got.spacing == (2., 1., 1.)
    cv2.imencodemulti(".tif", [np.dstack([s, s // 2, s // 3]) for s in slices])[1].tofile(tmp_path / "c.tif")
    with pytest.raises(ReadError, match="白黒"):
        volume.read(tmp_path / "c.tif")


def test_many_pages_are_not_guessed(tmp_path):
    pages = [np.full((20, 20), k * 1000, np.uint16) for k in range(3)]
    cv2.imencodemulti(".tif", pages)[1].tofile(tmp_path / "m.tif")
    with pytest.raises(ReadError, match="3 枚"):
        read(tmp_path / "m.tif")
    assert read(tmp_path / "m.tif", page=2).stored[0, 0] == 2000
    with pytest.raises(ReadError):
        read(tmp_path / "m.tif", page=3)


@pytest.mark.parametrize("name,data", [("a.png", b""), ("a.png", b"xx" * 50), ("a.txt", b"hello"), ("a.dcm", b"\0" * 128 + b"DICM"), ("a.dcm", b"\0" * 128 + b"DICM\x02\x00"), ("a.npy", b"zz")])
def test_broken_files_say_so(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(ReadError, match="^a\\."):
        read(tmp_path / name)


def test_dicom_units_and_places(tmp_path):
    a = np.arange(-300, 300, dtype=np.int16).reshape(20, 30)
    dicom(tmp_path / "a", a, 2., -24., (.5, .7), signed=True, padding=-300)
    p = read(tmp_path / "a")
    assert np.array_equal(p.stored, a) and p.unit == "HU" and p.spacing == (.5, .7) and p.values[0, 1] == -299 * 2 - 24 and np.isnan(p.values[0, 0])
    assert "HIMITSU" not in repr(p) + repr(D.read((tmp_path / "a").read_bytes()))           # 患者の名前は返さない


def test_dicom_cut_off_anywhere(tmp_path):
    dicom(tmp_path / "a", np.ones((8, 8), np.uint16))
    raw = (tmp_path / "a").read_bytes()
    for n in range(132, len(raw) - 1, 3):
        with pytest.raises((D.DicomError, struct.error, IndexError)):
            D.read(raw[:n])


def test_dicom_agrees_with_pydicom():
    """答え合わせだけに使う（ソフトは pydicom を使わない）"""
    pydicom = pytest.importorskip("pydicom")
    from pathlib import Path
    n = 0
    for f in sorted((Path(pydicom.__file__).parent / "data/test_files").glob("*.dcm")):
        try:
            got = D.read(f.read_bytes())
        except D.DicomError:
            continue
        ds = pydicom.dcmread(f)
        if ds.PhotometricInterpretation == "YBR_FULL":
            continue
        assert np.array_equal(got["stored"].reshape(ds.pixel_array.shape), ds.pixel_array), f.name
        n += 1
    assert n >= 15


def test_volume_is_sorted_by_place(tmp_path):
    for name, z in (("a", 6.), ("b", 0.), ("c", 3.)):
        dicom(tmp_path / name, np.full((16, 16), int(z), np.uint16), spacing=(.5, .5), position=z)
    v = volume.read(tmp_path)
    assert v.values[:, 0, 0].tolist() == [0, 3, 6] and v.spacing == (3., .5, .5) and v.unit == "HU"
    dicom(tmp_path / "d", np.ones((16, 16), np.uint16), spacing=(.5, .5), position=15.)
    with pytest.raises(ReadError, match="抜けた"):
        volume.read(tmp_path)


def test_a_png_that_was_once_a_jpeg_is_told(tmp_path):
    import cv2
    r = np.random.default_rng(0)
    v = np.uint8(np.clip(cv2.GaussianBlur(r.normal(0, 60, (200, 260)).astype(np.float32), (0, 0), 3) * 4 + 128, 0, 255))
    cv2.imwrite(str(tmp_path / "a.png"), v)
    cv2.imwrite(str(tmp_path / "b.png"), cv2.imdecode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 0)[3:, 5:])
    assert not read(tmp_path / "a.png").notes and len(read(tmp_path / "b.png").notes) == 1
