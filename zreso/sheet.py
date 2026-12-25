"""シートの番号：物に貼り付けたマス目。「この番号の位置に、この画素・この群（物・違い）がある」を、一つの表にする。

  貼る所    前の絵（基準）の座標に貼る。今の絵には、位置合わせとなだらかなずれを通して写す。
           だから撮り方がずれても、C-7 はいつも物の同じ所を指す
  番号     行は上から A, B, … Z, AA …、列は左から 1, 2, …。通し番号は 1 から（行 × 列数 ＋ 列）。0 は、シートの外
  表      番号ごとに、画素の数・見えた割合・前と今の値・差と ±・乗っている物の番号・違いの番号と、それぞれの割合

番号は座標から計算で出すので、画素ごとに覚えておく必要は無い。同じ基準の絵とマスの大きさなら、次に撮った時も同じ番号になる。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import align as AL
from .base import CompareError, digits
from .say import phrase
from .work import median

ACROSS = 16                  # 長い辺を、およそ何マスに分けるか
NICE = (1, 2, 2.5, 5, 10)    # きりの良い大きさ
FEWEST = 20                  # 変わっていないマスがこれより少なければ、マスごとの差の ± は言わない


@dataclass(frozen=True)
class Sheet:
    width: int               # 貼った絵（基準）の画素
    height: int
    cell: tuple[float, float]                # マスの大きさ px（たて, よこ）
    mm: float | None = None                  # マスの大きさ mm（間隔が分かる時）

    @property
    def rows(self) -> int:
        return int(np.ceil(self.height / self.cell[0] - 1e-9))

    @property
    def cols(self) -> int:
        return int(np.ceil(self.width / self.cell[1] - 1e-9))

    def name(self, no: int) -> str:
        if not 1 <= no <= self.rows * self.cols:
            raise CompareError(phrase("位置番号 {0} はありません（1〜{1}）", no, self.rows * self.cols))
        r, c = divmod(int(no) - 1, self.cols)
        return f"{letters(r)}-{c + 1}"

    def number(self, name: str) -> int:
        """C-7 → 通し番号"""
        try:
            r, c = name.strip().upper().split("-")
            row, col = 0, int(c)
            for k in r:
                if not "A" <= k <= "Z":
                    raise ValueError
                row = row * 26 + ord(k) - 64
        except ValueError:
            raise CompareError(phrase("マスの番号は C-7 の形です：{0}", name)) from None
        if not (1 <= row <= self.rows and 1 <= col <= self.cols):
            raise CompareError(phrase("位置番号 {0} はありません（A-1〜{1}-{2}）", name, letters(self.rows - 1), self.cols))
        return (row - 1) * self.cols + col

    def box(self, no: int) -> list:
        """そのマスの枠（貼った絵の画素：x, y, 幅, 高さ）"""
        r, c = divmod(int(no) - 1, self.cols)
        y, x = r * self.cell[0], c * self.cell[1]
        return [round(v, 2) for v in (x, y, min(self.cell[1], self.width - x), min(self.cell[0], self.height - y))]


def letters(r: int) -> str:
    out = ""
    r += 1
    while r:
        r, k = divmod(r - 1, 26)
        out = chr(65 + k) + out
    return out


def make(shape, spacing=None, cell: float | None = None) -> Sheet:
    """shape は貼る絵の（たて, よこ）。cell は px、間隔が分かる時は mm。無ければ、きりの良い大きさを選ぶ"""
    h, w = shape[:2]
    gap = tuple(float(v) for v in spacing[-2:]) if spacing else (1., 1.)
    if cell is None:
        want = max(h * gap[0], w * gap[1]) / ACROSS
        step = 10. ** np.floor(np.log10(want))
        sizes = [step * k for k in NICE] + [step / t * k for t in (10, 100) for k in NICE[:-1]]
        fit = [v for v in sizes if 2 * max(gap) <= v < 2 * min(h * gap[0], w * gap[1])]             # 細長い絵では、短い辺にも入る大きさ
        cell = min(fit, key=lambda v: abs(np.log(v / want))) if fit else 2 * max(gap)
        return Sheet(w, h, tuple(cell / g for g in gap), float(cell) if spacing else None)
    px = tuple(cell / g for g in gap)
    if min(px) < 2:
        raise CompareError("マスが細か過ぎます（2 px 以上にしてください）")
    if px[0] >= 2 * h or px[1] >= 2 * w:
        raise CompareError("マスが、画像より大きいです")
    return Sheet(w, h, px, float(cell) if spacing else None)


def on_sheet(laid: AL.Laid | None, shape, k: float = 1., full=None) -> tuple[np.ndarray, np.ndarray]:
    """今の絵の画素ごとの、貼った絵での場所（x, y。画素の左上の角が 0）。k, full：縮めて比べた時の、元の大きさが何倍かと、元の大きさ"""
    h, w = shape[:2]
    if laid is None:
        y, x = np.mgrid[:h, :w].astype(np.float32)
    else:
        x, y = AL.where(laid, h, w)
    x, y = (x + .5) * k, (y + .5) * k                         # 画素のまん中が整数なので、画素の左上の角を 0 にそろえる
    if k != 1:
        back = np.float32([[1 / k, 0, .5 / k - .5], [0, 1 / k, .5 / k - .5]])
        x, y = (cv2.warpAffine(v, back, full[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for v in (x, y))
    return x, y


def put(sheet: Sheet, laid: AL.Laid | None, shape, k: float = 1., full=None) -> np.ndarray:
    """今の絵の画素ごとの、シートの通し番号（シートの外は 0）"""
    x, y = on_sheet(laid, shape, k, full)
    r, c = np.floor(y / sheet.cell[0]).astype(np.int32), np.floor(x / sheet.cell[1]).astype(np.int32)
    inside = (x >= 0) & (y >= 0) & (x < sheet.width) & (y < sheet.height)
    return np.where(inside, r * sheet.cols + c + 1, 0).astype(np.int32)


def table(sheet: Sheet, cells: np.ndarray, see: np.ndarray, old: np.ndarray, now: np.ndarray, diff: np.ndarray, marks: np.ndarray, sure: int, things: np.ndarray | None = None) -> list[dict]:
    """番号 → 画素 → 群 の表。marks の 1〜sure は違い、それより上は弱い候補。things は、今の絵の物の番号（無ければ省く）。絵に写っていないマスは出さない"""
    n = sheet.rows * sheet.cols + 1
    flat = cells.ravel()
    px, seen = np.bincount(flat, minlength=n), np.bincount(flat, see.ravel(), n)
    mean = lambda v: np.bincount(flat, np.where(see, np.nan_to_num(v), 0).ravel(), n) / np.maximum(seen, 1)      # noqa: E731
    was, new, gap = (mean(v if v.ndim == 2 else v.mean(-1)) for v in (old, now, diff))
    calm = np.bincount(flat, ((marks > 0) & see).ravel(), n) == 0
    full = calm & (seen >= .9 * np.prod(sheet.cell))
    full[0] = False
    # ±：何も変わっていないマスどうしの、差のばらつき。画素が少ないマスほど大きい
    wide = 1.4826 * float(median(np.abs(gap[full] - median(gap[full])))) if full.sum() >= FEWEST else None
    held = lambda lab: _held(flat, lab.ravel(), n)            # noqa: E731
    hits, groups = held(marks), held(things) if things is not None else {}
    whole = {k: np.bincount(lab.ravel()) for k, lab in (("m", marks), ("t", things)) if lab is not None}
    out = []
    for no in np.flatnonzero(px):
        if no == 0:
            continue
        row = {"cell": sheet.name(no), "no": int(no), "box": sheet.box(no), "px": int(px[no]), "seen": round(float(seen[no] / px[no]), 3)}
        if seen[no]:
            row.update(was=digits(was[no]), now=digits(new[no]), difference=[digits(gap[no]), None if wide is None else digits(wide * float(np.sqrt(np.prod(sheet.cell) / seen[no])))])
        share = lambda k, count, kind: {"no": int(k), "px": int(count), "of_cell": round(float(count / px[no]), 3), "of_it": round(float(count / whole[kind][k]), 3)}      # noqa: E731
        row["changes"] = [share(k, v, "m") for k, v in hits.get(int(no), []) if k <= sure]
        maybe = [share(k, v, "m") for k, v in hits.get(int(no), []) if k > sure]
        if maybe:
            row["maybe"] = maybe
        if things is not None:
            row["things"] = [share(k, v, "t") for k, v in groups.get(int(no), [])]
        out.append(row)
    return out


def add(got: dict, ref, test, cell: float | None = None, things: np.ndarray | None = None) -> Sheet | None:
    """compare・past の答えに、シートを足す：sheet（貼り方）・cells（表）・違いごとの cells（乗っているマスの名前。多い順）"""
    x = got["_"]
    if x.get("marks") is None:
        return None
    k, small = x.get("scale", 1.), x.get("small", x)["marks"].shape
    sheet = make([round(v * k) for v in x["base"]], ref.spacing and tuple(v / k for v in ref.spacing), cell)
    cells = put(sheet, x["laid"], small, k, x["marks"].shape)
    now = np.nan_to_num(np.asarray(test.values, np.float32))
    got["cells"] = table(sheet, cells, x["see"], x["ref"], now, x["diff"], x["marks"], len(got["changes"]), things)
    on = told(got["cells"])
    on.update(told(got["cells"], "maybe"))
    for c in got["changes"] + got["maybe"]:
        c["cells"] = on.get(c["no"], [])
    got["sheet"] = {"rows": sheet.rows, "cols": sheet.cols, "cell_px": [round(v, 3) for v in sheet.cell[::-1]], "cell_mm": sheet.mm, "on": ref.name}
    x["cells"] = cells
    return sheet


def _held(flat, lab, n) -> dict:
    """マスの通し番号 → [(群の番号, 画素の数)…]（多い順）"""
    at = lab > 0
    many = int(lab.max(initial=0)) + 1
    pair, count = np.unique(flat[at].astype(np.int64) * many + lab[at], return_counts=True)
    out: dict = {}
    for p, c in zip(pair, count):
        cell, k = divmod(int(p), many)
        out.setdefault(cell, []).append((k, int(c)))
    return {k: sorted(v, key=lambda q: -q[1]) for k, v in out.items()}


def told(rows: list[dict], key: str = "changes") -> dict:
    """群の番号 → 乗っているマスの名前（多い順）"""
    out: dict = {}
    for r in rows:
        for q in r.get(key, []):
            out.setdefault(q["no"], []).append((q["px"], r["cell"]))
    return {k: [c for _, c in sorted(v, key=lambda q: -q[0])] for k, v in out.items()}
