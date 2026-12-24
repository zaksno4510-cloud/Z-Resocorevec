"""シートの番号：物に貼り付けたマス目。「この番号の位置に、この画素・この群（物・違い）がある」を、一つの表にする。

  貼る所    前の絵（基準）の座標に貼る。今の絵には、位置合わせとなだらかなずれを通して写す。
           だから撮り方がずれても、C-7 はいつも物の同じ所を指す
  番号     行は上から A, B, … Z, AA …、列は左から 1, 2, …。通し番号は 1 から（行 × 列数 ＋ 列）。0 は、シートの外
  表      番号ごとに、画素の数・見えた割合・前と今の値・差と ±・乗っている物の番号・違いの番号と、それぞれの割合

番号は座標から計算で出すので、画素ごとに覚えておく必要は無い。同じ基準の絵とマスの大きさなら、次に撮った時も同じ番号になる。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import align as AL
from .say import phrase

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
            raise ValueError(phrase("シートに {0} 番はありません（1〜{1}）", no, self.rows * self.cols))
        r, c = divmod(int(no) - 1, self.cols)
        return phrase("{0}-{1}", letters(r), c + 1)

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
            raise ValueError(phrase("マスの番号は C-7 の形です：{0}", name)) from None
        if not (1 <= row <= self.rows and 1 <= col <= self.cols):
            raise ValueError(phrase("シートに {0} はありません（A-1〜{1}-{2}）", name, letters(self.rows - 1), self.cols))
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
        cell = min((step * k for k in NICE), key=lambda v: abs(np.log(v / want)))
    px = tuple(cell / g for g in gap)
    if min(px) < 2:
        raise ValueError("マスが細か過ぎます（2 px 以上にしてください）")
    if px[0] >= 2 * h or px[1] >= 2 * w:
        raise ValueError("マスが、絵より大きいです")
    return Sheet(w, h, px, float(cell) if spacing else None)


def put(sheet: Sheet, laid: AL.Laid | None, shape) -> np.ndarray:
    """今の絵の画素ごとの、シートの通し番号（シートの外は 0）"""
    h, w = shape[:2]
    if laid is None:
        y, x = np.mgrid[:h, :w].astype(np.float32)
    else:
        x, y = AL.where(laid, h, w)
    x, y = x + .5, y + .5                                     # 画素のまん中が整数なので、画素の左上の角を 0 にそろえる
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
    wide = 1.4826 * float(np.median(np.abs(gap[full] - np.median(gap[full])))) if full.sum() >= FEWEST else None
    held = lambda lab: _held(flat, lab.ravel(), n)            # noqa: E731
    hits, groups = held(marks), held(things) if things is not None else {}
    whole = {k: np.bincount(lab.ravel()) for k, lab in (("m", marks), ("t", things)) if lab is not None}
    out = []
    for no in np.flatnonzero(px):
        if no == 0:
            continue
        row = {"cell": sheet.name(no), "no": int(no), "box": sheet.box(no), "px": int(px[no]), "seen": round(float(seen[no] / px[no]), 3)}
        if seen[no]:
            row.update(was=round(float(was[no]), 4), now=round(float(new[no]), 4),
                       difference=[round(float(gap[no]), 4), None if wide is None else round(wide * float(np.sqrt(np.prod(sheet.cell) / seen[no])), 4)])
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
    sheet = make(x["base"], ref.spacing, cell)
    cells = put(sheet, x["laid"], x["marks"].shape)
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
    pair, count = np.unique(flat[at].astype(np.int64) * (int(lab.max(initial=0)) + 1) + lab[at], return_counts=True)
    out: dict = {}
    for p, c in zip(pair, count):
        cell, k = divmod(int(p), int(lab.max()) + 1)
        out.setdefault(cell, []).append((k, int(c)))
    return {k: sorted(v, key=lambda q: -q[1]) for k, v in out.items()}


def told(rows: list[dict], key: str = "changes") -> dict:
    """群の番号 → 乗っているマスの名前（多い順）"""
    out: dict = {}
    for r in rows:
        for q in r.get(key, []):
            out.setdefault(q["no"], []).append((q["px"], r["cell"]))
    return {k: [c for _, c in sorted(v, key=lambda q: -q[0])] for k, v in out.items()}
