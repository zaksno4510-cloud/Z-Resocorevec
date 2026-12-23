"""答えの分かっている絵で、画像解析の部品が「何割見つけ、何回間違えて知らせるか」を数で言う台。

    python bench.py make  <素材フォルダ> [--seed 1] [--fields xray,ct,surface,cel]
    python bench.py make  <素材フォルダ> --seed 2 --only-clean 32        余計な知らせだけを数える組
    python bench.py make-solid <素材フォルダ> --seed 1                  断面を重ねた立体（CT に似せた物）
    python bench.py make-series <素材フォルダ> --seed 1                 同じ物を、日を変えて 5 回撮った組（今だけ・途中から・濃くなる・広がる）
    python bench.py make-motion <素材フォルダ> --seed 1                 どこが何 px 動いたかが分かっている組
    python bench.py motion <素材フォルダ> --detector <部品.py>:<関数>   動きを測る部品の、誤差と ± の正しさ
    python bench.py run   <素材フォルダ> --detector <部品.py>:<関数> [-o 結果.json]
    python bench.py check <前の結果.json> <今の結果.json>          悪くなった分野があれば、戻り値 1

素材は make で一度に作り、run では作らない（素材を見ながら部品を合わせ込まないため）。
seed 1 は作る時に使ってよい組。seed 1001 以上は「合格の判定だけ」に使う組で、これを見て値を直さない。

部品の約束：関数(基準の絵のパス, 調べる絵のパス) -> [{"box": [x, y, 幅, 高さ], "score": 数（無くてもよい）}, …]
絵はパスで渡す。読み込みで階調を失う間違いも、いっしょに測るため。

分野（どれも合成。本物の代わりにはならない。最初のふるいに使う）：
  xray     16 bit。厚みのむらと溶接の盛り上がりがあり、丸い空洞が暗く写る
  ct       12 bit の値を 16 bit の入れ物に入れた物。0 = -1024 HU。丸い病変が少し明るい
  surface  8 bit。ざらついた面に、細いひび
  cel      8 bit。平らな色と線の絵。色の違う斑点（元のソフトの得意な所。比べる相手）
  photon   16 bit。光の粒の数。明るい所ほど雑音が大きい（蛍光・天体・線量の少ない撮影）
  thermal  32 bit 小数の TIFF。℃、負の値と、読めなかった所（NaN）がある
  colour   8 bit の色。明るさは同じで、色合いだけが違う傷（病理の染め・作物・印刷）
  weave    8 bit。くり返しの目（布・網・加工の跡）。雑音がとなりとつながっている
  雑音にくせのある四つ（--fields streak,cloud,grid,soft と書いた時だけ作る）。どれも 16 bit で、傷も絵もレンズのぼけ .9 px を通る：
  streak   行ごとに明るさが揺れる横しま（走査・ライン カメラ）
  cloud    ゆっくりした雲状のむら（散乱線・超音波・フィルムの粒）。広いむらほど強い
  grid     撮るたびに位相の変わる、細かい網目の干渉
  soft     雑音も傷も、いっしょにならした絵。くせを引いても得はしないはずの組（得をしたら、どこかがおかしい）
xray〜cel より後ろは、半分の組で、置き直しのずれと別に、照明（露出）も変わる。
傷の強さ cnr = 傷とまわりの差 ÷ 雑音の標準偏差。大きさ size = 直径（ひびは長さ）px。
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):       # 組ごとに並べて走らせるので、一つずつは 1 本で
    os.environ.setdefault(_k, "1")

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

FIELDS = ("xray", "ct", "surface", "cel", "photon", "thermal", "colour", "weave", "streak", "cloud", "grid", "soft")       # 足す時は後ろへ（前の素材が変わらないように）
USUAL = FIELDS[:8]                    # 何も書かない時に作る分野
PAIRS, CLEAN, PER = 16, 6, 5          # 傷のある組、傷の無い組、1 枚の傷の数：分野ごとに 80 個（当たり外れの POD は 60 個以上が目安）
SIDE = 512
CNR = (1.0, 60.0)                     # 強さは対数で均等に振る
WIDE = 25.0                           # 傷の外枠の何倍までの知らせを、当たりと認めるか（画面全体を囲んで当てるのを防ぐ）
NEAR = 3                              # px：知らせの枠の外、ここまでは当たり


def _noise(rng, sigma, blur=0.7):
    n = cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), blur)
    return n * (sigma / n.std())


def _scene(field, rng):
    """(雑音の無い絵, 雑音の標準偏差, 入れ物の型, 上限, 傷の向き)"""
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32) / SIDE
    if field == "xray":
        s = 24000 + 9000 * x + 3000 * y
        at = .5 + .03 * np.sin(2 * np.pi * (3 * x + rng.random()))
        s = s - 7000 * np.exp(-((y - at) / .09) ** 2)
        for _ in range(6):                                  # 位置合わせの手がかり（刻印・IQI のような物）
            cx, cy = rng.integers(20, SIDE - 60, 2)
            m = np.zeros((SIDE, SIDE), np.uint8)            # OpenCV 5 の putText は 8 bit にしか書けない
            cv2.putText(m, str(rng.integers(10, 99)), (int(cx), int(cy) + 20), cv2.FONT_HERSHEY_SIMPLEX, .8, 255, 2, cv2.LINE_AA)
            s = s + (14000. - s) * (m / np.float32(255))
        return s, 300., np.uint16, 65535, -1
    if field == "ct":
        s = np.full((SIDE, SIDE), 24., np.float32)          # 空気 -1000 HU
        cv2.ellipse(s, (256, 256), (220, 170), 0, 0, 360, 1024. - 90, -1, cv2.LINE_AA)
        cv2.ellipse(s, (256, 256), (200, 150), 0, 0, 360, 1024. + 50, -1, cv2.LINE_AA)
        cv2.circle(s, (256, 350), 26, 1024. + 700, -1, cv2.LINE_AA)
        for _ in range(5):
            cv2.circle(s, tuple(int(v) for v in rng.integers(150, 330, 2)), int(rng.integers(5, 12)), 1024. + 130, -1, cv2.LINE_AA)
        return s, 12., np.uint16, 4095, 1
    if field == "surface":
        s = 140 + 18 * cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), 12) * 12
        for _ in range(60):
            cv2.circle(s, tuple(int(v) for v in rng.integers(0, SIDE, 2)), int(rng.integers(1, 4)), float(rng.integers(70, 110)), -1, cv2.LINE_AA)
        return s, 3., np.uint8, 255, -1
    s = np.full((SIDE, SIDE), 235., np.float32)
    for _ in range(9):
        a, b = (tuple(int(v) for v in rng.integers(20, SIDE - 20, 2)) for _ in range(2))
        cv2.rectangle(s, a, b, float(rng.integers(90, 220)), -1)
        cv2.rectangle(s, a, b, 30., 2)
    return s, 1., np.uint8, 255, -1


def _room(field, x, y, r):
    if field == "ct":
        return ((x - 256) / (200 - r - 6)) ** 2 + ((y - 256) / (150 - r - 6)) ** 2 < 1
    return r + 12 < x < SIDE - r - 12 and r + 12 < y < SIDE - r - 12


def _plant(field, base, sigma, sign, rng):
    add, truth = np.zeros_like(base), []
    for _ in range(400):
        if len(truth) == PER:
            break
        size = float(rng.uniform(4, 18)) if field != "surface" else float(rng.uniform(25, 70))
        cnr = float(np.exp(rng.uniform(*np.log(CNR))))
        x, y = (float(v) for v in rng.uniform(20, SIDE - 20, 2))
        if not _room(field, x, y, size / 2) or any(np.hypot(x - t["at"][0], y - t["at"][1]) < 70 for t in truth):
            continue
        m = np.zeros_like(base)
        if field == "surface":
            th, n = rng.uniform(0, np.pi), 9
            along = np.linspace(-size / 2, size / 2, n)
            off = np.cumsum(rng.normal(0, 1.2, n))
            p = np.stack([x + along * np.cos(th) - off * np.sin(th), y + along * np.sin(th) + off * np.cos(th)], 1)
            cv2.polylines(m, [np.int32(p * 16)], False, 1., 2, cv2.LINE_AA, 4)
        else:
            cv2.circle(m, (int(x * 16), int(y * 16)), int(size * 8), 1., -1, cv2.LINE_AA, 4)
        ys, xs = np.nonzero(m > .3)
        if not len(xs):
            continue
        real = float(min(cnr * sigma, base[ys, xs].min() * .9 if sign < 0 else 1e9))      # 0 より暗くはならない
        add += sign * real * m
        truth.append({"at": [round(x, 2), round(y, 2)], "size": round(size, 2), "cnr": round(real / sigma, 3),
                      "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]})
    return base + add, truth


def _habit(field, scene, sigma, rng):
    """くせのある雑音。全部足した標準偏差が sigma"""
    white = rng.normal(0, 1, scene.shape)
    y, x = np.mgrid[:SIDE, :SIDE]
    if field == "soft":
        n = cv2.GaussianBlur(white, (0, 0), 1.3)
        return cv2.GaussianBlur(scene, (0, 0), 1.3) + n * (sigma / n.std())
    if field == "streak":
        q = np.repeat(rng.normal(0, 1, (SIDE, 1)), SIDE, 1)
    elif field == "cloud":
        f = np.hypot(np.fft.fftfreq(SIDE)[:, None], np.fft.fftfreq(SIDE))
        q = np.fft.ifft2(np.fft.fft2(rng.normal(0, 1, scene.shape)) / np.maximum(f, 1 / 48)).real
    else:
        a, t = rng.uniform(5, 8), rng.uniform(0, np.pi)
        u, v = x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t)
        q = np.sin(2 * np.pi * u / a + rng.uniform(0, 7)) + np.sin(2 * np.pi * v / a + rng.uniform(0, 7))
    return scene + sigma * (.6 * white + .8 * (q - q.mean()) / q.std())


def _noisy(field, scene, sigma, rng):
    if field in FIELDS[8:]:
        return _habit(field, scene, sigma, rng)
    if field == "photon":
        return rng.poisson(np.clip(scene, 0, None)).astype(np.float32)
    if field == "colour":
        return scene + np.dstack([_noise(rng, sigma) for _ in range(3)])
    return scene + _noise(rng, sigma, 1.6 if field == "weave" else .7)


def _general(field, i, rng, clean):
    """後ろの四つの分野：(基準, 調べる絵, 傷, ずれがあるか)"""
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    sigma, way = 3., np.float32([1.])
    if field == "photon":
        s = 40 + 200 * np.exp(-((x - 180) ** 2 + (y - 300) ** 2) / 2 / 120 ** 2)
        for _ in range(45):
            s += rng.uniform(100, 1500) * np.exp(-((x - rng.uniform(0, SIDE)) ** 2 + (y - rng.uniform(0, SIDE)) ** 2) / 2 / rng.uniform(1.8, 6) ** 2)
        kind, top = np.uint16, 65535
    elif field == "thermal":
        sigma, kind, top = .08, np.float32, 500.
        s = -4 + 14 * np.exp(-((x - 300) ** 2 + (y - 220) ** 2) / 2 / 160 ** 2)
        for _ in range(8):
            a = rng.integers(20, SIDE - 90, 2)
            cv2.rectangle(s, tuple(int(v) for v in a), tuple(int(v) for v in a + rng.integers(20, 70, 2)), float(rng.uniform(-8, 18)), -1)
        s = cv2.GaussianBlur(s, (0, 0), 1.2)
    elif field == "colour":
        kind, top = np.uint8, 255
        s = np.full((SIDE, SIDE, 3), (205., 170., 215.), np.float32)
        for _ in range(140):
            c = tuple(int(v) for v in rng.integers(0, SIDE, 2))
            cv2.circle(s, c, int(rng.integers(3, 9)), (float(rng.integers(120, 160)), float(rng.integers(60, 100)), float(rng.integers(100, 150))), -1, cv2.LINE_AA)
        s = cv2.GaussianBlur(s, (0, 0), .8)
        way = np.float32([-.35, -.4637, 1.])                  # 青・緑・赤。明るさ（.114・.587・.299）の合計は 0
    elif field in FIELDS[8:]:
        sigma, kind, top = 150., np.uint16, 65535
        s = 22000 + 4000 * x / SIDE + 1500 * np.sin(y / 70)
        for _ in range(12):
            c = tuple(int(v) for v in rng.integers(30, SIDE - 30, 2))
            cv2.ellipse(s, c, tuple(int(v) for v in rng.integers(12, 60, 2)), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(19000, 30000)), -1, cv2.LINE_AA)
        s = cv2.GaussianBlur(s, (0, 0), .9)
    else:
        kind, top = np.uint8, 255
        s = 130 + 22 * np.sin(2 * np.pi * (x + .05 * y) / 11.3) * np.sin(2 * np.pi * (y - .04 * x) / 9.1) + 12 * cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), 25) * 25
    here, truth, sign = s.copy(), [], (1 if field in ("photon", "colour") else int(rng.choice([-1, 1])))
    for _ in range(400):
        if clean or len(truth) == PER:
            break
        size, cnr = float(rng.uniform(4, 18)), float(np.exp(rng.uniform(*np.log(CNR))))
        px, py = (float(v) for v in rng.uniform(26, SIDE - 26, 2))
        if any(np.hypot(px - t["at"][0], py - t["at"][1]) < 70 for t in truth):
            continue
        m = np.zeros((SIDE, SIDE), np.float32)
        cv2.circle(m, (int(px * 16), int(py * 16)), int(size * 8), 1., -1, cv2.LINE_AA, 4)
        if field in FIELDS[8:]:
            m = cv2.GaussianBlur(m, (0, 0), .9)
        on = m > .3
        near = float(np.sqrt(np.median(s[on]))) if field == "photon" else sigma
        if field in ("colour", "weave"):                     # 8 bit の端に当たらない強さまで
            cnr = min(cnr, 14. if field == "colour" else 28.)
        here = here + sign * cnr * near * (m[..., None] * way if field == "colour" else m)
        ys, xs = np.nonzero(on)
        truth.append({"at": [round(px, 2), round(py, 2)], "size": round(size, 2), "cnr": round(cnr, 3), "add": round(sign * cnr * near, 4),
                      "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]})
    ref, moved = s, i % 2 == 1
    if moved:
        M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), float(rng.uniform(-.6, .6)), 1.)
        M[:, 2] += rng.uniform(-4, 4, 2)
        ref = cv2.warpAffine(ref, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if i % 4 >= 2:                                           # 照明・露出・室温が変わる
        k = rng.uniform(.88, 1.1) * (1 + rng.uniform(-.05, .05) * (x / SIDE - .5))
        ref = ref + rng.uniform(-2, 2) if field == "thermal" else ref * (k[..., None] if field == "colour" else k)
    out = []
    for scene in (ref, here):
        pic = _noisy(field, scene, sigma, rng)
        pic = np.clip(np.rint(pic), 0, top).astype(kind) if kind != np.float32 else pic.astype(np.float32)
        if field == "thermal":                               # 読めなかった所。傷の上には置かない
            for _ in range(3):
                a = rng.integers(0, SIDE - 30, 2)
                if all(np.hypot(a[0] + 12 - t["at"][0], a[1] + 12 - t["at"][1]) > 45 for t in truth):
                    pic[a[1]:a[1] + 24, a[0]:a[0] + 24] = np.nan
        out.append(pic)
    return *out, truth, moved


def make(out: Path, seed: int, fields, only_clean: int = 0) -> None:
    """only_clean：傷の無い組だけを、分野ごとにこの数。余計な知らせは少ないので、22 組では数えきれない"""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません。新しいフォルダにしてください（前の素材を残すため）")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in fields:
        for i in range(only_clean or PAIRS + CLEAN):
            clean = bool(only_clean) or i >= PAIRS
            rng = np.random.default_rng([seed, FIELDS.index(f), i])
            if FIELDS.index(f) >= 4:
                ref, test, truth, moved = _general(f, i, rng, clean)
                end = "tif" if ref.dtype == np.float32 else "png"
                names = [f"{f}_{i:02d}_{tag}.{end}" for tag in ("ref", "test")]
                for n, pic in zip(names, (ref, test)):
                    cv2.imencode("." + end, pic)[1].tofile(str(out / n))
                rows.append({"field": f, "no": i, "ref": names[0], "test": names[1], "moved": moved, "truth": truth})
                continue
            base, sigma, kind, top, sign = _scene(f, rng)
            with_it, truth = _plant(f, base, sigma, sign, rng) if not clean else (base, [])
            moved = i % 2 == 1                               # 半分は、置き直した時のずれ・回りが入る
            M = np.eye(2, 3)
            if moved:
                M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), float(rng.uniform(-.6, .6)), 1.)
                M[:, 2] += rng.uniform(-4, 4, 2)
                ref_scene = cv2.warpAffine(base, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            else:
                ref_scene = base
            names = []
            for tag, scene in (("ref", ref_scene), ("test", with_it)):
                pic = np.clip(np.rint(scene + _noise(rng, sigma)), 0, top).astype(kind)
                names.append(f"{f}_{i:02d}_{tag}.png")
                cv2.imencode(".png", pic)[1].tofile(str(out / names[-1]))      # imwrite は Windows で日本語のフォルダに書けない
            rows.append({"field": f, "no": i, "ref": names[0], "test": names[1], "moved": moved, "truth": truth})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組・傷 {sum(len(r['truth']) for r in rows)} 個 → {out}")


def make_normal(out: Path, seed: int, fields, many: int = 10) -> None:
    """同じ物を同じ撮り方で何度も撮った組。毎回、小さなずれ・露出の違いのほかに、決まった所だけが 1〜2 px 揺れる（呼吸・置き方）"""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows, (y, x) = [], np.mgrid[:SIDE, :SIDE].astype(np.float32)
    for f in fields:
        for i in range(PAIRS + 8):
            rng = np.random.default_rng([seed, 100 + FIELDS.index(f), i])
            base, sigma, kind, top, sign = _scene(f, rng)
            with_it, truth = _plant(f, base, sigma, sign, rng) if i < PAIRS else (base, [])
            soft = [(np.exp(-((x - rng.uniform(80, 430)) ** 2 + (y - rng.uniform(80, 430)) ** 2) / 2 / rng.uniform(40, 80) ** 2), rng.uniform(0, 2 * np.pi)) for _ in range(2)]
            names = [f"{f}_{i:02d}_test.png", f"{f}_{i:02d}_ref.png"] + [f"{f}_{i:02d}_normal{k:02d}.png" for k in range(1, many)]
            for n in names:
                M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), float(rng.normal(0, .15)), 1.)
                M[:, 2] += rng.normal(0, 1., 2)
                u, v = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
                for bump, way in soft:
                    a = float(rng.normal(0, 1.2))
                    u, v = u + a * np.cos(way) * bump, v + a * np.sin(way) * bump
                scene = cv2.remap(with_it if n.endswith("_test.png") else base, np.float32(u), np.float32(v), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                if n.endswith("_test.png"):                  # 傷も一緒に動くので、答えの場所を直す
                    for t in truth:
                        near = np.hypot(u - t["at"][0], v - t["at"][1])
                        ny, nx = np.unravel_index(int(near.argmin()), near.shape)
                        t["box"] = [int(t["box"][0] + nx - round(t["at"][0])), int(t["box"][1] + ny - round(t["at"][1])), *t["box"][2:]]
                        t["at"] = [int(nx), int(ny)]
                pic = np.clip(np.rint(scene * float(rng.uniform(.95, 1.05) if f != "ct" else 1.) + _noise(rng, sigma)), 0, top).astype(kind)
                cv2.imencode(".png", pic)[1].tofile(str(out / n))
            rows.append({"field": f, "no": i, "ref": names[1], "test": names[0], "moved": True, "truth": truth})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組（正常は各 {many} 枚）・傷 {sum(len(r['truth']) for r in rows)} 個 → {out}")


SERIES = ("今だけ", "途中から", "濃くなる", "広がる")                     # 傷の、時間の形
SERIES_CNR = (.7, 20.)                # 絵が何枚もあるので、一組では見えない弱い物まで試す


def _breath(rng, x, y, soft, turn=.15, slide=1., sway=1.2):
    """撮るたびの、置き方と呼吸の違い：今の画素 → 元の場面の場所"""
    M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), float(rng.normal(0, turn)), 1.)
    M[:, 2] += rng.normal(0, slide, 2)
    u, v = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
    for bump, way in soft:
        a = float(rng.normal(0, sway))
        u, v = u + a * np.cos(way) * bump, v + a * np.sin(way) * bump
    return np.float32(u), np.float32(v)


def make_series(out: Path, seed: int, fields, only_clean: int = 0, many: int = 5) -> None:
    """同じ物を、日を変えて many 回撮った組。答えは、最後の絵での場所。4 組に 1 組は、途中の 1 枚だけにゴミが写る（今の変化ではない）"""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows, (y, x) = [], np.mgrid[:SIDE, :SIDE].astype(np.float32)
    for f in fields:
        for i in range(only_clean or PAIRS + 8):
            rng = np.random.default_rng([seed, 300 + FIELDS.index(f), i])
            base, sigma, kind, top, sign = _scene(f, rng)
            days = np.concatenate([[0], np.cumsum(rng.uniform(40, 200, many - 1))]).round().astype(int)
            t = days / days[-1]
            soft = [(np.exp(-((x - rng.uniform(80, 430)) ** 2 + (y - rng.uniform(80, 430)) ** 2) / 2 / rng.uniform(40, 80) ** 2), rng.uniform(0, 2 * np.pi)) for _ in range(2)]
            flaws, dirt = [], []
            for _ in range(400):
                if only_clean or i >= PAIRS or len(flaws) == PER:
                    break
                shape = SERIES[(i + len(flaws)) % 4]
                size, cnr = float(rng.uniform(5, 18) if f != "surface" else rng.uniform(25, 70)), float(np.exp(rng.uniform(*np.log(SERIES_CNR))))
                px, py = (float(v) for v in rng.uniform(26, SIDE - 26, 2))
                if not _room(f, px, py, size / 2) or any(np.hypot(px - q["at"][0], py - q["at"][1]) < 70 for q in flaws):
                    continue
                since = many - 1 if shape == "今だけ" else int(rng.integers(1, many - 1)) if shape == "途中から" else 0
                grow = np.float64([k >= since for k in range(many)]) if shape in SERIES[:2] else t if shape == "濃くなる" else np.ones(many)
                small = float(rng.uniform(.3, .6)) if shape == "広がる" else 1.
                wide = small + (1 - small) * t
                bent = np.cumsum(rng.normal(0, 1.2, 9))
                way = float(rng.uniform(0, np.pi))

                def stamp(k, px=px, py=py, size=size, way=way, bent=bent):
                    m = np.zeros((SIDE, SIDE), np.float32)
                    if f == "surface":
                        along = np.linspace(-size / 2, size / 2, 9) * k
                        p = np.stack([px + along * np.cos(way) - bent * np.sin(way), py + along * np.sin(way) + bent * np.cos(way)], 1)
                        cv2.polylines(m, [np.int32(p * 16)], False, 1., 2, cv2.LINE_AA, 4)
                    else:
                        cv2.circle(m, (int(px * 16), int(py * 16)), int(size * k * 8), 1., -1, cv2.LINE_AA, 4)
                    return m
                last = stamp(1.)
                ys, xs = np.nonzero(last > .3)
                real = float(min(cnr * sigma, base[ys, xs].min() * .9 if sign < 0 else 1e9))
                flaws.append({"at": [px, py], "size": round(size, 2), "cnr": round(real / sigma, 3), "shape": shape, "since": since, "add": [round(sign * real * float(g), 4) for g in grow],
                              "wide": [round(float(w), 4) for w in wide], "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], "_": [sign * real * float(g) * (stamp(w) if w < 1 else last) for g, w in zip(grow, wide)]})
            if i % 4 == 3:
                px, py, k = float(rng.uniform(60, SIDE - 60)), float(rng.uniform(60, SIDE - 60)), int(rng.integers(1, many - 1))
                m = np.zeros((SIDE, SIDE), np.float32)
                cv2.circle(m, (int(px), int(py)), 5, float(-sign * 12 * sigma), -1, cv2.LINE_AA)
                if all(np.hypot(px - q["at"][0], py - q["at"][1]) > 50 for q in flaws):
                    dirt.append((k, m, px, py))
            names = [f"{f}_{i:02d}_p{k}.png" for k in range(many)]
            for k, n in enumerate(names):
                scene = base + sum((q["_"][k] for q in flaws), 0.) + sum((m for j, m, *_ in dirt if j == k), 0.)
                u, v = _breath(rng, x, y, soft)
                pic = cv2.remap(np.float32(scene), u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                pic = np.clip(np.rint(pic * float(rng.uniform(.95, 1.05) if f != "ct" else 1.) + _noise(rng, sigma)), 0, top).astype(kind)
                cv2.imencode(".png", pic)[1].tofile(str(out / n))
            for q in flaws:                                   # 最後の絵での場所へ
                ny, nx = np.unravel_index(int(np.hypot(u - q["at"][0], v - q["at"][1]).argmin()), u.shape)
                q["box"] = [int(q["box"][0] + nx - round(q["at"][0])), int(q["box"][1] + ny - round(q["at"][1])), *q["box"][2:]]
                q["at"] = [int(nx), int(ny)]
                del q["_"]
            spots = []
            for k, _, px, py in dirt:
                ny, nx = np.unravel_index(int(np.hypot(u - px, v - py).argmin()), u.shape)
                spots.append({"only": k, "at": [int(nx), int(ny)], "box": [int(nx) - 7, int(ny) - 7, 15, 15]})
            (out / f"{f}_{i:02d}.json").write_text(json.dumps({"days": days.tolist()}))
            rows.append({"field": f, "no": i, "ref": names[-2], "test": names[-1], "moved": True, "truth": flaws, "ignore": spots, "days": days.tolist()})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組（各 {many} 枚）・傷 {sum(len(r['truth']) for r in rows)} 個 → {out}")


MOTION = ("動き無し", "なだらか", "一部がずれる", "ふくらむ")


def make_motion(out: Path, seed: int, fields, many: int = 16) -> None:
    """どこが何 px 動いたかが分かっている組。置き方のずれ・明るさの違い・傷 2 個も入る。答えは npy：今の画素 → 前の絵の場所（右, 下）"""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows, (y, x) = [], np.mgrid[:SIDE, :SIDE].astype(np.float32)
    for f in fields:
        for i in range(many):
            rng = np.random.default_rng([seed, 400 + FIELDS.index(f), i])
            if FIELDS.index(f) >= 4:
                scene, _, _, _ = _weave_scene(rng, x, y)
                sigma, kind, top, sign = 3., np.uint8, 255, -1
            else:
                scene, sigma, kind, top, sign = _scene(f, rng)
            shape = MOTION[i % 4]
            bx, by, told = np.zeros_like(x), np.zeros_like(x), {}
            if shape == "なだらか":
                for _ in range(2):
                    wide, way = float(rng.uniform(45, 90)), float(rng.uniform(0, 2 * np.pi))
                    much = float(np.exp(rng.uniform(np.log(.4), np.log(.06 * wide))))
                    bump = much * np.exp(-((x - rng.uniform(100, 412)) ** 2 + (y - rng.uniform(100, 412)) ** 2) / 2 / wide ** 2)
                    bx, by = bx + bump * np.cos(way), by + bump * np.sin(way)
            elif shape == "一部がずれる":                      # ひび・継ぎ目を境に、片側だけが動く
                way, line = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(70, 130))
                side = ((x - 256) * np.cos(way) + (y - 256) * np.sin(way)) > line
                much, to = float(np.exp(rng.uniform(np.log(.3), np.log(5.)))), float(rng.uniform(0, 2 * np.pi))
                bx, by = np.where(side, much * np.cos(to), 0), np.where(side, much * np.sin(to), 0)
                told = {"way": way, "line": line, "much": much}
            elif shape == "ふくらむ":
                cx, cy, r, e = float(rng.uniform(160, 352)), float(rng.uniform(160, 352)), float(rng.uniform(45, 95)), float(np.exp(rng.uniform(np.log(.008), np.log(.05))))
                q = np.hypot(x - cx, y - cy) + 1e-6
                k = -e * np.where(q < r, 1., (r / q) ** 2)
                bx, by = k * (x - cx), k * (y - cy)
                told = {"at": [cx, cy], "r": r, "stretch": e}
            M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), float(rng.normal(0, .3)), 1.)
            M[:, 2] += rng.normal(0, 2., 2)
            u, v = x + np.float32(bx), y + np.float32(by)
            u, v = np.float32(M[0, 0] * u + M[0, 1] * v + M[0, 2]), np.float32(M[1, 0] * u + M[1, 1] * v + M[1, 2])
            now = cv2.remap(np.float32(scene), u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            for _ in range(2):
                cv2.circle(m := np.zeros((SIDE, SIDE), np.float32), tuple(int(q) for q in rng.integers(60, SIDE - 60, 2)), int(rng.integers(3, 8)), 1., -1, cv2.LINE_AA)
                now = now + sign * min(15 * sigma, 90 if top == 255 else 1e9) * m
            names = [f"{f}_{i:02d}_{tag}.png" for tag in ("ref", "test")]
            for n, pic in zip(names, (scene, now * float(rng.uniform(.95, 1.05) if f != "ct" else 1.))):
                cv2.imencode(".png", np.clip(np.rint(pic + _noise(rng, sigma, 1.6 if f == "weave" else .7)), 0, top).astype(kind))[1].tofile(str(out / n))
            np.save(out / f"{f}_{i:02d}_moved.npy", np.stack([u - x, v - y, np.float32(bx), np.float32(by)], -1).astype(np.float32)[::4, ::4])      # 前の二つ：全部のずれ、後の二つ：置き方のずれを除いた、物の動き
            rows.append({"field": f, "no": i, "ref": names[0], "test": names[1], "shape": shape, "moved": f"{f}_{i:02d}_moved.npy", "told": told})
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組 → {out}")


def _weave_scene(rng, x, y):
    wide = cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), 25) * 25
    return 130 + 22 * np.sin(2 * np.pi * (x + .05 * y) / 11.3) * np.sin(2 * np.pi * (y - .04 * x) / 9.1) + 12 * wide, 3., np.uint8, 255


def _one_motion(job):
    """部品の約束：関数(前の絵のパス, 今の絵のパス) -> {"at": (n, 2) 今の画素, "from": (n, 2) 前の絵への (右, 下) px, "error": (n,) 1 標準偏差, "known": (n,) 真偽, "moved": (n,) 物が動いたと言えるか}"""
    spec, folder, row = job
    cv2.setNumThreads(1)
    t = time.perf_counter()
    got = _load(spec)(Path(folder) / row["ref"], Path(folder) / row["test"])
    took = time.perf_counter() - t
    true = np.load(Path(folder) / row["moved"])
    at = np.asarray(got["at"], np.float32)
    want = np.stack([cv2.remap(true[..., k], at[:, :1] / 4, at[:, 1:] / 4, cv2.INTER_LINEAR)[:, 0] for k in range(4)], -1)
    known = np.asarray(got["known"], bool)
    return {"field": row["field"], "shape": row["shape"], "no": row["no"], "off": (np.asarray(got["from"]) - want[:, :2])[known].tolist(), "error": np.asarray(got["error"])[known].tolist(),
            "moved": np.asarray(got["moved"], bool)[known].tolist(), "really": np.hypot(want[:, 2], want[:, 3])[known].tolist(), "known": float(known.mean()), "seconds": took}


def motion(folder: Path, spec: str, out: Path | None, fields=None) -> None:
    data = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one_motion, [(spec, str(folder), r) for r in data["rows"] if not fields or r["field"] in fields]))
    print(f"{'':<16}{'測れた所':>8}{'誤差 中央':>9}{'9割':>7}{'±2倍に入る':>10}{'±3倍':>7}{'動いていないのに':>12}{'1px以上動いたのに気づく':>14}{'秒':>6}")
    res = {}
    for name, key in [(f, "field") for f in dict.fromkeys(r["field"] for r in rows)] + [(s, "shape") for s in MOTION]:
        mine = [r for r in rows if r[key] == name]
        off = np.concatenate([np.reshape(r["off"], (-1, 2)) for r in mine])
        err, moved, really = (np.concatenate([np.asarray(r[k]) for r in mine]) for k in ("error", "moved", "really"))
        if not len(off):
            continue
        far, big = np.hypot(*off.T), really > 1
        res[name] = v = {"known": float(np.mean([r["known"] for r in mine])), "mid": float(np.median(far)), "p90": float(np.quantile(far, .9)), "in2": float((np.abs(off) < 2 * err[:, None]).mean()), "in3": float((np.abs(off) < 3 * err[:, None]).mean()),
                        "false": float(moved[really < .02].mean()) if (really < .02).any() else 0., "told": float(moved[big].mean()) if big.any() else None, "seconds": float(np.median([r["seconds"] for r in mine]))}
        print(f"{name:<12}{v['known']:>10.0%}{v['mid']:>10.3f}{v['p90']:>9.3f}{v['in2']:>10.0%}{v['in3']:>10.0%}{v['false']:>14.1%}{'―' if v['told'] is None else format(v['told'], '.0%'):>16}{v['seconds']:>12.1f}")
    if out:
        out.write_text(json.dumps({"detector": spec, "seed": data["seed"], "fields": res}, ensure_ascii=False, indent=1), encoding="utf-8")


SOLID = {"thin": ((56, 144, 144), (1., 1., 1.)), "thick": ((28, 176, 176), (3., .8, .8))}       # 断面の数と画素, 間隔 mm（奥, たて, よこ）
SOLID_CNR = (.5, 20.)                 # 立体では、1 画素あたりの雑音より弱い物まで試す


def make_solid(out: Path, seed: int, only_clean: int = 0) -> None:
    """断面を重ねた立体の組（CT に似せた値。HU）。体・臓器・血管の中に、丸い病変が増える。半分は、置き方のずれと 1 度までの傾き"""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f, (shape, gap) in SOLID.items():
        gap = np.float64(gap)
        half = np.float64(shape) * gap / 2
        for i in range(only_clean or PAIRS + 8):
            rng = np.random.default_rng([seed, 200 + list(SOLID).index(f), i])
            balls = [(half * rng.uniform(-.6, .6, 3), half * rng.uniform(.18, .45, 3), float(rng.uniform(-90, 90))) for _ in range(6)]
            tubes = []
            for _ in range(10):
                way = rng.normal(0, 1, 3)
                tubes.append((half * rng.uniform(-.6, .6, 3), way / np.linalg.norm(way), float(rng.uniform(1.2, 4)), float(rng.uniform(80, 220))))
            sigma, truth, spots = float(rng.uniform(12, 30)), [], []
            while not only_clean and i < PAIRS and len(spots) < PER:
                d, cnr = float(rng.uniform(4, 14)), float(np.exp(rng.uniform(*np.log(SOLID_CNR))))
                at = half * rng.uniform(-.62, .62, 3)
                if all(np.linalg.norm(at - q[0]) > d / 2 + q[1] / 2 + 8 for q in spots):
                    spots.append((at, d, cnr * sigma * float(rng.choice([-1, 1])), cnr))
            moved = bool(i % 2)
            turn = np.radians(rng.uniform(-1, 1, 3)) if moved else np.zeros(3)
            slide = rng.uniform(-2, 2, 3) * np.maximum(1, gap) if moved else np.zeros(3)
            c, s_ = np.cos(turn), np.sin(turn)
            spin = np.array([[1, 0, 0], [0, c[0], -s_[0]], [0, s_[0], c[0]]]) @ np.array([[c[1], 0, s_[1]], [0, 1, 0], [-s_[1], 0, c[1]]]) @ np.array([[c[2], -s_[2], 0], [s_[2], c[2], 0], [0, 0, 1]])

            def scene(now):
                fine = 3 if gap[0] > 2 else 1                 # 厚い断面は、厚みの中の平均
                total = 0.
                for sub in (np.arange(fine) - (fine - 1) / 2) / fine:
                    z, y, x = np.meshgrid(*((np.arange(n) - (n - 1) / 2) * g for n, g in zip(shape, gap)), indexing="ij")
                    P = np.stack([z + sub * gap[0], y, x]).reshape(3, -1)
                    P = spin @ P + slide[:, None] if now else P
                    soft = lambda d, w=.6: 1 / (1 + np.exp(np.clip(d / w, -40, 40)))                       # 端から外へ d mm   # noqa: E731
                    v = -1000 + 1040 * soft((np.sqrt(((P / (half * [1.6, .9, .92])[:, None]) ** 2).sum(0)) - 1) * half[1])
                    for at, r, h in balls:
                        v += h * soft((np.sqrt((((P - at[:, None]) / r[:, None]) ** 2).sum(0)) - 1) * r.min())
                    for at, way, r, h in tubes:
                        q = P - at[:, None]
                        v += h * soft(np.sqrt(np.maximum((q ** 2).sum(0) - (way @ q) ** 2, 0)) - r)
                    if now:
                        for at, d, h, _ in spots:
                            v += h * soft(np.sqrt(((P - at[:, None]) ** 2).sum(0)) - d / 2, .35)
                    total = total + v / fine
                return total.reshape(shape).astype(np.float32)
            for at, d, h, cnr in spots:                       # 今の絵での場所
                k = (np.linalg.inv(spin) @ (at - slide)) / gap + (np.float64(shape) - 1) / 2
                r = np.maximum(d / 2 / gap, .5)
                truth.append({"at": [round(float(q), 1) for q in k[::-1]], "box": [int(q) for q in np.floor((k - r)[::-1])] + [int(np.ceil(2 * q)) + 1 for q in r[::-1]], "size": round(d, 1), "cnr": round(cnr, 3)})
            names = [f"{f}_{i:02d}_{q}.npy" for q in ("ref", "test")]
            for n, now in zip(names, (False, True)):
                noise = np.stack([cv2.GaussianBlur(q, (0, 0), .7) for q in rng.normal(0, 1, shape).astype(np.float32)])
                np.save(out / n, np.rint(scene(now) + noise * (sigma / noise.std())).astype(np.int16))
            rows.append({"field": f, "no": i, "ref": names[0], "test": names[1], "moved": moved, "truth": truth, "spacing": list(gap)})
            (out / f"{f}_{i:02d}.json").write_text(json.dumps({"spacing": list(gap)}))
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 組・病変 {sum(len(r['truth']) for r in rows)} 個 → {out}")


def _load(spec: str):
    path, name = spec.rsplit(":", 1)
    m = importlib.util.spec_from_file_location("detector_under_test", path)
    mod = importlib.util.module_from_spec(m)
    sys.path.insert(0, str(Path(path).resolve().parent))
    m.loader.exec_module(mod)
    return getattr(mod, name)


def _one(job):
    spec, folder, row = job
    cv2.setNumThreads(1)
    t = time.perf_counter()
    try:
        got, error = list(_load(spec)(Path(folder) / row["ref"], Path(folder) / row["test"])), None
    except Exception as e:                                   # 落ちた組も「見逃し」として数え、理由を残す
        got, error = [], f"{type(e).__name__}: {e}"
    took = time.perf_counter() - t
    free, hits = list(range(len(got))), []
    for i, d in enumerate(row["truth"]):                     # 知らせ一つは、傷一つにだけ当てる
        n = len(d["at"])                                     # 平面は [x, y, 幅, 高さ]、立体は [x, y, 奥, 幅, 高さ, 厚み]
        near = []
        for k in free:
            low, size = got[k]["box"][:n], got[k]["box"][n:]
            if all(a - NEAR <= q <= a + b + NEAR for q, a, b in zip(d["at"], low, size)) and np.prod(size) <= WIDE * np.prod(d["box"][n:]):
                near.append((float(np.prod(size)), k))
        if near:
            free.remove(min(near)[1])
        hits.append(bool(near))
    for i, d in enumerate(row["truth"]):                     # 広がった物は、変わったのは縁や両端だけ。傷の枠の中に真ん中がある知らせは、その傷のもの
        if d.get("shape") == "広がる":
            mine = [k for k in free if all(p - NEAR <= a + b / 2 <= p + q + NEAR for a, b, p, q in zip(got[k]["box"][:2], got[k]["box"][2:], d["box"][:2], d["box"][2:]))]
            hits[i] = hits[i] or bool(mine)
            free = [k for k in free if k not in mine]
    for d in row.get("ignore", ()):                          # 途中の 1 枚だけのゴミ。傷でも余計でもない
        free = [k for k in free if not all(a < p + q + NEAR and p < a + b + NEAR for a, b, p, q in zip(d["box"][:2], d["box"][2:], got[k]["box"][:2], got[k]["box"][2:]))]
    return {"field": row["field"], "no": row["no"], "moved": row["moved"], "hits": hits, "false": len(free), "clean": not row["truth"], "error": error, "seconds": took}


def _fit(x, hit, ridge=1e-3):
    """当たり外れを、強さの対数のロジスティックで。戻り値 (切片, 傾き)"""
    A, b = np.stack([np.ones_like(x), x], 1), np.zeros(2)
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + ridge * np.eye(2), A.T @ (hit - p) - ridge * b)
        b = b + np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-6:
            break
    return b


def pod(cnr, hit, tries=400):
    """(c90, c90/95)：9 割見つかる強さと、その 95 % 上限（組み直し 400 回）。言えない時は None"""
    x, hit = np.log(np.asarray(cnr)), np.asarray(hit, float)
    if hit.sum() < 5 or (1 - hit).sum() < 3:
        return None, None
    at = lambda b: float(np.exp((np.log(9) - b[0]) / b[1])) if b[1] > .05 else np.inf           # noqa: E731
    rng = np.random.default_rng(0)
    many = [at(_fit(x[k], hit[k])) for k in (rng.integers(0, len(x), len(x)) for _ in range(tries)) if 0 < hit[k].sum() < len(k)]
    c, top = at(_fit(x, hit)), float(np.percentile(many, 95))
    ok = lambda v: round(v, 2) if v <= CNR[1] else None                                         # 試した範囲の外は言わない   # noqa: E731
    return ok(c), ok(top)


def chi2_top(n: int) -> float:
    """n 回起きた時の、本当の回数の 95 % 上限（ポアソン）"""
    from scipy.stats import chi2
    return float(chi2.ppf(.95, 2 * n + 2) / 2)


def run(folder: Path, spec: str, out: Path | None, fields=None) -> dict:
    data = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    data["rows"] = [r for r in data["rows"] if not fields or r["field"] in fields]
    truth = {(r["field"], r["no"]): r["truth"] for r in data["rows"]}
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one, [(spec, str(folder), r) for r in data["rows"]]))
    res = {"detector": spec, "seed": data["seed"], "fields": {}}
    print(f"{'分野':<9}{'見つけた':>10}{'割合':>7}{'余計/枚':>9}{'c90':>8}{'c90/95':>8}{'ずれ無':>8}{'ずれ有':>8}{'秒/組':>8}{'落ちた':>7}")
    for f in dict.fromkeys(r["field"] for r in rows):
        mine = [r for r in rows if r["field"] == f]
        hit = [h for r in mine for h in r["hits"]]
        cnr = [t["cnr"] for r in mine for t in truth[f, r["no"]]]
        part = lambda m: float(np.mean([h for r in mine if r["moved"] == m for h in r["hits"]] or [0]))      # noqa: E731
        c90, c9095 = pod(cnr, hit)
        none = [r["false"] for r in mine if r["clean"]]
        bands = {}
        for lo, hi in ((.5, 1), (1, 3), (3, 10), (10, 60.01)) if f in SOLID else ((1, 3), (3, 10), (10, 60.01)):
            b = [h for h, c in zip(hit, cnr) if lo <= c < hi]
            bands[f"{lo}-{hi:g}"] = [int(sum(b)), len(b)]
        res["fields"][f] = {"found": int(sum(hit)), "of": len(hit), "pod": round(float(np.mean(hit)), 3) if hit else 0., "false_per_picture": round(float(np.mean([r["false"] for r in mine])), 2),
                            "false_on_clean": [int(sum(none)), len(none)], "c90": c90, "c90_95": c9095, "bands": bands, "still": round(part(False), 3), "moved": round(part(True), 3),
                            "seconds": round(float(np.median([r["seconds"] for r in mine])), 3), "errors": [r["error"] for r in mine if r["error"]]}
        v = res["fields"][f]
        say = lambda c: "―" if c is None else f"{c:g}"                                       # noqa: E731
        print(f"{f:<11}{v['found']:>6}/{v['of']:<4}{v['pod']:>8.0%}{v['false_per_picture']:>10.2f}{say(c90):>9}{say(c9095):>8}{v['still']:>9.0%}{v['moved']:>10.0%}{v['seconds']:>10.2f}{len(v['errors']):>7}")
        if not hit:
            print(f"           傷の無い絵 {len(none)} 枚で、余計 {sum(none)} 回（1 枚あたり 95 % 上限 {(chi2_top(sum(none))) / max(len(none), 1):.3f}）・1 枚で最多 {max(none)} 回")
            continue
        print("           強さ別 " + "　".join(f"{k}: {a}/{b}" for k, (a, b) in bands.items()) + (f"　理由の例: {v['errors'][0]}" if v["errors"] else ""))
    print("c90＝9 割見つかる強さ（小さいほど良い）。―＝試した範囲では 9 割に届かないか、言えない。合成の絵での値で、現場の合格の証明ではない")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def check(old: Path, new: Path) -> int:
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (old, new))
    if a["seed"] != b["seed"]:
        print("素材（seed）が違うので比べられません")
        return 2
    bad = 0
    for f, v in a["fields"].items():
        w = b["fields"].get(f)
        if w is None:
            print(f"{f}：今の結果に無い")
            bad += 1
            continue
        lost = w["found"] < v["found"] or w["false_per_picture"] > v["false_per_picture"] + .1
        bad += lost
        print(f"{f}：{v['found']}→{w['found']} / {v['of']}　余計 {v['false_per_picture']}→{w['false_per_picture']}　{'悪くなった' if lost else 'よい'}")
    return 1 if bad else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("make"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--fields", default=",".join(USUAL)); q.add_argument("--only-clean", type=int, default=0, help="傷の無い組だけを、分野ごとにこの数（4 の倍数）")
    q = s.add_parser("make-normal", help="正常を何枚も撮った組"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--fields", default="xray,ct,surface,cel")
    q = s.add_parser("make-series", help="日を変えて何度も撮った組"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--fields", default="xray,ct,surface,cel"); q.add_argument("--only-clean", type=int, default=0)
    q = s.add_parser("make-motion", help="動いた量が分かっている組"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--fields", default="xray,ct,surface,cel,weave")
    q = s.add_parser("motion"); q.add_argument("folder", type=Path); q.add_argument("--detector", required=True); q.add_argument("-o", "--out", type=Path); q.add_argument("--fields")
    q = s.add_parser("make-solid", help="断面を重ねた立体の組"); q.add_argument("folder", type=Path); q.add_argument("--seed", type=int, default=1); q.add_argument("--only-clean", type=int, default=0)
    q = s.add_parser("run"); q.add_argument("folder", type=Path); q.add_argument("--detector", required=True); q.add_argument("-o", "--out", type=Path); q.add_argument("--fields", help="この分野だけ（コンマ区切り）")
    q = s.add_parser("check"); q.add_argument("old", type=Path); q.add_argument("new", type=Path)
    a = p.parse_args()
    if a.do == "make":
        fields = a.fields.split(",")
        if bad := [f for f in fields if f not in FIELDS]:
            raise SystemExit(f"無い分野：{bad}（{'・'.join(FIELDS)}）")
        make(a.folder, a.seed, fields, a.only_clean)
    elif a.do == "make-normal":
        make_normal(a.folder, a.seed, a.fields.split(","))
    elif a.do == "make-series":
        make_series(a.folder, a.seed, a.fields.split(","), a.only_clean)
    elif a.do == "make-motion":
        make_motion(a.folder, a.seed, a.fields.split(","))
    elif a.do == "motion":
        motion(a.folder, a.detector, a.out, a.fields and a.fields.split(","))
    elif a.do == "make-solid":
        make_solid(a.folder, a.seed, a.only_clean)
    elif a.do == "run":
        run(a.folder, a.detector, a.out, a.fields and a.fields.split(","))
    else:
        sys.exit(check(a.old, a.new))
