"""試験用の合成の絵：まわりが白くて縦に長い、人の形（作品の絵は使わない）"""
import cv2
import numpy as np


def figure(seed=0, size=(900, 420), M=None, lean=0., strokes=0):
    """平らな色と線の、立った人の形。strokes は、足す描き線（髪の束・服のしわ・ひだ）の数。M は（元の場所 → 絵の場所）の 2×3。8 倍で描いて縮める。線の太さも M の大きさに合わせる"""
    r = np.random.default_rng(seed)
    h, w = size
    k = 8
    img = np.full((h * k, w * k, 3), 255, np.uint8)
    fine = 6                                                                 # 1/64 画素まで表して、描く位置の丸めを試験の答えに混ぜない
    M = np.eye(2, 3) if M is None else np.float64(M)
    thick = max(1, round(2 * k * float(np.hypot(M[0, 0], M[1, 0]))))
    put = lambda p: np.int32(np.round(((np.float64(p).reshape(-1, 2) @ M[:, :2].T + M[:, 2] + .5) * k - .5) * 2 ** fine)).reshape(-1, 1, 2)      # noqa: E731
    cx, u = w / 2, h / 9.
    tone = lambda: tuple(int(v) for v in r.integers(60, 235, 3))                            # noqa: E731

    def shape(p, colour):
        cv2.fillPoly(img, [put(p)], colour, cv2.LINE_AA, fine)
        cv2.polylines(img, [put(p)], True, (30, 25, 35), thick, cv2.LINE_AA, fine)

    def oval(x, y, a, b, colour):
        t = np.linspace(0, 2 * np.pi, 60)
        shape(np.stack([x + a * np.cos(t), y + b * np.sin(t)], 1), colour)
    skin, coat, legs, hair = tone(), tone(), tone(), tone()
    wide = u * r.uniform(.55, .8)
    for s in (-1, 1):
        shape([(cx + s * 4, 4.6 * u), (cx + s * wide, 4.6 * u), (cx + s * (wide * .75), 8.3 * u), (cx + s * wide * .3, 8.3 * u)], legs)
        shape([(cx + s * wide * .25, 8.3 * u), (cx + s * wide * .8, 8.3 * u), (cx + s * wide * 1.1, 8.6 * u), (cx + s * wide * .25, 8.6 * u)], tone())
        shape([(cx + s * wide, 1.9 * u), (cx + s * wide * 1.45, 2.2 * u), (cx + s * (wide * 1.5 + lean), 4.6 * u), (cx + s * (wide * 1.2 + lean), 4.6 * u)], coat)
        oval(cx + s * (wide * 1.35 + lean), 4.75 * u, .14 * u, .2 * u, skin)
    shape([(cx - wide, 1.8 * u), (cx + wide, 1.8 * u), (cx + wide * 1.05, 4.7 * u), (cx - wide * 1.05, 4.7 * u)], coat)
    for y in np.linspace(2.2, 4.4, int(r.integers(3, 6))):
        oval(cx + wide * .1, y * u, 4, 4, tone())
    oval(cx, 1.05 * u, .6 * u, .7 * u, skin)
    shape([(cx - .65 * u, 1.1 * u), (cx - .6 * u, .45 * u), (cx, .2 * u), (cx + .6 * u, .45 * u), (cx + .65 * u, 1.1 * u), (cx + .3 * u, .7 * u), (cx, .85 * u), (cx - .3 * u, .7 * u)], hair)
    for s in (-1, 1):
        oval(cx + s * .24 * u, 1.1 * u, .08 * u, .12 * u, (60, 40, 40))
    for n in range(strokes):                                                 # 弓なりの線。頭・胴・足に散らす
        y0, wide_ = ((.35, .5), (2.3, .8), (5., .7))[n % 3]
        p = np.float64([cx + r.uniform(-1, 1) * wide_ * wide, (y0 + r.uniform(0, (.6, 2., 3.)[n % 3])) * u])
        way, turn, long = r.uniform(.3, 2.8), r.uniform(-1.2, 1.2), r.uniform(.25, .9) * u
        s = np.linspace(0, 1, 14)
        line = p + np.stack([np.cos(way + turn * s), np.sin(way + turn * s)], 1) * (s * long)[:, None]
        cv2.polylines(img, [put(line)], False, (30, 25, 35), max(1, round(thick * r.uniform(.4, 1.))), cv2.LINE_AA, fine)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def motion(size, turn=0., scale=1., shift=(0, 0)):
    """まん中を軸に回して（度・正は時計回り）縮め、ずらす 2×3"""
    h, w = size
    c, s = np.cos(np.radians(turn)) * scale, np.sin(np.radians(turn)) * scale
    mid = np.float64([(w - 1) / 2, (h - 1) / 2])
    A = np.float64([[c, -s], [s, c]])
    return np.column_stack([A, mid + shift - A @ mid])


def corner_error(laid, M, size):
    """調べる絵の四隅が、基準のどこに当たるかの間違い（基準の画素）。M：基準 → 調べる絵"""
    h, w = size
    back = cv2.invertAffineTransform(np.float64(M))
    p = np.float64([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]])
    return float(np.linalg.norm(p @ laid.M.T - p @ back.T, axis=1).max())
