# Z-Resocorevec

画像の構造と変化を測る、分野を選ばない解析エンジン。元の値（16 bit・小数・HU・温度など）のまま読み、位置と明るさのずれを直し、その絵の雑音を物差しにして違いを見つける。AI は使っていない。

**診断や、検査の合否の判断はしない。** 数は合成の絵で確かめた段階で、本物の絵での性能はまだ言えない。

## 使い方

Python 3.13・numpy 2.5・scipy 1.18・OpenCV 5.1 で確かめた（ほかの版は試していない）。

```bash
pip install -r requirements.txt
```

二枚の違う所を見つける：

```bash
python -m zreso compare 前.png 今.png -o 答え
```

古い順に並べて、同じ物を追う（大きくなった・動いた・消えた など）：

```bash
python -m zreso follow 1月.png 6月.png 12月.png -o 台帳
```

一枚の中の物に番号を付けて測る。CT などの断面のフォルダは、立体として読む：

```bash
python -m zreso things 断面のフォルダ -o 一覧
```

- 読める物：PNG・TIFF（8/16 bit・小数）・JPEG・BMP・WebP・npy・DICOM（圧縮なしと RLE）
- 分野の決まり：`--field general`（既定）・`cel`（平らな色の絵。差 40 から）・`values`（値そのものに意味がある絵。全体の明るさを合わせない）。自分の JSON も渡せる
- 画素の間隔がファイルに無い時は `--spacing 0.2`（mm）。無ければ px のまま答える
- compare の終わりの番号：0 違いなし・1 違う所がある・2 比べられない／失敗

## 中身

| ファイル | 仕事 |
|---|---|
| `read.py`・`dicom.py`・`volume.py` | 値を変えずに読む |
| `align.py` | 位置合わせ（画素より細かく。誤差つき） |
| `compare.py` | 二枚の違い |
| `things.py`・`ledger.py` | 物の番号・測定・変化の台帳（平面と立体） |
| `report.py`・`cli.py` | 文と図・操作 |

試験は `python -m pytest tests`。精度の測り方は `.claude/skills/image-analyzer-growth/`、記録は `docs/記録/`。

ライセンス：Apache-2.0。
