# Z-Resocorevec

汎用高精度画像解析エンジン

「画像とは何か」を原点に、画素・空間・構造・時間・観測条件を多角的に解析し、画像から得られる情報を可能な限り引き出すことを目指した汎用高精度画像解析エンジン。

## General-Purpose, High-Precision Image Analysis Engine

Built on the fundamental question “What is an image?”, Z-Resocorevec is a general-purpose, high-precision image analysis engine designed to extract as much information as possible from images by analyzing pixels, space, structure, time, and imaging conditions from multiple angles.

[English summary](#english) ・ [使い方](#使い方) ・ [組み込む](#組み込む) ・ [測った数](#測った数) ・ [限界](#限界)

## 何をするか

微細な変化を測り、人間の見落としを減らす。

- **判断を奪わない**：病気や合否は言わない。言うのは、場所・大きさ・濃さの違いと、そう言う理由まで。決めるのは見る人
- **変化を隠さない**：「撮影条件の違いで説明できる」と考えた所も、消さずに灰色の層に残す。測れなかった所は斜線で見せ、「異常なし」に混ぜない
- **見落としを減らす**：見方（ノイズ・良品の範囲・珍しさ・形・撮影条件）を分けて調べ、答えが割れた所は紫で知らせる

元の値（16 bit・小数・HU・温度など）のまま読み、位置・斜め・距離・細かさ・明るさをそろえ、その画像のノイズを物差しにして違いを見つける。学習した AI は使っていない（自作のコードと、numpy・scipy・OpenCV だけ）。同じ画像からは、いつも同じ答えが出る。

| 入口 | 命令 | する事 |
|---|---|---|
| 画像比較 | `compare`・`mirror`・`alone`・`colour`・`look` | 前と今の二枚で、違う所に色を付ける。CT などの断面は立体のまま。左右の比較、1枚だけの検査、下地と乗った色の分け、いくつもの調べ方のまとめも |
| 正常範囲の登録 | `normal` → `compare` | 良品・正常な画像を覚え、その範囲から外れた所を言う |
| 経年変化 | `past`・`follow` | 過去の画像を全部使い、いつから・どれだけの速さかを言う |
| 構造追跡 | `tree`・`motion` | 物の動き・太りを差し引いて、その上の変化を見る |
| 精密測定 | `things`・`gap` | 物の大きさ・間隔を、± 付きで測る |

### 使い道

| | 分野 |
|---|---|
| **数で確かめた（本物の写真）** | 基板の外観検査 |
| **数で確かめた（合成の画像だけ）** | X 線・CT 風の画像の前後の比較、溶接と鋳物の放射線写真風の画像、胸の正面の X 線風の画像、金属の表面、温度の画像、平らな色の画像（アニメ）、染めた標本風の色の画像、布 |
| **使えそうだが、まだ確かめていない** | 本物の X 線・CT の経過、本物の溶接・鋳物の検査、橋やトンネルのひびの経年変化、車や部屋の貸し出し前後の傷、文化財・絵画、印刷物の照合、衛星・ドローンの写真、葉や作物の病気の広がり、顕微鏡 |

医療の道具ではない。診断・治療の判断に使う物としての確かめも、認可も受けていない。

## 使い方

### Windows（入れる作業なし）

[zip をダウンロード](https://github.com/zaksno4510-cloud/Z-Resocorevec/releases/latest/download/Z-Resocorevec-windows-x64.zip)し、展開して `Z-Resocorevec.bat` をダブルクリックすると、ブラウザに画面が開く。64 bit の Windows 10 / 11 用。Python もインターネットも要らない。
zip は `python windows/build.py built` で組める（Linux でも組める。約 83 MB）。GitHub の Windows の機械で「開く → 見本を解析 → 結果 → 終わる」まで、毎回自動で確かめている（`.github/workflows/windows.yml`）。署名はまだ無いので、初めて開く時に注意が出る事がある。

### Python がある機械（Linux・Mac・Windows）

Python 3.13・numpy 2.5・scipy 1.18・OpenCV 5.1 で確かめた（ほかの版と Mac は試していない）。

```bash
pip install -r requirements.txt
```

### 画面で使う

```bash
python -m zreso app
```

ブラウザに画面が開く。左に元の画像と検査する画像、右に操作。解析すると、右の画像が検出結果に替わる。画像はこの機械の外へ送らない。はじめてなら、右下の「見本で試す」。

### 命令で使う

二枚の違う所を見つける：

```bash
python -m zreso compare 前.png 今.png -o 答え
```

`答え/結果を見る.html` をブラウザで開くと、検出・色分け・差・浮かせるを切り替え、弱い候補まで出し、色の付いた所を選んで理由を見られる（ネットは使わない。中に画像が入っているので、渡す相手には気を付ける）。

| 記号と色 | 種類 | 入る所 |
|---|---|---|
| ● 赤 | 明確な変化 | はっきり出ている差。撮影条件の違いで説明できた物は入れない |
| ■ 青 | 位置・形状の変化 | 動いた・形や大きさが変わった |
| ◆ 紫 | 原因がはっきりしない変化 | 差はあるが、撮影条件の違いや、良品でも出る差かもしれない |
| ▲ 黄 | 微細な変化 | 弱いが、差が出ている。偶然の事もある |
| ○ 灰 | 正常変動の範囲 | ずれ・ぼけ・明るさのむらを直したら合った所と、ふだんのばらつき。三つの層に分けて出し入れできる |
| 青い濃淡 | 見えにくい所 | 弱い傷を見落としやすい所（ノイズの多い所・縁の上・良品どうしでも違う所） |
| 斜線 | 見ていない所 | 比べていない所・測れない所 |

本物かどうかは決めない。上の種類から順に、人が確かめるための分け方。

- 番号や印を押すと、その所を拡大する。元の画像と検出結果は、左右いっしょに動く。
- 「浮かせる」は、広くて淡い影を見やすくする。比べて残った差を影の大きさにならし、その分だけを検査した画像に足す（写っていない物は描き足さない）。見せ方だけで、検出の答えは変えない。二枚の比較と、良品との比較で出る。「変化なし」の時も、淡い影かもしれない所があれば、その数を出す。線画には向かない（描いた線のそばに、余計な色が多く付く）。
- 「交互に見る」は、前と今を 0.7 秒ごとに入れ替える。全体の明るさを先に合わせるので、変わった所だけがちらついて見える。
- 一つの物の変化が何件にも分かれた時は、一か所にまとめて出す。押すと中が開く。件数は「変化 4 か所　検出 9 件」のように両方出る。
- 多い時は、種類・確認の状態・「見えている所だけ」で絞れる。
- 一か所ずつ「問題なし・要再検査・確認済み」を付けられ、CSV に書き出せる。未確認の件数は、いつも一番上に出る。
- 検出の確認が終わると、「次へ」のボタンが、まだ大きく見ていない所へ順に案内する。全体の 2 倍以上に拡大して 1 秒以上映した所を、見た所として覚える。「まとめ」と CSV では、検出箇所の確認・画像全体の拡大確認・比べられなかった範囲を、別々の数で出す。映した事を数えるだけで、目が届いたかどうかは分からない。
- 重なった印は「＋3」のようにまとめる。拡大すると分かれる。
- 種類を隠しても、件数と中身は消えない。
- 灰色の層や感度は「表示の設定」にある。
- 「比べられなかった範囲」は、いつも％で出る。
- 日本語と英語を切り替えられる。画面の文とファイルの名前は、命令の前に `--lang ja`・`--lang en` を付けて選ぶ（書かなければ、その機械の言葉。日本語でなければ英語）。JSON の項目名と `kind_id`・`verdict_id` などの英字は、どちらの言葉でも同じ。

色は好きな色に変えられる。「変わり方」に切り替えると、増えた・消えた・動いた・濃さが変わった、の色分けになる。印の無い所を押すと、そこが灰色になった理由と、そこで見つけるにはふつうの何倍の差が要るかが出る。

分かる時は、変わり方を言葉でも言う。名前は形から付けた物で、傷かどうかの判断ではない：

| 言葉 | 見分け方 |
|---|---|
| 元の画像に無い筋が入っている | 細長い変化で、元の画像のその線に境目が無い（傷・ひびなら、こう見える） |
| 元の位置からずれている | 元の画像にあった境目が、別の所へ動いた（折れ・曲がり・外れなら、こう見える）。何 px かも言う |
| 元の画像にあった筋が無い | 元の画像の線（目地・配線など）が消えた |

`--names 部品.csv` で部品の名前の表（一行に `名前,x,y,幅,高さ`）を渡すと、「R4：無くなった」のように名前で言う。渡さない時は、名前を作らない。

良品データ（5 枚以上・色の写真）と比べた時は、部品ごとにも言う：**あるべき物が無い／無いはずの物がある／物はあるが、様子が違う**。
曲がった部品は、元の所に「無い」、行った先に「ある」と出る。見方は四つあり（眺め・画素の段差・群の割れ・群の形）、点数を混ぜずに、それぞれの線で見る。
一つの点数に混ぜると、単独なら見えていた物が打ち消されたため。

そのほかの使い方：

| したい事 | 命令 |
|---|---|
| 良品を覚えて、良品と比べる | `normal 良品1.png 良品2.png … -o 良品.npz` → `compare 良品.npz 今.png` |
| 台や布の上で撮った良品（物の上だけを見る） | `normal … --thing`（外した所は「比べていない所」に数える） |
| 大きな色の写真（縮めて比べ、見つけた所だけ元の大きさで見直す） | `normal … --shrink .4` |
| 同じ物を続けて何枚か撮った（雑音を減らす。3 枚以上なら、1 枚だけの写り込みも外し、外した場所を知らせる） | `compare … --more 今2.png 今3.png` |
| 自動で重ならない | `compare … --points`（同じ四つの点を、前と今で教える） |
| 撮った向きの違いを先に直す | `gap`・`tree`・`motion` に `--straighten` |
| 断面を重ねた立体 | `compare 前.npy 今.npy --solid`（DICOM のフォルダ・何枚も入った TIFF も） |
| 前の画像が無い | `alone 画像.png`・`mirror 画像.png` |

どの命令も `python -m zreso <命令> --help` で全部の選び方が出る。

答えのフォルダに入る物（言葉を英語にすると、名前も英語になる）：

| 日本語 | 英語 | 中身 |
|---|---|---|
| `結果を見る.html` | `results.html` | 動かして見る画面 |
| `結果データ.json` | `comparison.json` | 数と理由の全部 |
| `前と今を並べた図.png` | `comparison.png` | 前・今・色を付けた所 |
| `変化した所.png` | `difference_colours.png` | 差の色 |
| `位置番号の図.png` | `grid_numbers.png` | マス目の番号 |
| `確認の記録.csv` | `check_record.csv` | 人が付けた印（画面から書き出す） |

見方は五つ：

| 見方 | 違うと言う時 |
|---|---|
| ノイズ | その画像のノイズだけでは、まず出ない強さ |
| 良品の範囲 | 良品どうしの違いの、一番大きい所より大きい |
| 珍しさ | 良品を一枚ずつ抜いて確かめ、良品 1 枚に .05 回も出ない |
| 形 | 丸い・細長い・かたまりの形が、良品より強い |
| 撮影条件 | 明るさ・ずれ・ぼけの違いでは、半分も説明できない |

違う所には、画素より細かく測った大きさが ± 付きで付く（面積・直径、線なら幅と長さ、前にも今にもある物なら動いた量と面積の変化。間隔が分かれば mm も）。画像のぼけより細い線の幅は「これ以下」とだけ言う。


## 組み込む

既存の検査装置・ソフトの前か後ろに足して、見落としを減らす部品として使える。解析（どこが・どれだけ・なぜ）と、判定（合格・不合格）は分けてある。**判定の基準は、この中に入っていない**。使う側が、外側に薄く足す。

命令で呼ぶ時は、答えの JSON（`結果データ.json`。英語なら `comparison.json`）を読む。終わりの番号は 0 違いなし・1 違う所がある・2 比べられない／頼み方が違う・3 思いがけない失敗。

Python から呼ぶ時：

```python
from zreso import api

got = api.inspect("今.png", before="前.png", lang="ja")       # 前の画像と
book = api.learn(["良品1.png", "良品2.png", "良品3.png", "良品4.png", "良品5.png"])      # 台や布の上で撮った物は object_only=True（物の外は「比べていない所」になる）
got = api.inspect("今.png", normal=book, spacing_mm=.1)       # 良品と。画像は numpy の配列でもよい

print(got["status"])                                         # different・no_difference・cannot_compare
for c in got["findings"]:                                     # certain：確か（真）か、弱い候補（偽）か
    print(c["at"], c["kind"], c["certain"], c["cause"])
api.judge(got, {"most": {"length_mm": 3}})                    # 使う側の基準を、外から当てる
```

| 鍵 | 中身 |
|---|---|
| `verdict` | 「違う所がある」「違いは見つからない」「同じ」「比べられない」（`why` に理由） |
| `changes`・`maybe` | 違う所。`at` 場所・`box` 囲み・`px` 広さ・`kind` 変わり方・`strength` 強さ（`threshold` が線）・`size` 大きさと ±・`trust` 色・`views` 見方ごとの答え・`cause` 撮り方で説明できる割合 |
| `seen`・`clipped` | 比べた広さの割合・振り切れて測れない所の割合 |
| `bundles` | 同じ所のまとめ。`rows` に中の番号（行は消えない） |
| `limit` | この画像で 9 割見つかる見こみの、一番弱い差 |
| `place`・`focus`・`light` | そろえるために直した量（位置とその誤差・ぼけ・明るさ） |

続けて何枚も調べる時は、始める前に `OPENBLAS_NUM_THREADS=1` を付けると速い。

**守ってほしい事**：`比べられない`・`seen` が小さい・`place` の誤差が大きい時は、合格にせず、人に回す。

## 測った数

最後の版を固めた後、**一度も見ていない素材で、一度だけ**測った数（2026-12-25。† だけは、一つ前の版で 12-24 に測った）。「確か」は印の付いた物、カッコは弱い候補まで含めた数。余計は、傷でない所を知らせた件数。

### 本物の写真

| 素材 | 傷を見つけた：確か（候補まで） | 余計／良品 1 枚 |
|---|---|---|
| 基板 80 枚（VisA の pcb1〜4、良品 12 枚と比べる）† | 61（68）／76 個 | 3.4 件 |
| 1枚だけの検査 120 枚（VisA の candle・capsules・macaroni、手本なし） | **1（42）／60 枚** | .07（8.5）件 |

### 合成の画像（答えが分かっている。現場の値ではない）

| 素材 | 傷を見つけた：確か（候補まで） | 余計／枚 |
|---|---|---|
| 前と今の二枚、8 分野 176 組：ノイズの 1〜3 倍の弱い差 | 56／171 個 | 全体で .03 |
| 　〃　3〜10 倍 | 156／171 個 | |
| 　〃　10 倍より強い | 298／298 個 | |
| 斜め（14 度まで）45 組 | 112／147 個 | .24 |
| 撮る距離が違う（.6〜1 倍）45 組 | 63／78 個 | .20 |
| レンズのゆがみ 45 組 | 110／144 個 | .35 |
| 溶接の放射線写真風 22 枚（良品 10 枚と） | 17（29）／32 個 | .50（1.0） |
| 鋳物の放射線写真風 22 枚（良品 10 枚と） | 17（20）／24 個 | 0（.17） |
| 胸の X 線風（正常な人 12 人と） | 強い影 5（6）／7・弱い影 2（3）／11・もや 3（3）／6 | .38（.75） |
| 胸の X 線風（左右の比較） | 強い影 3（3）／7・弱い影 1（1）／11・もや 4（4）／6 | 2.25（3.1） |
| CT 風の立体、呼吸のずれ 10 mm まで | 新しい影 46／48・太った影 26／32 | .1 |
| 1枚だけの検査 65 枚 | 48（50）／53 枚 | .11 前後（2〜6） |

淡い影を浮かせる表示（0.2.2、2026-12-26、見ていない合成の素材。影の濃さは、胸が一画素の雑音の 0.4〜6 倍、ほかが 0.3〜1.5 倍）：

| 素材 | 色が付いた影 | 普通の検出が「確か」と言えなかった影のうち | 影でないのに色が付いた所 |
|---|---|---|---|
| 胸のレントゲン風（同じ人の前と今、32 組） | 21／24 個 | 4／7 個 | 5.9 か所／枚 |
| ほか 8 種類（CT 風・金属の表面・布目・熱の写真・組織の色など、64 組） | 111／144 個 | 47／80 個 | 8.9 か所／枚 |

影でない所にも色が付くので、検出の数には入れていない。本物の写真と、使う人での確かめは、まだ。

続けて撮った写真を重ねる `--more`（0.2.1、2026-12-26、見ていない合成の 16 組・傷 60 個。半分の組は、4 枚のうち 1 枚に物が写り込む）：

| | 傷を見つけた：確か | 写り込みを「変化」と言った組 |
|---|---|---|
| 4 枚を重ねる（0.2.1） | 60／60 個 | 1／8 |
| 4 枚を重ねる（0.2.0） | 60／60 個 | 8／8 |

### 測る細かさ（合成）

| 測る物 | 間違いの真ん中（9 割がこの中） | 本当の値が ±2 倍に入る |
|---|---|---|
| 物と物の間隔、10 px 以上 | .04 px（.12） | 95 % |
| 　〃　2〜10 px | .06〜.07 px（.16） | 93〜96 % |
| 動いた量 | .14 px（.51） | 97 % |
| 線の幅（測れた 33／58 本） | .07 px（.28） | 97 % |
| 線の長さ | .23 px（2.3） | 93 % |
| 丸い所の広さ | 1.5 %（7.8） | 98 % |
| 立体の増えた体積 | 6.7 %（45） | 86 % |

位置合わせの誤差は、斜め・距離・ゆがみのある 135 組で、真ん中 .01〜.06 px、一番悪い組で 1.2 px。

くわしい表と、効かなかった案の記録は [docs/記録](docs/記録)。

## 限界

- 見落とし 0 は約束しない。どれだけ弱い差まで見つかるかは、画像ごとに `limit` で言う
- 比べて違いを見つける力を本物の写真で確かめたのは、基板だけ。ほかの分野の数は、答えの分かっている合成の画像の値
- 作りながら見ていた素材より、見ていない素材では数が落ちる事がある。胸の X 線風の画像の弱い影は 9/11 → 2/11、溶接は 24/32 → 17/32 だった。上の表は、見ていない素材の方の数
- 平らな面が前提。高さのある物を違う向きから撮ると、側面が違いに見える。斜めは 14 度まで、距離の違いは .6〜1 倍まで確かめた
- 二枚だけの比較で、照明のむらが ±4 % ある時は、余計な知らせが増える。良品が 5 枚以上あれば、良品データを作る方がよい
- 全体の 15 % より広い変化は、照明の傾きと見分けにくい。左右の比較は、弱い違いを見落とす事がある
- 画素のぼけより小さい物の大きさは、上の限りだけを言う。小さい平らな穴の面積は、1.3〜1.4 倍に大きく出る
- 1枚だけの検査は、本物の写真では「見る順番を付ける」まで（傷のある 60 枚のうち、確かに言えたのは 1 枚、弱い候補まで見ると 42 枚。良品にも候補が平均 8.5 件出る）。良品の写真があるなら、良品と比べる
- 「動いた量」は 12 px より大きい動きを測れない（測れない所として赤い枠で示す）。大きな動きは「画像比較」で測る
- 台や布の上で撮った良品は、`--thing`（画面では「物の上だけを見る」）を選ばないと、余計な知らせが 3 倍ほどに増える
- 前の画像に無かった弱い差が、良品どうしのばらつきと同じ大きさの時は、傷でも候補に出ない事がある
- 読めない画像：GIF・JPEG 2000・AVIF、JPEG 系で圧縮された DICOM
- 分野の決まり `cel`（平らな色の図面・イラスト）は、差が 40 段より小さい塗りの違いを数えない。薄い違いまで見るなら `general`
- 速さは、1 枚（600×400 画素ほど）で 5〜10 秒、大きな色の写真（1500×1000 画素ほど）を良品と比べると約 1 分（1 つの CPU）。流れ作業の速さには、まだ合わない

## 中身

| 役目 | ファイル（`zreso/`） |
|---|---|
| 入口 | `cli.py`（命令）・`app.py`＋`app.html`（画面）・`api.py`（組み込み用。ここの名前は、版が変わっても勝手に変えない）・`gate.py`（使う側の基準を外から当てる） |
| 読む | `read.py`・`dicom.py`・`volume.py`・`ends.py`（振り切れ）・`shots.py`（続けて撮った画像をまとめる） |
| 重ねる | `align.py`（位置・なだらかなずれ）・`tilt.py`・`square.py`（斜め・距離）・`focus.py`（ぼけ）・`light.py`（明るさ）・`flex.py`（立体） |
| 違いを見つける | `compare.py`・`windows.py`・`seek.py`・`places.py`・`noise.py`・`waver.py`・`habit.py`・`solid.py`・`closer.py`（元の大きさで見直す） |
| 良品と比べる | `normal.py`・`goods.py`・`rarity.py`・`shapes.py`・`parts.py`・`groups.py`・`palette.py` |
| 1枚だけ・左右・過去 | `alone.py`・`peers.py`・`plain.py`・`family.py`・`order.py`・`mirror.py`・`past.py`・`look.py` |
| 測る・追う | `size.py`・`bulk.py`・`gap.py`・`strand.py`・`things.py`・`ledger.py`・`motion.py`・`tree.py`・`sheet.py` |
| 理由と言葉 | `cause.py`・`trait.py`・`names.py`・`bundle.py`・`say.py`＋`locales/` |
| 見せる | `report.py`・`draw.py`・`lift.py`・`view.py`＋`view.html`・`enlarge.py`・`sample.py` |
| 土台 | `base.py`・`fields.py`＋`fields/`・`kit.py`・`work.py` |

試験は `python -m pytest tests`。測り方は `.claude/skills/image-analyzer-growth/`、触る時の決まりは [AGENTS.md](AGENTS.md)。

ライセンス：Apache-2.0。使っている物の権利の表示は `NOTICE`、確かめにだけ使った資料は [docs/確かめに使った資料.md](docs/確かめに使った資料.md)。

## English

**Detect precisely. Present clearly. Let humans decide.**

Z-Resocorevec measures subtle changes in images and helps people miss less. It does not diagnose and it does not decide pass or fail. It reports where something differs, by how much, how sure it is, and why it says so. A person makes the decision.

- **It never hides a change.** Differences that can be explained by the way the picture was taken (shift, blur, uneven light) stay visible in their own layers. Places that could not be measured are hatched and are never counted as “no change”.
- **It sorts what it finds, so a person knows where to look first.** Each group has a colour and a symbol. Hiding a group never deletes it, and the number of unchecked places is always shown.

| Group | Meaning |
|---|---|
| ● Clear changes (red) | A distinct difference that imaging conditions do not explain |
| ■ Position / shape changes (blue) | Moved, or changed in shape or size |
| ◆ Changes of uncertain cause (purple) | A difference that may also come from imaging conditions, or that good samples show too |
| ▲ Subtle changes (yellow) | Weak, but a difference is there |
| ○ Normal variation (grey) | Explained by the spread of good samples or by imaging conditions |

- **It says the change in plain words when it can.** “A line that is not in the original picture” (what a scratch or crack looks like), “shifted from its original position” (what a break, bend or dislocation looks like, with the amount in pixels), “a line that was there is gone”. With five or more good colour samples it also says “something that should be here is missing” and “something is here that should not be”. These words describe shape, not cause.
- **It is explainable and repeatable.** No trained model is used. The same input gives the same answer, with numbers and reasons in JSON.

What it covers:

| Term | In this engine |
|---|---|
| Subpixel measurement | Area, diameter, width, length and gaps, each with ± |
| Image registration | Shift, rotation, scale, mild perspective, lens distortion and smooth bending, with an estimated error |
| Change detection | Two images, a time series, or two image volumes (such as CT slices) |
| Industrial visual inspection | Learn the normal range from good samples, then report what falls outside it |
| Non-destructive testing (NDT) | Synthetic radiographs of welds and castings so far; real radiographs are not tested yet |
| Defect detection | It supports defect inspection by finding changes. It does not name or judge defects |
| Hierarchical object tracking | An object’s own movement and growth are removed before looking at changes on it |
| Uncertainty quantification | ± on sizes, position error, and the weakest difference that can be found in this image |
| Human-in-the-loop, explainable, non-ML image analysis | Layers, colours and reasons for a person to judge |

On 64-bit Windows 10/11, [download the zip](https://github.com/zaksno4510-cloud/Z-Resocorevec/releases/latest/download/Z-Resocorevec-windows-x64.zip), extract it, and double-click `Z-Resocorevec.bat`; no Python or internet connection is needed. Build the zip with `python windows/build.py built` (about 83 MB). It is not code-signed yet, so Windows may show a warning the first time.

Quick start with Python:

```bash
pip install -r requirements.txt
python -m zreso --lang en compare before.png after.png -o out
```

Open `results.html` in `out` with a browser, or read `comparison.json` next to it. Or run `python -m zreso app` to work on screen: the two images stay on the left and the controls on the right. Images never leave the computer. The page switches between English and Japanese. Add `--lang en` or `--lang ja` before the command to choose the language of messages and file names. In the JSON, keys and identifiers such as `kind_id` and `verdict_id` are the same in every language.

For photos taken on a table or cloth, register the good items with `normal … --thing` (on screen: “Look only at the object”). The background is then left out and counted as “not compared”.

Limits: change detection has been tested on real photographs of circuit boards only. The other detection figures come from synthetic images with known answers. Checking a single image without a reference only helps to decide where to look first. It is not a medical device.

License: Apache-2.0.
