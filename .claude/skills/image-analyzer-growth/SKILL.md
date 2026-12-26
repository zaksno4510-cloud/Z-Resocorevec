---
name: image-analyzer-growth
description: Z-Resocorevec（汎用の画像解析機）の精度を上げる・部品を足す・しきい値や検出の仕組みを変える時の進め方。答えの分かっている素材で「見つけた割合・余計な知らせ・9割見つかる強さ」を測る台（bench.py）と、勝つべき物差し（classic.py）付き。画像解析、検出、傷・病変・ひび・異常・変化の検出、位置合わせ、寸法の測定、AIモデルや学習データの採用、「精度を上げて」「見逃しを減らして」「誤検出が多い」「もっと良い方法は」と言われたら、コードを触る前に必ず使う。
---

# 画像解析機を育てる

良くなったかどうかは、絵を見た感じでなく、答えの分かっている素材で決める。理由：一つの分野で値を直すと、別の分野が黙って悪くなる。実際、元のソフトの「差が 40 を超えたら変化」は、アニメでは正しく、CT では 80 個中 0 個しか見つけなかった。

## 進め方

1. **目的を一文で書く**：何を、どの絵から、どれだけ見逃さずに。書けない時は `image-domain-intake` を先に使う。
2. **素材を先に全部作る**：目的から逆算し、必要な傷の種類・強さ・大きさ・傷の無い絵を、試す前に用意する。試しながら素材を足すと、部品に都合の良い素材になる。
3. **今の数を取る**（直す前）。
4. **一つだけ変える**。二つ同時に変えると、どちらが効いたか分からない。
5. **同じ素材で測り、`check` で比べる**。どの分野も悪くならなければ採る。
6. **仕上げに一度だけ、別の seed（1001 以上）で確かめる**。これを見て値を直したら、その seed は使い終わり。次は新しい番号にする。
7. **記録する**（下の型）。

同じ直し方で 3 回続けて良くならなければ、値をいじるのをやめ、一段手前を疑う。順番は、読み込み（階調を失っていないか）→ 位置合わせ → 雑音の見積もり → 判定。元のソフトで一番効いたのは判定でなく読み込みだった。

## 測る

必要な物は numpy・scipy・opencv-python-headless。素材は 8 分野（X線・CT・外観・平らな色・光子の少ない絵・温度・色・織物）で、位置と明るさのずれ、雑音の違いも入れてある。classic は全分野で 1 回 10 秒ほど、`zreso` は 1〜2 分。`--fields xray,ct` で分野を絞れる。

```bash
python scripts/bench.py make 素材_1 --seed 1
python scripts/bench.py run 素材_1 --detector scripts/classic.py:detect -o 前.json
python scripts/bench.py run 素材_1 --detector scripts/engine.py:detect -o 今.json   # 今の zreso
python scripts/bench.py check 前.json 今.json
```

目的に合わせた素材も作れる：

```bash
python scripts/bench.py make 素材_無傷 --seed 2 --only-clean 32
python scripts/bench.py make-normal 素材_正常 --seed 1
python scripts/bench.py make-solid 素材_立体 --seed 1
```

`--only-clean` は傷の無い組だけで、余計な知らせを数える（傷のある組だけで数えると、珍しい失敗が見えない）。`make-normal` は、同じ物を何度も撮った組で、毎回ずれ・露出・なだらかな揺れ（呼吸や置き方）が入る。`make-solid` は CT に似せた断面の重なり。測る関数は `scripts/engine.py` の `detect`・`detect_with_maybe`・`detect_normal`・`solid`（立体）・`solid_by_slices`（立体の比べる相手）。

日を変えて何度も撮った組（`past`）と、動いた量が分かっている組（`motion`）：

```bash
python scripts/bench.py make-series 素材_流れ --seed 1
python scripts/bench.py run 素材_流れ --detector scripts/engine.py:series -o 今.json
python scripts/bench.py make-motion 素材_動き --seed 1
python scripts/bench.py motion 素材_動き --detector scripts/engine.py:motion -o 今.json
```

`series` は、比べる相手の `series_first`（最初と今の二枚だけ）・`series_mean`（過去の平均と今）と並べて読む。相手に勝っていなければ、何枚も使う意味が無い。`motion` は誤差の小ささだけでなく、「動いていないのに」（動いたと言った割合）と「±2倍に入る」を見る。

物が動く・太る・回るのと同時に、その上の所も変わる組（`tree`）。比べる相手の `compare` と並べて読む：

```bash
python scripts/nest.py make 素材_階層 --seed 1
python scripts/nest.py run 素材_階層 <zreso のあるフォルダ> tree
```

物どうしの間隔（`gap`）。答えの間隔は計算で分かっている。`--by pixels` は、画素を数えるだけの比べる相手：

```bash
python scripts/gaps.py make 素材_間隔 --seed 1
python scripts/gaps.py run 素材_間隔 <zreso のあるフォルダ>
```

.1 px を争う測定では、素材の描き方と採点の方が先にずれる。外れが前と今で同じ向きに出たら、雑音を消した絵で、素材・採点・部品のどれがずれているかを切り分ける。

揺れや位置のずれを直す変更では、余計が減った事だけで喜ばない。**一つの物だけが動いた・太った組でも必ず測る**。ずれの直しは、本物の変化も一緒に消しうる（実際に一度、4 px 動いた物を黙って消した）。

大きさ・幅・長さ・動きの測り方を変えた時は、別の台で測る（1 回 90 秒ほど）：

```bash
python scripts/sizes.py make 素材_大きさ --seed 1
python scripts/sizes.py run 素材_大きさ -o 今.json
```

間違いの小ささと同じくらい、`範囲内(2倍)` を見る。95 % より低ければ、付けた誤差が小さ過ぎて「正確なふり」をしている。答えの数（`答えた`）が減る代わりに間違いが減る直しは、弱い所を「これ以下」と言えていれば良い。測る部品が落ちて、見つけた違いまで失っていないか、検出の台でも必ず確かめる。

雑音のくせ（横しま・網目・むら）に関わる変更では、くせのある組も測る。`soft` は、くせを引いても得をしないはずの公平な組で、ここが理屈の限界より伸びたら、どこかがおかしい：

```bash
python scripts/bench.py make 素材_くせ --seed 1 --fields streak,cloud,grid,soft
```

斜めから・近くや遠くから撮った二枚（`--far` は遠さも、`--lens .03` はレンズの歪みも足す）。正面から撮った組（0 度）が悪くなっていないかを、必ず並べて読む：

```bash
python scripts/tilt.py make 素材_斜め --seed 1
python scripts/tilt.py run 素材_斜め <zreso のあるフォルダ>
```

別々の物どうしを比べる仕組み（`normal --people`・`mirror`・丸い所と細長い所）は、次の二つの台で測る。どちらも、先に `learn` で台帳を作る。良品・正常な人の絵で何を言ったか（余計）を、見つけた数と同じ重さで見る：

```bash
python scripts/welds.py make 素材_溶接 --seed 1
python scripts/welds.py learn 素材_溶接 <zreso のあるフォルダ>
python scripts/welds.py run 素材_溶接 <zreso のあるフォルダ> -o 今.json
```

```bash
python scripts/bodies.py make 素材_胸 --seed 1
python scripts/bodies.py learn 素材_胸 <zreso のあるフォルダ>
python scripts/bodies.py run 素材_胸 <zreso のあるフォルダ> normal -o 今.json
```

呼吸で動いた立体と、体積の ±：

```bash
python scripts/breaths.py make 素材_呼吸 --seed 1
python scripts/breaths.py run 素材_呼吸 <zreso のあるフォルダ> -o 今.json
```

台帳（`.npz`）の名前には zreso のフォルダの名前が入る。版を変えたのに古い台帳で測る間違いを防ぐため、測る版はフォルダごと写して、名前を変えて固める。測っている間は、その版のファイルを触らない。

本物の基板の写真は二つある。VisA は色つきで、別々の個体を手で置き直して撮った物（取り方は `scripts/visa.py` の頭）。`調整` の組で直し、`確かめ` の組は版を固めてから一度だけ見る：

```bash
python scripts/visa.py normal 素材/visa <zreso のあるフォルダ> --refs 12 --scale .4 --only-thing
python scripts/visa.py run 素材/visa <zreso のあるフォルダ> 調整 --refs 12 --scale .4 -o 今.json
```

続けて撮った写真を重ねる `--more` は、`python scripts/shots.py make 素材 --seed 1` → `run 素材`。「横切り」は、一枚だけに写り込んだ物を変化と言った数（0 がよい）。

淡い影を浮かせる表示は、`python scripts/lifts.py make 素材 --seed 1` → `run 素材`。色が付いた影と、影でない所の色の数を、いっしょに見る（片方だけなら、いくらでも良くできる）。

まわりが白くて細長い物の位置合わせは、`python scripts/figs.py same --seed 1`（縮めた・回した同じ人物）と `other`（別の人物どうし。「重ねた」と言い切らないか）。境の値を変える時は `usual 素材` で、ふつうの正しい組を巻き添えにしないかも見る。

DeepPCB は白黒 2 色で、傷の多くは人が描き足した物。取り方と、言って良い事の範囲は `scripts/boards.py` の頭に書いてある。`last` の組は、最後に一度だけ見る。見た後で直したら、`more` で、まだ見ていない組を足して確かめ直す：

```bash
python scripts/boards.py run 素材/pcb dev -o 今.json
```

試験の絵には、縦と横の両方に、変わらない目印を入れる。片方だけだと、位置合わせが、変わった物そのものに合ってしまう。

部品の約束は `関数(基準の絵のパス, 調べる絵のパス) -> [{"box": [x, y, 幅, 高さ]}, …]`。配列でなくパスで渡すのは、読み込みの間違いもいっしょに測るため。

- `c90`：9 割見つかる傷の強さ（傷と雑音の比）。小さいほど良い。`c90/95` はその 95 % 上限で、合否にはこちらを使う。
- `余計/枚`：傷でない所を知らせた回数。割合だけ上げてこれが増えたら、良くなっていない。
- `ずれ有` が `ずれ無` より大きく低い時は、判定でなく位置合わせを直す。
- `落ちた` が 0 でない時は、数を読む前に理由を直す。

合成の素材は、雑音が素直なぶん古典の方法に有利に出る。**合成での合格は「本物で試してよい」の意味**で、現場で使えるという意味ではない。本物の素材での測り方と指標の選び方は [references/metrics.md](references/metrics.md)。

## 崩さない決まり

- **コードは自分で書く**：人の技術は考え方の参考まで。他のライブラリは、土台（numpy・scipy・OpenCV）と、試験の答え合わせだけに使う（持ち主の方針、2026-12-22）。
- **特定の分野の都合を芯に入れない**：分野ごとの違いは `zreso/fields/*.json` に書く。

- **元の値を最後まで持つ**：16 bit・小数・HU を 8 bit に落とすのは、人に見せる絵を作る時だけ。落とすと弱い傷は消え、後のどの部品でも戻せない。
- **値の意味を絵ごとに変えない**：最大値で割ると、明るい点が一つ入っただけで同じ値が別の値になる。
- **しきい値は雑音か、分野の決まりで書く**：「40」のような裸の数は、別の装置で意味を失う。
- **「分からない」を返せるようにする**：比べていない所、読めない絵、範囲の外を「異常なし」に混ぜない。検査では、黙った見逃しが一番高くつく。
- **大きさは mm と誤差つきで**：画素の間隔が分からない時は px のまま出し、mm と書かない。
- **AI は、古典に数で勝った所だけに足す**。勝った分野・素材・差を記録に残す。

## 外の物を足す時

コードだけでなく、学習済みの重みと学習データの条件も別々に見る。この三つは条件が違う事が多い。確かめ済みの一覧は [references/licenses.md](references/licenses.md)。一覧に無い物は、配布元の LICENSE を開いてから足す。

## 記録の型

`docs/記録/` に、変更ごとに 1 枚。悪くなった試しも残す（次の人が同じ事をしないため）。

```markdown
# <何を変えたか>　YYYY-MM-DD
- 目的：
- 変えた事（一つ）：
- 数：分野ごとに 見つけた・余計/枚・c90/95 の 前 → 今（素材の seed）
- 別の seed での確かめ：
- 採った／採らなかった、その理由：
- まだ言えない事：
```
