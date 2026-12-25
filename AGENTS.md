# この仕組みを触る AI・開発者へ

画像の変化を測る解析エンジン（Python）。病気の名前や合否は言わない。言うのは、場所・大きさ・濃さの違いと、その理由まで。

*For coding agents: this engine measures changes in images. It must not name diseases or decide pass/fail. Keep the rules below. Code comments are in Japanese; keep that style. Messages are written in Japanese with `phrase("…{0}…", value)` and translated in `zreso/locales/en.json`; a test fails if a translation is missing.*

## 動かす

```bash
pip install -r requirements.txt
python -m zreso compare 前.png 今.png -o 答え
python -m pytest tests
```

画面は `python -m zreso app`。

試験は全部で 1 時間ほどかかる。直した部品の試験だけなら `python -m pytest tests/test_tilt.py` のように選ぶ。

## 崩さない事

1. **変化を黙って消さない**。余計だと考えた物も、灰色の層と理由を残す。測れなかった所は斜線にし、「違いなし」に混ぜない
2. **元の値を持ち続ける**。16 bit・小数・HU を 8 bit に落とすのは、人に見せる絵を作る時だけ
3. **しきい値は、その画像のノイズか、良品のばらつきから決める**。「40」のような裸の数を、判定に使わない
4. **判定の基準（合格・不合格）を、本体に入れない**
5. **測って、良くなった物だけを残す**。測り方は `.claude/skills/image-analyzer-growth/SKILL.md`。直す前と後を同じ素材で比べ、悪くなった分野が無い事を確かめる
6. **使う物は、商用でも使え、出どころを書けば済む物まで**（CC0・CC BY・MIT・BSD・Apache-2.0）。使ったら `NOTICE` か `docs/確かめに使った資料.md` に書く
7. **人に見せる文は `say.phrase("…{0}…", 値)` で書き、訳を `zreso/locales/en.json` に足す**（抜けると `tests/test_say.py` が落ちる）。文を条件分けや計算に使わない
8. **単体で見れば正しい機能が、ほかとぶつかって潰れるなら、モードを分ける**。点数を一つに混ぜない。それぞれが自分の線を持ち、どれか一つで見えれば知らせる。
   直す段（ずれ・ゆれ・ぼけ・くせ）を足す時は、それが本物の変化まで直して隠していないかを必ず測る。過去に、板一枚のずれを「縁のゆれ」と「なだらかなずれ」が隠していた

## どこに何があるか

部品の表は `README.md` の「中身」。弱い所と、その原因は `docs/棚卸し_弱い所_20261224.md`。効かなかった案も含めた記録は `docs/記録/`（同じ事を試す前に読む）。
