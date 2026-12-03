# BURST 原稿の LaTeX ソース

拡散モデルによる分布外検知の手法 **BURST** の日本語原稿(26f WIP中間発表)の LaTeX ソースです。組み上がった PDF は [`../BURST_JA_1203.pdf`](../BURST_JA_1203.pdf) です(本文8ページ、参考文献、そのあとに Appendix。全24ページ)。

**BURST: Broken Symmetry as a Unit of Length for Out-of-Distribution Detection with Diffusion Models**

BURST は、学習用の画像とその転置(縦と横の入れ替え)をノイズ除去器に通したときの記述子の距離を「長さの単位」にして、入力から学習用の画像までの最近傍の距離をその単位で割ります。学習するものはなく、推論は途中で打ち切る1回の順伝播です。

## 中身

| パス | 内容 |
|---|---|
| `main.tex`, `preamble.tex` | 本文と、そのプリアンブル。pLaTeX、2段組(`miru2025j.cls` 同梱) |
| `supp.tex` | Appendix。A 理論の補足(定理1の一般形、命題2、定理2の証明)、B 分布内データセットごとの構成と計算時間、C train 画像での確認の詳細、D 全51組の値、E 解像度256×256の ImageNet-1K(ADM)、F 潜在空間のモデルと Transformer(EDM2、DiT、U-ViT)、G 90度の倍数でない回転、H 分布を対称にする介入、I 共変量シフト、J 命題1による予測 |
| `latexmkrc` | pLaTeX と dvipdfmx で組む指定。`main.tex` と同じ階層(プロジェクトの直下)に置く |
| `figs/*.tex` | 図のソース(TikZ)。`fig_teaser` は図1(考え方)、`fig_method` は図2(構成)、`fig_shift` は図3(定理1)、`fig_rot` は図4(回転の角度と AUROC。`gen/mk2.py` が書き出す)。`fig_desc`、`fig_sym`、`fig_score` は Appendix A の模式図。`fig_prof5`、`fig_amp256` は振幅の並び |
| `figs/pdf/` | 図を1枚ずつ PDF にしたもの。原稿はこれを読み込む(速く組め、TeX Live の版によらず同じ図になる) |
| `gen/mk.py` | `data/*.json` から、本文の数値(`numbers.tex`)、表(`tab_*.tex`、`supp_*.tex`)、データの図のソースを書き出す |
| `gen/mk2.py` | `data/ext/*.json` から、12月2日の版で加えた実験の数値(`numbers2.tex`)、表(`tab_gen.tex`、`supp_tf.tex` など)、図4のソースを書き出す |
| `gen/mkfigs.py` | `figs/*.tex` から `figs/pdf/*.pdf` を作り直す |
| `data/` | サーバで計算した結果の JSON(md5 を `mk.py` で確認)。`t1time.json` と `t2time.json` は表1と表 S5 の秒/枚、`prof5.json` は図 S2、`u256.json` と `u256_amp.json` は Appendix E の値と図。`ext/` は Appendix F–J と5.3節、5.5節、5.6節の値(回転による単位、EDM2・DiT・U-ViT、介入、共変量シフト、命題1による予測、計算時間) |
| [`../../code/burst_score.py`](../../code/burst_score.py) | スコアの参照実装(原稿のビルドには使わない) |

## スコア

記述子 $g\in\{f,z\}$ ごとに、入力 $x$ から学習用の画像 $x_i$ までの距離 $r_g(x,i)$ を、その画像の転置距離 $\tau_g(i)=|g(x_i)-g(\mathbf{T}x_i)|$ で割り、近い順に $1/k$ の重みで平均します。

$$B_g(x)=\sum_{k=1}^{N} w_k \log\frac{\tau_g(i_k)}{r_g(x,i_k)},\qquad w_k=\frac{1/k}{1+\frac{1}{2}+\cdots+\frac{1}{N}}$$

$$s(x)=d_f\,B_f(x)+d_z\,B_z(x)$$

## 結果

確認用の画像(手法を固定したあとに引いた、本研究で一度も使っていない画像。1回だけ評価)。5つの分布内データセット、自然画像の分布外集合での平均。

| 手法 | 平均 AUROC (%) | FPR95 (%) |
|---|---|---|
| BURST | 96.4 | 15.5 |
| 単位なし(距離のみ) | 93.6 | 24.8 |
| CFS の kNN ヘッド(同じ拡散モデルを用いる先行手法で最も強い) | 88.0 | 37.6 |

51組すべての値(確認用の画像と test 画像)は、Appendix D の表にあります。

## ビルド

Overleaf: このフォルダ(`paper/tex`)の中身を zip にしてアップロードする(New Project → Upload Project)。`latexmkrc` がプロジェクトの直下に入るので、メニューの Compiler がどの設定でも pLaTeX と dvipdfmx で組まれる。

手元:

```
python3 gen/mk.py            # 数値、表、図のソースを data/ から書き直す(省略可)
python3 gen/mk2.py           # 同じく data/ext/ から(省略可)
latexmk main.tex             # latexmkrc を読んで main.pdf まで作る
python3 gen/mkfigs.py        # 図のソース(figs/*.tex)を直したときだけ。figs/pdf/ を作り直す。そのあとでもう一度 latexmk
```

図は `figs/pdf/` の PDF を読み込む。ソースから直接組むには、`main.tex` の `\input{preamble}` の次の行に `\figpdffalse` と書く(組む時間は約4倍になる。Overleaf の無料プランの制限時間10秒を超えることがある)。

和文フォントが埋め込まれない環境(`kanji-config-updmap status` が noEmbed)では、最後に `dvipdfmx -f ptex-haranoaji.map -o main.pdf main.dvi` を実行する。

## この版(2026年12月3日)について

- 本文を8ページにし、参考文献のあとに Appendix(A–J)を置いた。
- 5.5節(90度の倍数でない回転)を加えた。15度刻みの回転で単位を作り、補間の方法(双線形、最近傍、フーリエ)と、帯域を円形に制限して内接円で切り抜く厳密な回転で比べた。詳細は Appendix G。
- 5.6節に、分布を対称にして学習し直す介入(Appendix H)と、命題1による予測(Appendix J)を加えた。
- 5.3節(ほかのモデルと解像度)を加えた。ADM(Appendix E)に、EDM2(解像度512の潜在空間の U-Net)、DiT-XL/2、U-ViT-S/2 を加えた(Appendix F)。共変量シフトは Appendix I。
- Appendix A に、定理1の一般形、命題2、定理2の証明を置いた。4節の模式図のうち3つは Appendix A に移した。
- 単位を作る変換を替えた表(前の版の表3)は Appendix C に移した。
- 前の版の図2(1組のスコアの分布)は外した。図1は本文の幅に合わせて横に並べ直した。
- 「単位になるのは格子の対称変換に限られる」という書き方をやめ、「最もよい単位になる」とした(CIFAR-10 では、厳密な45, 60, 120度の回転による単位と転置による単位の差が0.3から0.7ポイントしかない)。
- 5節は、先行手法との比較、ほかのモデルと解像度、単位の分析の順にした。
- 図 A5 の SVHN の線は、振幅がどの画像でも同じになる3つのブロックの前後をつないで描いている。
- 概要に、学習を用いる構成と上下反転での限界を1文で戻した。
- 表2(ほかのノイズ除去器)に CFS の2つのヘッドの列と、LSUN bedroom, cat, horse の行を加えた。Appendix E に LSUN の3つのモデル(出どころのそろった256×256。bedroom は縮小と白黒化の対照つき)、Appendix F に潜在空間のモデル(EDM2, DiT)での CFS との比較を加えた(`data/ext/g256.json`, `aa_*.json`, `ab_*.json`)。
- 近傍の距離を単位にする方法についての記述を直した(消えるのは絶対的な密度で、近傍との密度の比は残る。はじめに、4.4節、関連研究)。系1の逆向きに、ガウスでぼかす操作が1対1であることを加えた。5.3節に、Transformer を読み出しブロックで打ち切ったときの結果と、SSB-hard で弱いことを書いた。Appendix C の「入力は転置しない」の値が表3と違う理由(バンクの大きさ)を書いた。おわりにの「残る課題」の段落を削った。
- LSUN cat では単位の上積みがなく、CFS の kNN ヘッドを下回る。概要、5.3節、おわりにの「ほかのノイズ除去器でも単位が精度を上げる」を「7つのうち6つで」に直し、cat の結果と、読み出しブロックの規則の弱点を書いた。
- 本文の値と表1は前の版から変えていない。
