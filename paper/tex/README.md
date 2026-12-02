# BURST 原稿の LaTeX ソース

拡散モデルによる分布外検知の手法 **BURST** の日本語原稿(26f WIP中間発表)の LaTeX ソースです。組み上がった PDF は [`../BURST_JA_1202b.pdf`](../BURST_JA_1202b.pdf) です(本文と参考文献で9ページ、そのあとに補足資料が7ページ)。

**BURST: Broken Symmetry as a Unit of Length for Out-of-Distribution Detection with Diffusion Models**

BURST は、学習用の画像とその転置(縦と横の入れ替え)をノイズ除去器に通したときの記述子の距離を「長さの単位」にして、入力から学習用の画像までの最近傍の距離をその単位で割ります。学習するものはなく、推論は途中で打ち切る1回の順伝播です。

## 中身

| パス | 内容 |
|---|---|
| `main.tex`, `preamble.tex` | 本文と、そのプリアンブル。pLaTeX、2段組(`miru2025j.cls` 同梱) |
| `supp.tex` | 補足資料。S.1 分布内データセットごとの構成と計算時間、S.2 train 画像での確認のブロックごとの詳細と振幅の並び(図2つ)、S.3 全51組の値(表3つ)、S.4 解像度256×256の ImageNet-1K(表1つ、図1つ) |
| `latexmkrc` | pLaTeX と dvipdfmx で組む指定。`main.tex` と同じ階層(プロジェクトの直下)に置く |
| `figs/*.tex` | 図のソース(TikZ)。`fig_teaser` は図1(考え方)、`fig_hist` は図2(スコアの分布)、`fig_method` は図3(構成)、`fig_shift`、`fig_desc`、`fig_sym`、`fig_score` は4節の模式図(図4–7)。`fig_prof5`、`fig_amp256` は振幅の並び |
| `figs/pdf/` | 図を1枚ずつ PDF にしたもの。原稿はこれを読み込む(速く組め、TeX Live の版によらず同じ図になる) |
| `gen/mk.py` | `data/*.json` から、本文の数値(`numbers.tex`)、表(`tab_*.tex`、`supp_*.tex`)、データの図のソースを書き出す |
| `gen/mkfigs.py` | `figs/*.tex` から `figs/pdf/*.pdf` を作り直す |
| `data/` | サーバで計算した結果の JSON(md5 を `mk.py` で確認)。`t1time.json` と `t2time.json` は表1と表 S5 の秒/枚、`prof5.json` は図 S2、`u256.json` と `u256_amp.json` は S.4 の値と図 S3 |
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

51組すべての値(確認用の画像と test 画像)は、補足資料 S.3 の表にあります。

## ビルド

Overleaf: このフォルダ(`paper/tex`)の中身を zip にしてアップロードする(New Project → Upload Project)。`latexmkrc` がプロジェクトの直下に入るので、メニューの Compiler がどの設定でも pLaTeX と dvipdfmx で組まれる。

手元:

```
python3 gen/mk.py            # 数値、表、図のソースを data/ から書き直す(省略可)
latexmk main.tex             # latexmkrc を読んで main.pdf まで作る
python3 gen/mkfigs.py        # 図のソース(figs/*.tex)を直したときだけ。figs/pdf/ を作り直す。そのあとでもう一度 latexmk
```

図は `figs/pdf/` の PDF を読み込む。ソースから直接組むには、`main.tex` の `\input{preamble}` の次の行に `\figpdffalse` と書く(組む時間は約4倍になる。Overleaf の無料プランの制限時間10秒を超えることがある)。

和文フォントが埋め込まれない環境(`kanji-config-updmap status` が noEmbed)では、最後に `dvipdfmx -f ptex-haranoaji.map -o main.pdf main.dvi` を実行する。

## この版(2026年11月30日)について

- 表1の秒/枚を、どの手法もネットワークを fp32 にした同じ条件で測り直した(前の版は BURST だけ fp16 で測っていた)。BURST と CFS は同じバッチの大きさで測った。CFS は提案どおり1回の順伝播を最後まで通した時間である。本文の変更は、表1と5.5節の計算量の数(0.67倍)だけである。
- 表 S5 の秒/枚も、どの手法もネットワークを fp16 にそろえた。S.4 の本文の時間の比較も、これに合わせて直した。
- 表1の右の列は、前の版(1130b)で、BURST との勝ち負けの組数(上/同/下)から1枚あたりの計算時間(秒/枚。5つの分布内の平均)に替えている。
- 補足資料 S.2 に、5つの分布内で、分布内の test 画像、転置した train 画像、分布外の画像の振幅をブロックごとに示す図(図 S2)を加えた。
- 補足資料に S.4(15〜16ページ)を加えた。解像度256×256の ImageNet-1K で、同じ拡散モデル(ADM)を用いる5つの先行手法(CFS の2つのヘッド、MSMA 型、DiffPath、GEPC)と各集合1000枚の同じ画像で比べた表(1枚あたりの計算時間を含む)と、振幅の図(図 S3)を載せている。
- 本文の4節(理論)は、図を2枚使って、定理と命題を導く途中の式を本文に書いている。
- 補足資料は7ページで、分布内データセットごとの構成と計算時間、ブロックごとの見分けやすさと振幅、全51組の AUROC と FPR95、解像度256×256の ImageNet-1K での比較を載せている。
- test 画像での組ごとの値のうち、8つの先行手法は保存してあった値、CFS と BURST は保存してある画像ごとのスコアから集計し直した値である(新しい評価はしていない)。
