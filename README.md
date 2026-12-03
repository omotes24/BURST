<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/burst-logo-dark.svg">
    <img src="assets/burst-logo.svg" alt="BURST" width="340">
  </picture>
</p>

<h3 align="center">Broken Symmetry as a Unit of Length<br>for Out-of-Distribution Detection with Diffusion Models</h3>

<p align="center">
  表 紘太朗<br>
  <sub>慶應義塾大学</sub>
</p>

<p align="center">
  <a href="paper/BURST_JA_1203.pdf"><b>原稿 PDF</b></a>&emsp;·&emsp;<a href="slides/BURST_JA_1130.pdf"><b>スライド</b></a>&emsp;·&emsp;<a href="paper/tex"><b>LaTeX ソース</b></a>&emsp;·&emsp;<a href="code/burst_score.py"><b>コード</b></a>&emsp;·&emsp;<a href="#引用"><b>引用</b></a>
</p>

<table align="center">
  <tr>
    <td align="center"><b>96.4%</b><br><sub>平均 AUROC</sub></td>
    <td align="center"><b>15.5%</b><br><sub>FPR95</sub></td>
    <td align="center"><b>1回</b><br><sub>途中で止める順伝播</sub></td>
    <td align="center"><b>0</b><br><sub>学習するパラメータ</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/fig1_teaser.png" width="100%" alt="転置1つが距離の単位になる">
</p>

## BURST とは

入力から train 画像までの最近傍の距離には、基準になる長さがありません。同じ距離が近いのか遠いのかは、特徴空間の場所によって変わります。BURST は、train 画像とその転置(縦と横の入れ替え)をノイズ除去器に通したときの記述子の距離 $`\tau`$ を「長さの単位」にして、入力までの距離 $`r`$ をそれで割ります。自然画像は縦と横を区別するので、転置した train 画像は「内容は分布内と同じで、分布内ではない画像」になります。

```math
s(x)=\sum_{g\in\lbrace f,z\rbrace}d_g\sum_{k=1}^{N}\frac{1/k}{H_N}\log\frac{\tau_g(i_k)}{r_g(x,i_k)}
```

$`\tau_g(i)=|g(x_i)-g(\mathbf{T}x_i)|`$ は train 画像 $`x_i`$ の転置距離、$`r_g(x,i)=|g(x)-g(x_i)|`$ は入力までの距離、$`i_k`$ は $`k`$ 番目に近い train 画像、$`H_N=1+\frac{1}{2}+\cdots+\frac{1}{N}`$、$`d_g`$ は記述子 $`g`$ の次元です。大きいほど分布内らしいスコアです。

<p align="center">
  <img src="assets/fig2_method.png" width="100%" alt="BURST の流れ">
</p>

- **2つの記述子**　$`f`$ は読み出しブロック U の出力のチャネルごとの平均と標準偏差、$`z`$ は打ち切りブロック X までの各ブロックの振幅です。
- **事前**　train 画像をそのままと転置の2通りで通し、1枚につき1つの数 $`\tau`$ だけを持ちます。
- **推論**　X で止める1回の順伝播と、距離の重みつき平均だけです。近傍数も選びません。入力は転置しません。

理想的なノイズ除去器では、転置した入力に対する応答のずれは、分布が転置で変わらないときに限って消えます(原稿の定理1と系1)。単位は、分布が破っている対称性から来ます。

## 結果

5つの分布内データセット(CIFAR‑10、SVHN、CelebA、ImageNet‑64、FashionMNIST)で、同じ拡散モデルを用いる10の先行手法と比べました。

| 手法 | CIFAR‑10 | SVHN | CelebA | ImageNet‑64 | FashionMNIST | 平均 | FPR95↓ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CFS | 73.8 | 91.0 | 99.4 | 65.0 | 97.1 | 85.2 | 45.8 |
| CFS(kNN ヘッド) | 85.2 | 93.2 | 99.9 | 61.7 | 99.8 | 88.0 | 37.6 |
| **BURST** | **95.5** | **99.3** | **100.0** | **87.3** | **99.9** | **96.4** | **15.5** |

<sub>手法を固定したあとに引いた確認用の画像(各集合500枚)で1回だけ評価した、自然画像の分布外集合の平均 AUROC(%)。ノイズの種3つの平均です。CFS は10の先行手法のうち最も強い手法で、残り8手法との比較(test 画像)は原稿の表1にあります。</sub>

- CFS の kNN ヘッドを8.4ポイント上回ります(95%信頼区間 7.7–9.1)。51組のうち38組で勝ち、13組で引き分け、負けは0組です。
- 単位を除くと93.6%に戻ります(差は2.8ポイント、2.5–3.2)。
- 推論の時間は、記述子の計算と探索を含めて、1回の順伝播の0.67倍です。

## 何が単位になるか

単位を作る変換を替えて調べました(開発用の画像での値です)。

- **最もよい単位になるのは、画素の格子の対称変換のうち、分布が破っているものです。** 転置、90度と270度の回転、反対角の転置の4つは同じ精度で、転置1つで足ります。
- **分布が保つ対称性(左右反転)と色の対称性は、単位になりません。** どちらも単位なしを下回ります。
- **90度の倍数でない回転は、転置に届きません。** 補間のぼけを除いて厳密に回しても、ImageNet‑64 で転置より6.6〜7.9ポイント低くなります。

<p align="center">
  <img src="assets/fig3_rot.png" width="62%" alt="回転の角度と AUROC">
</p>

<sub>回転の角度ごとの、その回転で単位を作ったときの AUROC(ImageNet‑64)。双線形補間、フーリエ補間、帯域を制限して内接円で切り抜く厳密な回転の3通りです。</sub>

## ほかのノイズ除去器

構成の規則を変えずに、ほかの7つのノイズ除去器に当てはめ、同じ画像で CFS と比べました。

| モデル | 分布内 | 分布外 | CFS | CFS(kNN) | 単位なし | BURST |
|:--|:--|:--|:-:|:-:|:-:|:-:|
| ADM(画素) | ImageNet‑1K 256 | near | 78.6 | 82.9 | 87.0 | **88.2** |
| | | far | 77.5 | 62.5 | 81.0 | **84.1** |
| | LSUN bedroom 256 | 6カテゴリ | 60.4 | 56.0 | 78.2 | **82.3** |
| | LSUN cat 256 | 6カテゴリ | 62.8 | **66.3** | 63.3 | 62.9 |
| | LSUN horse 256 | 6カテゴリ | 60.4 | 71.5 | 69.5 | **72.7** |
| EDM2‑XS(潜在) | ImageNet‑1K 512 | near | 65.4 | 64.1 | 67.3 | **71.4** |
| | | far | 73.4 | 68.0 | 83.5 | **91.4** |
| DiT‑XL/2(潜在) | ImageNet‑1K 256 | near | 63.0 | 60.2 | 68.2 | **69.4** |
| | | far | 70.6 | 62.1 | 76.7 | **85.9** |
| U‑ViT‑S/2(画素) | CIFAR‑10 32 | 9集合 | – | – | 78.3 | **85.1** |

<sub>AUROC(%)。near と far は OpenOOD v1.5 の区分、LSUN の分布外は同じ LSUN の別の6カテゴリです。単位なしは BURST から単位を除いたスコアです。</sub>

- 単位は、7つのうち6つで、単位を除いたスコアに上積みします(差の95%信頼区間が0より上)。
- CFS を当てた6つのうち4つ(ImageNet‑1K の3つと LSUN bedroom)で、CFS の2つのヘッドを上回ります。LSUN horse では kNN ヘッドと差がありません。
- 分布内と分布外で画像の出どころがそろう LSUN bedroom では、すべての画像を縮小しても、白黒にしても、順序は変わりません。

## 限界

- **SVHN**　尤度や生成の軌跡による方法が飽和に近く(DiffPath で99.8%)、BURST(98.9%)は及びません(test 画像)。
- **上下反転した分布内の画像**　回転と鏡像を当てる MLP を学習する構成(93.6%)に及びません(BURST は84.5%)。この構成には、51組のうち9組で勝ち、11組で負けます。
- **LSUN cat**　単位の上積みがなく、CFS の kNN ヘッドを3.4ポイント下回ります。読み出しブロックの規則が、転置をほとんど見分けないブロックを選びます。
- **SSB‑hard**　潜在空間の2つのモデルで61.3%と63.1%にとどまり、単位を除いたスコアを下回ります。
- **理論の範囲**　定理は理想的なノイズ除去器の出力についてのもので、学習したネットワークの記述子については、測って確かめたにとどまります。

## 使い方

```python
from burst_score import build_bank, burst   # code/burst_score.py

bank_f = build_bank(Gf, unit=True)   # Gf: [N, 2, D]  train 画像の f(そのまま、転置)
bank_z = build_bank(Gz)              # Gz: [N, 2, X]  train 画像の z(そのまま、転置)
s = burst(Qf, Qz, bank_f, bank_z)    # 大きいほど分布内らしい
```

$`f`$ は長さ1に正規化し、$`z`$ は正立の train 画像の平均と標準偏差で標準化してから渡します。記述子は、凍結したノイズ除去器を打ち切りブロックまで1回通して求めます(この部分はリポジトリに含みません)。

## 構成

```
paper/BURST_JA_1203.pdf    原稿(日本語。本文8ページ、参考文献、Appendix A–J。全27ページ)
paper/tex/                 原稿の LaTeX ソース(pLaTeX。数値と表は data/ の結果から gen/mk.py と gen/mk2.py で書き出す)
slides/BURST_JA_1130.pdf   発表スライド(日本語、本文10ページ)
code/burst_score.py        スコアの参照実装
assets/                    ロゴと図
```

## 引用

```bibtex
@misc{omote2026burst,
  title  = {{BURST}: Broken Symmetry as a Unit of Length for Out-of-Distribution Detection with Diffusion Models},
  author = {表, 紘太朗 and 尾崎, 慶次郎 and 中澤, 仁},
  year   = {2026},
  url    = {https://github.com/omotes24/BURST}
}
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/burst-mark-dark.svg">
    <img src="assets/burst-mark.svg" alt="" width="28">
  </picture>
</p>
