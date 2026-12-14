<p align="center"><img src="docs/logo.png" alt="BananaSeg" width="480"></p>

[English](README.md) | 日本語

# BananaSeg

*この日本語版は英語版 [README.md](README.md) の翻訳です。内容が食い違う場合は英語版が正です。*

**BananaSeg**（`napari-bananaseg`）は、顕微鏡画像のオルガネラなどの構造を、**学習なしで**セグメンテーションするツールです。
塗りたいもの（「mitochondria, endoplasmic reticulum」など）と、試料を説明する1文を入力します。
チャットモデル（`gemini-4-neon`）が指示文を書き、画像生成モデル（`gemini-nano-banana-3`）が
構造ごとに別の色で画像を塗り直します。BananaSeg はその色を napari の Labels レイヤーに戻します。

- アノテーション、学習、手元の GPU はいりません
- [napari](https://napari.org)（2D、3D、nD）とコマンドラインの両方で使えます
- すべてのリクエスト（入力、プロンプト、生の出力）を保存するので、結果を一つずつ確かめられます
- [Sakano, Hirabayashi & Kawai (2026)](https://doi.org/10.64898/2026.12.15.774033) の論文の手法です。すべての図のコードは [`paper/`](paper/README.md) にあります

![EM スライスと BananaSeg のラベル](docs/example_hela.jpg)

*左：HeLa 細胞の FIB-SEM スライス（OpenOrganelle jrc_hela-2、CC BY 4.0）。右：学習なしの自動モードによる BananaSeg のラベル。ミトコンドリア（緑）、核膜を含む ER（マゼンタ）、核（青）。*

## インストール

システムの Python ではなく、専用の環境にインストールしてください。conda（または mamba）の場合：

```bash
conda create -n bananaseg -c conda-forge python=3.11 napari pyqt
conda activate bananaseg
pip install napari-bananaseg
napari
```

[uv](https://docs.astral.sh/uv/) の場合：

```bash
uv venv --python 3.11 bananaseg-env
source bananaseg-env/bin/activate          # Windows: bananaseg-env\Scripts\activate
uv pip install "napari[pyqt6]" napari-bananaseg
napari
```

napari はパッケージの依存に含まれていないので、コマンドラインツール（`bananaseg`）だけなら
napari なしでインストールできます。その場合は上のコマンドから `napari` を外してください。

開発用（テストを含む）：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[testing]"   # napari[pyqt6] も入ります
.venv/bin/napari -w napari-bananaseg
```

`Plugins → BananaSeg` から開きます。

### APIキー

[Google AI Studio](https://aistudio.google.com/apikey) で取得したキーを、パネル上部の **Gemini API key** 欄に貼り付けて、
**Save & test** を押します。「Remember in Keychain」にチェックがあると、キーはシステムのキーチェーン
（macOS のキーチェーン、Windows の資格情報マネージャー、Linux の Secret Service。`keyring` を使い、普通のファイルには保存しません）に保存され、
次に napari を起動したときに自動で読み込まれます。**Test** は、画像を生成せずにキーとモデルへのアクセスを確かめます（画像の費用はかかりません）。
**Forget** でキーチェーンから削除します。環境変数 `GEMINI_API_KEY` でも動きます
（コマンドラインツールは環境変数を、パネルはキーチェーンを先に見ます）。
Gemini for business / Vertex を使う場合は、「Project」に GCP プロジェクトを入れます（または `BANANA_GCP_PROJECT` を設定します）。

### 画像は Google に送られます

セグメンテーションするスライスは、すべて Gemini API（Google）にアップロードされます。使う前に、
そのデータを外部のサービスに送ってよいか（未発表のデータ、患者のデータ、共同研究者との取り決めなど）を確かめてください。
また、入力が学習に使われるかどうかについて、ご自分のアカウントの種類に合った Google の規約を確かめてください。

### 費用

論文での実行（auto モード、2D の EM 画像1枚、thinking high）では、1枚あたり約 US$0.27 でした
（Gemini のチャットモデルと画像モデルの合計、2026年12月の価格）。価格は変わります。`report.json` には
すべての呼び出しのトークン数が記録されるので、費用を計算し直せます。

## クイックスタート

napari の場合：

![HeLa の FIB-SEM ボリューム用の設定を入れた、Segment を押す前の napari の BananaSeg パネル](docs/napari_hela.png)

1. 画像を開いて、`Plugins → BananaSeg` を起動します。
2. Gemini API キーを貼り付けて、**Save & test** を押します（[APIキー](#apiキー) を参照）。
3. **Segment** に対象を入力します。例：`mitochondria, endoplasmic reticulum`
4. **Context** に、試料の説明を1〜2文で入力します（[試料の説明の書き方](paper/README.md#writing-the-sample-description)、英語）。
5. **Mode** は `auto` のままで、**Segment** を押します。

コマンドラインの場合：

```bash
export GEMINI_API_KEY=...
bananaseg em.png --target "mitochondria, endoplasmic reticulum" \
    --context "Scanning electron micrograph of a cultured cell, 5 nm/pixel, membranes appear dark." \
    --out results/
```

ラベルは `results/em/labels.tif` に保存されます（`--target` の順に 1、2、…、背景は 0）。

## しくみ

Nano Banana 3 は画像を*生成する*モデルです。その API には、セグメンテーションの結果を返すモードがありません
（`mask` の入力は、編集する範囲を指定するためのものです）。そこで、このプラグインは次のことをします。

1. レイヤーのコントラストの範囲を使って、スライスを 8 ビットの RGB にします。
2. 長い辺を 2048 px 以下に縮め、対応している縦横比のうち一番近いものになるよう**黒で余白を足します**。引き伸ばしはしません。
3. Points と Boxes を、画像の上に**マゼンタの印**として描きます（視覚的なプロンプト）。
4. 下のモードのどれかで、可逆圧縮の PNG を出力するよう依頼し、色をラベルに戻します。
5. 余白を取り除き、元の大きさに戻し、小さな穴を埋め（すべての穴を埋めることもできます）、小さな物体を消します。

### 1回の実行の流れ

```mermaid
flowchart LR
    IN["画像、<br/>対象、<br/>Context"] --> MODE{"Mode"}
    MODE -->|auto| NEON["Gemini 4 Neon が<br/>似た構造を見つけ、<br/>プロンプトを書く"]
    MODE -->|ほかのモード| CP{"Custom<br/>prompt?"}
    NEON -.->|任意| EDIT["Neon の<br/>プロンプトを直す"]
    CP -->|なし| TMPL["組み込みの<br/>プロンプト"]
    CP -->|あり| CUSTOM["自分の<br/>プロンプト"]
    NEON --> NB
    EDIT -.-> NB
    TMPL --> NB
    CUSTOM --> NB
    NB["Nano Banana 3 が<br/>すべてのスライスを<br/>塗り直す"] --> OUT["色 → ラベル<br/>後処理、3D の多数決"]

    classDef gemini fill:#e3ecfa,stroke:#4a6fa5,color:#1a2a40
    classDef banana fill:#fff1b8,stroke:#c9a227,color:#3a3000
    classDef you fill:#e6f4e6,stroke:#5a9a5a,color:#173317
    classDef plain fill:#f4f4f4,stroke:#999,color:#222
    class NEON gemini
    class NB banana
    class EDIT,CUSTOM you
    class IN,MODE,CP,TMPL,OUT plain
```

プロンプトは1回の実行につき1度だけ決まり、すべてのスライスに使われます。送ったプロンプトは
すべて結果と一緒に保存されます（[ログ](#ログ) を参照）。

**auto モード**では、Segment を押すと3つの手順（helper、プロンプト、塗り）が一度に進み、
プロンプトも自分で書きます。そのプロンプトは、パネルのプロンプト欄に読み取り専用で表示されます。
塗る前に確かめたいときは、先に **Ask Gemini (Neon) to write it** を押します。そのあと Segment を押すと、
同じプロンプトと同じ helper が使われます。

塗る前に Neon のプロンプトを直したいときは、**Edit Neon's prompt before painting** にチェックを入れて、
**Ask Gemini (Neon) to write it** を押します。パネルに、各クラス（対象と helper）の色が表示されます。
例：*#00FF00 mitochondria (target) · #FF0000 vesicle (helper)*。プロンプトを直し、色はすべて残したまま、
Segment を押します。同じ helper が使われます。色が1つでも消えていると、BananaSeg は実行しません。
コマンドラインの場合：

```bash
bananaseg em.tif --target "mitochondria" --plan-only --out plan       # plan/em/prompt.txt と helpers.txt を書き出す
# plan/em/prompt.txt を直してから
bananaseg em.tif --target "mitochondria" --helpers "$(cat plan/em/helpers.txt)" \
    --prompt-file plan/em/prompt.txt --out results
```

**Custom prompt**（auto 以外のモード。コマンドラインでは `--prompt-file`）は、組み込みのプロンプトの代わりに送られます。
**Load built-in prompt** で、たたき台を入れられます。文の中では、

- `{target}` は Segment の欄に、`{context}` は Context の欄に置き換わります
- `{classes}` は各クラスの色に置き換わります。例：*every mitochondria in solid green
  (#00FF00); every endoplasmic reticulum in solid red (#FF0000); the other pixels will be solid black*。
  入るのはクラスの名前と色だけです。各クラスの説明は、そのまわりに自分の文で書いてください。

出力は、プロンプトの中身ではなくモードに従って読み取ります。binary では白、overlay では緑、
classes と auto では Segment の欄の順（そのあとに helper）の色です。そのため、classes と auto では、
プロンプトに `{classes}` を入れるか、すべてのクラスの色を書く必要があります。そうでないと BananaSeg は実行しません。

### モード

| モード | モデルへの依頼 | 出力 |
|---|---|---|
| **auto**（既定） | Gemini 4 Neon が画像を見て、似た構造を最大4つ *helper クラス*として選び、複数クラスのプロンプトを書く。Nano Banana 3 が、黒の上に各クラスを別の単色で塗る | 対象のクラスだけ。helper は別のレイヤーとしても出せる |
| classes | コンマ区切りで並べたクラスを、黒の上にそれぞれ別の色で | クラスごとに1つのラベル |
| overlay | 元の画像はそのままで、対象を明るい緑で塗る | 2値 |
| binary | 対象を白、それ以外を黒 | 2値（連結成分ごとに分けることもできる） |
| instances | 黒の上に、物体ごとに別の色で | インスタンスのラベル |
| cutout | 対象を残し、背景を透明に | 2値 |

auto を使う理由：1つのクラスだけ（黒の上に白）を頼むと、モデルは*似た構造の輪郭*を対象として塗りがちです
（例：ミトコンドリアの膜を ER として塗る）。似た構造にも別の色を割り当てると、これがなくなります（論文を参照）。

### コマンドライン / スクリプト（napari は不要）

```bash
export GEMINI_API_KEY=...
bananaseg em.png --target "endoplasmic reticulum" --thinking high --out results/
bananaseg stack.tif --target mitochondria --slices all --stride 4      # 3D
bananaseg em.tif --target "mitochondria, endoplasmic reticulum" --context "cultured neurons, SEM" \
    --stretch 1,99.8 --max-helpers 4 --exclude-helpers vesicle,ribosome --strict
bananaseg stack.tif --target "mitochondria, endoplasmic reticulum" --slices all --vote3d mitochondria
```

論文で使ったオプション：

| オプション | 意味 |
|---|---|
| `--mode auto`（既定） | チャットモデルが helper クラスを選び、プロンプトを書く |
| `--thinking high`（既定） | 画像モデルの推論の度合い |
| `--stretch LO,HI` | 送る前に、各スライスを 0 以外の画素のこのパーセンタイルの範囲に引き伸ばす（コントラストの低い 8 ビットの EM 用） |
| `--max-helpers N` | チャットモデルが挙げてよい helper クラスの最大数（既定 4）。対象と helper の合計は最大 7 色 |
| `--helpers A,B` / `--exclude-helpers A,B` | helper クラスを自分で指定する / 挙げられた helper のうち、名前にこれらの語を含むものを外す |
| `--strict` | チャットモデルが失敗したとき、代わりのもの（組み込みのプロンプト、一般的な helper、別のチャットモデル）を使わずに失敗にする |
| `--vote3d A,B` | 3D：形の決まったクラスについて、スライスをまたいで物体ごとに多数決をとる（「既知の動作」を参照） |
| `--chat-model` | チャットモデル（既定は `gemini-4-neon`。`--strict` なしで、キーがこのモデルを使えない場合は、使える最新の Flash モデルを使う） |

複数の画像を処理するとき、失敗した画像は報告され、実行は続きます。いずれかの画像やスライスが失敗した場合、
終了コードは 1 になります。

画像ごとに、`labels.tif`、`helpers.tif`（auto）、`prompt.txt`、`report.json`、そしてすべてのリクエスト
（入力、実際のプロンプト、パラメータ、生の出力）を入れた `requests/` フォルダができます。

### 3D / nD

- **スライスの軸**には、先頭のどの軸でも選べます。ほかの先頭の軸（T や C など）は、ビューアの今の位置に固定されます。
- `Current slice`、`All slices`、`Slice range` から選べます。
- **Every N-th slice**：N 枚ごとのスライスだけをモデルに送り、間のスライスは**符号付き距離（形）の補間**で埋めます。費用は 1/N になります。
- **Link object ids through slices**：隣り合うスライスの間でラベルを IoU で対応させ、同じ物体が z 方向で同じラベル ID を保つようにします。
- 並列リクエスト、429/5xx のときの再試行、メモリ上のキャッシュ（同じスライスを同じプロンプトで実行し直すと無料）があります。
- 失敗したスライスは、両隣のスライスから補間され、失敗したことが報告されます。
- 20 を超えるリクエストを送る前に、確認を求めます。

### ログ

パネルは、すべてのリクエスト（入力画像、実際のプロンプト、パラメータ、生の出力）を、既定で
`~/BananaSeg_logs/<session>/` に保存します。止めるには、Model / API の「Save every request」のチェックを外します。
コマンドラインツールは、同じものを各結果の `requests/` フォルダに書き出します。

### 既知の動作

- **3D の多数決**：多数決に入るのは、指定したクラス（例：ミトコンドリアとリソソーム）と helper クラスだけです。
  それらの画素を 3D でつながった成分にまとめ、各成分を多数派のクラスにします。そのため、大きな helper の領域に
  接している小さな対象の物体は、消えることがあります。ほかのクラスの画素や、塗られていない画素は変わりません。
  そのため、あるスライスでミトコンドリアが ER として塗られたり、塗られなかったりしても、多数決では直りません。
- **後処理**：クラスの中の 64 px までの穴は、そのクラスで埋めます。穴の中に別のクラスがあっても埋めます。
  「Fill holes」にチェックを入れると、囲まれた領域はすべて埋めます。
- **Points と Boxes** を使うのは、組み込みのプロンプトだけです。auto モードと Custom prompt では、
  画像の上には描かれますが、プロンプトでは触れません。
- モデルが頼んだのと違う縦横比で返した場合、出力は大きさを合わせて変形されます。

## 論文の設定を使う

論文で使ったコマンドと試料の説明（2D の電子顕微鏡画像、細胞の FIB-SEM ボリューム、組織の FIB-SEM ボリューム）、
それに対応する napari の設定、試料の説明の書き方は、[`paper/README.md`](paper/README.md#segment-your-images-with-the-papers-settings)（英語）にあります。

## 開発

```bash
xvfb-run -a .venv/bin/python -m pytest tests   # 本物の API を使わずオフラインで実行（Linux ではパネルのテストに xvfb が必要）
NAPARI_BANANA_MOCK=1 .venv/bin/napari # モックのバックエンド（しきい値処理）で画面を確かめる
```

注意：macOS では `QT_QPA_PLATFORM=offscreen` にすると napari のビューアがセグメンテーション違反で落ちるので、パネルのテストは通常のプラットフォームで実行してください。

## 引用

BananaSeg を使った場合は、次を引用してください：T. Sakano, Y. Hirabayashi & H. Kawai, "BananaSeg: training-free
organelle segmentation in electron microscopy with a generative image model", bioRxiv (2026), https://doi.org/10.64898/2026.12.15.774033。
`CITATION.cff` も参照してください。

## 限界と注意点

- ほかの自動セグメンテーションと同じく、ラベルには間違いが含まれることがあります。確認して、napari の Labels の編集ツールで直してください。
- スライスごとの処理なので、3D の文脈は見ていません。リンクと補間の手順で、スライス間のつながりを補っています。

---

BananaSeg は独立したプロジェクトです。Google とは提携しておらず、Google の後援や承認を受けたものでもありません。
「Gemini」と「Nano Banana」は Google LLC の商標です。
