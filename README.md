# plamo-coreai

[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) (Preferred Networks) を Apple の Core AI (macOS 27 以上) で動かすためのコードです。

- `python/`: Hugging Face のモデルを Core AI のモデル (`.aimodel`) に変換するスクリプト
- `Sources/PlamoCoreAI/`: 変換したモデルを Swift から使うためのトークナイザーと翻訳の処理

モデルの重みは、このリポジトリには入っていません。

## 変換

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
hf download pfnet/plamo-3-translate-0.8b --local-dir plamo08
cd python
../.venv/bin/python convert.py ../plamo08                # int4 (既定)
../.venv/bin/python convert.py ../plamo08 --bits 8      # int8
../.venv/bin/python convert.py ../plamo08 --bits 16     # fp16
USE_OS_COREAI=1 ../.venv/bin/python translate.py ../plamo08 PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel --to en "ちょっと待つっす！"
```

`translate.py` に `USE_OS_COREAI=1` を付けないと、OS の Core AI ではなく開発用のインタープリターで動くので、とても遅くなります。既定では Neural Engine を優先します。`--compute gpu` で GPU を優先します。

### Neural Engine で動かすための形 (`python/convert.py`)

Core AI に変換できて、Neural Engine に載るように、モデルを固定長で書き直しています。重みの読み込みと RoPE の表は `python/static_plamo.py` を使います。

- 文脈の長さは 1024 トークンまでです。スライディング窓 (2048) より短いので、窓の処理は省いています。
- 16 層を 8 層ずつの区間に分けます。今の形なら 16 層を 1 つの関数にしても Neural Engine で動きますが、int4 で 1 文 170 ms から 200 ms に遅くなりました。
- 区間 n ごとに関数が 2 つあります。`prefill_<n>` は 64 トークンずつ読み込み、`decode_<n>` は 1 トークンずつ読み込みます。前の区間の出力 `hidden` を、次の区間に渡します。
  - 入力: 最初の区間は `input_ids` [1, T] int32、それ以外は `hidden` [1, T, 1536] fp16
  - `cos_full`・`sin_full`・`cos_local`・`sin_local` [1, 1, T, 128] fp16: 各トークンの位置の RoPE
  - `onehot` [1, 1, 1024, T] fp16: トークン t をキャッシュの位置 p に書くなら [p, t] が 1
  - `keep` [1, 1, 1024, 1] fp16: 今回書かない位置が 1
  - `mask` [1, 1, T, 1024 + T] fp16: 加算マスク。前半はキャッシュの位置、後半は今回のトークン
  - 最後の区間だけ `lastsel` [1, 1, T] fp16: logits を返すトークンが 1
  - 出力: 最後の区間は `logits` [1, 107520] fp16、それ以外は `hidden`
  - 状態: `k`・`v` [8, 1, 1, 1024, 128] fp16。キーは回転 (RoPE) を済ませた形で入れます。
- Neural Engine で正しく動かすために、次のようにしています。どれも macOS 27.2 と M5 で確かめました。
  - RoPE の表から行を取り出す処理と `keep` は、モデルの中で作らずに入力で受け取ります。モデルの中で作ると GPU に回されます。
  - アテンションは、16 ヘッドの問い合わせを 1 本の軸に並べて ([1, 1, 16T, 128])、1 本のキーと値に掛けます。「行列積 → softmax → 行列積」がそのまま並ぶと、MPSGraph がそれを注意 (SDPA) とみなしてまとめ、Neural Engine 向けの取り込みに失敗して (`Failed to import MPS module`)、関数ごと GPU に回されます。16 ヘッドそれぞれのキーと値を使う形や、ヘッドごとに分けた形がこれに当たります。softmax を exp や relu に変えると失敗しないので、この並びがまとめられる条件だと分かります。1 本を 16 ヘッドに広げた形 (キーと値の前に `broadcast_to` が入る) と、並べ替えた形 (問い合わせの前にヘッドを混ぜる `reshape` が入る) は、まとめられずに Neural Engine に載ります。ヘッドが 1 つでも、問い合わせが 64〜1024 行でも、間に何も入らなければまとめられて GPU に回りました。並べ替えた形のほうが、1 区間の 1 トークンで 6% 速いです (訳 1 文では 3% ほどで、測定のばらつきと同じくらい)。
  - アテンションは、過去の位置を書き込む前のキャッシュから、今回の位置を今回のキーから読みます。書き込んだあとのキャッシュを読むと、Neural Engine では書き込む前の値が見えて、訳が崩れます。
  - RMSNorm は fp16 のまま計算します。2 乗であふれないように、先に最大値で割ります。
  - int4 の出力層 (107520 × 1536) は、行を 4 つに分けて別々に量子化します。1 つのままだと GPU に回されて、毎回 fp16 に戻してから掛けていました。分けると Neural Engine に載り、1 区間の 1 トークンが 8.7 ms から 7.8 ms になります。int8 は分けると Neural Engine のコンパイルが失敗する (`Codegen Error: Failed to HandleANELayer`) ので、分けません。

### 量子化

線形層・埋め込み・出力層の重みを、行ごとに fp16 のスケールを 1 つ持つ int4 か int8 にします (`--bits 4` か `--bits 8`)。スケールは、行ごとに誤差がいちばん小さくなる切り詰め幅で決めます。読み込むときに fp16 へ戻します (`constexpr_blockwise_shift_scale`)。int4 の線形層は、入力の次元を 4 つに分けて別々の行列積にし、足し合わせます。こうすると、行ごとのスケールのまま、1 行 × (入力の次元 ÷ 4) 個ずつのブロックごとにスケールを持つのと同じになります。

Neural Engine で正しく動かすために、次のようにしています。
- ブロックごとのスケールは使いません。「出力 1 行 × 入力の一部」(1 × 16〜768) のブロックは、Neural Engine だと線形層 1 つでも値が合いません (GPU では合います)。出力 2 行以上のブロック (2 × 32 など) なら値は合いますが、GPU の処理が大きく増えて、1 トークンが 3 倍遅くなります。重みを [出力, グループ, 32] の 3 次元で持って戻す書き方でも値は合いますが、8 倍遅くなります。
- 量子化した線形層は、入力を 64 で割ってから掛けて、出力に 64 を掛け戻します。Neural Engine は、int8 の行列積を、変換のたびに誤ったり誤らなかったりします。層 0 の `down` だけを int8 にしたモデルで再現し、割らないとほとんど誤り、割ると 4 回中 1 回誤りました。
  - 同じ変換結果なら、キャッシュを消してコンパイルし直しても結果は変わりません。変換ごとに違うのは重みに付く名前 (`resource_<乱数>`) だけで、計算の形も重みの値も、ファイルの中の位置も同じでした。名前によって Neural Engine のコンパイラの結果が変わる不具合だと考えています。
  - 変換したプログラムをテキストにして、名前を決まった値に付け替えて読み直すと、同じ名前なら毎回同じ結果になりました。名前を変えて 8 回試すと 1 回だけ正しく、名前と結果の関係に分かりやすい規則は見つかりませんでした。変換したあとに Neural Engine と GPU の出力を比べ、違えば名前を付け替えてやり直せば避けられますが、今は組み込んでいません。
  - 全部を int8 にしたモデルは 7 回とも正しく動きましたが、誤る可能性は残ります。int4 (入力を 4 つに分けた形) は、同じ再現の形で 10 回変換し直して 10 回とも正しかったので、既定を int4 にしています。
- 4 ビットのパレット化も試しましたが、質が大きく落ちました。

### 試して見送ったもの

| 試したこと | 結果と原因 |
|---|---|
| `F.scaled_dot_product_attention` | 速い (1 トークン 7 ms) が、試した形 (KV を広げる・広げない・q を並べ替える) はどれも、Neural Engine 向けの取り込みに失敗して GPU に回された |
| ヘッドごとに分けたアテンション (Apple の ANE 向けの記事の方法) | ヘッドごとの「行列積 → softmax → 行列積」が注意としてまとめられ、Neural Engine 向けの取り込みに失敗して GPU に回される |
| `Conv2d` 1×1 と (B, C, 1, S) の並び (同じ記事の方法) | モデルの中で重みを 4 次元に変えると、Neural Engine のコンパイラが落ちる (`ZinMirLayerSplitterBase::CreateSplitLayer` で SIGSEGV)。重みを最初から 4 次元で持つと落ちないが、速さは変わらない (1 区間の 1 トークンが 11.1 ms と 11.1 ms) |
| 出力層を、fp16 に戻した重みを切り出して分ける | 遅くなる (21 ms)。別々に量子化して分ける形は速くなったので、int4 で使っている |
| 埋め込みを、量子化したまま行を取り出してから戻す | Neural Engine の実行が失敗する。今の形でも埋め込みにかかる時間は fp16 と変わらない |
| 文脈を 512 トークンにする | 1 区間の 1 トークンが 11 ms から 9 ms になるが、長い会話を訳せなくなるので見送り |

開発に使った Mac (M5、macOS 27.2) で、Neural Engine を優先して測った結果です。時間は英訳 10 文の平均と、131 トークンの長文 1 本です。

| 形式 | サイズ | 1 文 | 長文 | 訳 (英訳と韓国語訳 10 文ずつ、長文 1 本) |
|---|---|---|---|---|
| fp16 | 1.7 GB | 約 260 ms | 約 3.3 s | 基準。長文は PyTorch (fp32) と完全に一致 |
| int8 | 851 MB | 約 200 ms | 約 2.6 s | 英訳 10 文は fp16 と同じ。韓国語訳 3 文と長文は言い回しが少し違う。誤訳はない |
| int4 (既定) | 430 MB | 約 160 ms | 約 1.9 s | 英訳 5 文・韓国語訳 9 文と長文は言い回しが違う。誤訳はない |

時間は 3 回測った中央値です。同じモデルを GPU で動かすと、int8 は 1 文 150〜180 ms・長文 1.8〜2.0 s、int4 は 150〜190 ms・2.1〜2.4 s でした (GPU は測るたびのばらつきが大きい)。区間に分けず、32 個ずつのブロックごとにスケールを持つ int4 を GPU で動かしていた前の版は、1 文あたり約 90 ms でした。Neural Engine のほうが遅いですが、ゲームなどの描画に使う GPU を空けておけます。

## Swift

```swift
import PlamoCoreAI

let translator = try await PlamoTranslator(model: aimodelURL, vocabulary: tokenizerJSONL)
let en = try await translator.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
// "Wait a second! Senpai, that's my pudding!"
```

- Neural Engine を優先して読み込みます。区間の数は、モデルの関数の名前から決めます。
- 訳す先は `en`・`zh-hans`・`ko` などです。`context` に話し手などの情報を、`history` に直前の原文と訳文を渡せます。
- `PlamoTokenizer` は元のトークナイザー (`tokenization_plamo.py`) を Swift に移したものです。Unigram の Viterbi で分割します。

### テスト

`PLAMO_DIR` に次のファイルを置いて `swift test` を実行します。

- `tokenizer.jsonl` (元のモデルのもの)
- `golden.json`: `python golden.py <モデルのフォルダ>` で作ります。
- `PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel`: 無ければ、翻訳のテストは飛ばします。

```sh
PLAMO_DIR=/path/to/dir swift test
```

## 制限

- どの演算をどこで動かすかは Core AI が決めます。Neural Engine に載ったかどうかは、Instruments の Core AI テンプレートの `ane-hw-intervals` で確かめられます。開発中は、環境変数 `MPSGRAPH_PRINT_ANE_PLACEMENT_ANALYSIS=1` を付けて動かすと、GPU に回された演算の一覧が出ます (MPSGraph のデバッグ用の設定です。アプリには使わないでください)。
- 生成は毎回いちばん確率の高いトークンを選ぶ方式 (greedy) だけです。

## ライセンス

- PLaMo 3 Translate のモデルは [PLaMo Community License](https://huggingface.co/pfnet/plamo-3-translate-0.8b) で提供されています。変換したモデルを使う、または配布するときは、その条件に従ってください。条件には、商用利用の事前登録、「Built with PLaMo」の表示、派生モデルの名前に「PLaMo」を入れることが含まれます。
- 開発者は PLaMo の商用利用の登録を申請しています。このコードや変換したモデルを商用で使う人は、それぞれ登録が必要です。
- このリポジトリのコードのライセンスは未定です。
