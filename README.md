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
USE_OS_COREAI=1 ../.venv/bin/python translate.py ../plamo08 PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel --to en "ちょっと待つっす！"
```

`translate.py` に `USE_OS_COREAI=1` を付けないと、OS の Core AI ではなく開発用のインタープリターで動くので、とても遅くなります。

### 元のモデルからの変更 (`python/static_plamo.py`)

Core AI に変換できるように、モデルを固定長で書き直しています。

- KV キャッシュは、モデルの状態 `k_cache`・`v_cache` (`[16, 1, 1, 1024, 128]` fp16) として持ちます。キーは回転 (RoPE) を済ませた形で入れます。
- 文脈の長さは 1024 トークンまでです。スライディング窓 (2048) より短いので、窓の処理は省いています。
- 関数は 2 つあります。`prefill` は 64 トークンずつ読み込み、`decode` は 1 トークンずつ読み込みます。
  - 入力: `input_ids` [1, T] int32、`positions` [T] int32、`mask` [1, 1, T, 1024] fp16 (0 か -inf の加算マスク)、`last` [1] int32 (logits を返す位置)
  - 出力: `logits` [1, 107520] fp16

### 量子化

線形層・埋め込み・出力層の重みを、32 個ずつのブロックごとに fp16 のスケールを持つ対称量子化にします。読み込むときに fp16 へ戻します (`constexpr_blockwise_shift_scale`)。

| 形式 | サイズ | 1 文の時間 (開発に使った Mac の GPU、英訳 10 文の平均) | 訳 |
|---|---|---|---|
| fp16 | 1.7 GB | 約 200 ms | 基準 |
| int8 | 904 MB | 約 120 ms | 10 文すべて fp16 と同じ |
| int4 (既定) | 480 MB | 約 90 ms | 言い回しが少し変わる。誤訳は増えていない |

## Swift

```swift
import PlamoCoreAI

let translator = try await PlamoTranslator(model: aimodelURL, vocabulary: tokenizerJSONL)
let en = try await translator.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
// "Wait a second! Senpai, that's my pudding!"
```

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

- 実行は GPU です。Neural Engine を優先するように指定しても、今の変換では GPU に割り当てられます。
- 生成は毎回いちばん確率の高いトークンを選ぶ方式 (greedy) だけです。

## ライセンス

- PLaMo 3 Translate のモデルは [PLaMo Community License](https://huggingface.co/pfnet/plamo-3-translate-0.8b) で提供されています。変換したモデルを使う、または配布するときは、その条件に従ってください。条件には、商用利用の事前登録、「Built with PLaMo」の表示、派生モデルの名前に「PLaMo」を入れることが含まれます。
- このリポジトリのコードのライセンスは未定です。
