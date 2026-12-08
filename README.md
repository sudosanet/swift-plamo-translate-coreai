# swift-plamo-translate-coreai

Translation for Apple platforms: an unofficial Swift port of
[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) (Preferred Networks) running on Core AI.
Translation runs on the Neural Engine. **Built with PLaMo.** [日本語](#日本語)

- Japanese, English, Chinese, Korean and more (`to: "en"`, `"zh-hans"`, `"ko"`, …)
- Pass the previous lines (`history`) and notes such as the speaker (`context`) for consistent dialogue
- About 160 ms per short sentence on an M5 Mac; a 430 MB model (int4)
- macOS 27, Swift 6

Not affiliated with or endorsed by Preferred Networks.

## Models

Download `PLaMo-3-Translate-0.8B-CoreAI-int4.zip` from [Releases](../../releases) and unzip it anywhere
(an app can download it on first launch or bundle it).

```sh
shasum -a 256 -c PLaMo-3-Translate-0.8B-CoreAI-int4.zip.sha256
unzip PLaMo-3-Translate-0.8B-CoreAI-int4.zip -d models
```

The first load specializes the model for the device (about 17 s on an M5); Core AI caches the result, later loads are
much faster.

## Usage

```swift
.package(url: "https://github.com/sudosanet/swift-plamo-translate-coreai.git", from: "0.1.0")
```

```swift
import PlamoTranslate

let translator = try await PlamoTranslator(modelDirectory: modelsURL)
let en = try await translator.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
// "Wait a second! Senpai, that's my pudding!"

// With the speaker and the previous lines
let line = try await translator.translate("勇者よ、よくぞ来た。", to: "en", context: "話し手: 王様",
                                          history: [.init(source: "ここは北の村です。", translation: "This is the northern village.")])
```

- The context is 1024 tokens; the oldest `history` lines are dropped when the prompt is too long.
- Decoding is greedy (the most likely token each step).
- `PlamoTokenizer` is a port of the original tokenizer; tests check it against the Python implementation.

Command line:

```sh
swift run -c release plamo-translate --models models --to en "ちょっと待つっす！"
```

## How it is built

`Tools/convert` rewrites the model with fixed shapes and converts it with coreai-torch: int4 weights, 16 layers in two
chunks with prefill (64 tokens) and decode (1 token) functions, and attention written so that MPSGraph keeps it on
the Neural Engine. [Tools/convert/README.md](Tools/convert/README.md) (Japanese) describes the Neural Engine issues
found and how they are avoided.

## License

Everything here, code and models, is under the **PLaMo Community License** ([LICENSE](LICENSE) Japanese,
[LICENSE.en](LICENSE.en) English), as it is derived from the PLaMo model, its model code and its tokenizer; see
[NOTICE](NOTICE).

- Non-commercial use is free. Commercial use needs prior registration with Preferred Networks
  ([form](https://forms.gle/mTL8tBLrMYXKNZD56)) and is limited to users whose revenue is 1 billion yen or less.
- If you ship an app with the model, read Article 4: show "Built with PLaMo", and either give users the license or
  use the end-user-only terms it describes.

---

## 日本語

[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) (Preferred Networks) を Core AI で動かす、
非公式の Swift 版です。翻訳は Neural Engine で動きます。**Built with PLaMo.**

- 日本語・英語・中国語・韓国語など (`to: "en"`・`"zh-hans"`・`"ko"` …)
- 直前の原文と訳文 (`history`) や話し手などの情報 (`context`) を渡すと、会話の訳がそろいます
- M5 の Mac で短い文 1 つが約 160 ms。モデルは 430 MB (int4)
- macOS 27、Swift 6

Preferred Networks とは関係がなく、公式のものではありません。

モデルは [Releases](../../releases) の zip を展開して、そのフォルダを `PlamoTranslator(modelDirectory:)` に渡します。
初回の読み込みは端末向けの最適化に約 17 秒かかりますが、結果は Core AI がキャッシュするので、2 回目からは速くなります。
使い方は上の Usage と同じです。文脈は 1024 トークンまでで、長すぎるときは古い `history` から捨てます。

ライセンスは、コードもモデルもすべて **PLaMo Community License** です ([LICENSE](LICENSE)・[NOTICE](NOTICE))。
商用で使うには、Preferred Networks への事前の登録が必要です (直近の売上が 10 億円以下の場合)。
モデルを組み込んだアプリを配るときは、第 4 条に従ってください (「Built with PLaMo」の表示、ライセンスの提供か
エンドユーザー限定提供の条件)。

## テスト

```sh
swift test                                   # トークナイザー (Fixtures)
PLAMO_MODELS=models swift test               # 翻訳も
```
