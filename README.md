# swift-plamo-translate-coreai

Translation for Apple platforms: an unofficial Swift port of
[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) (Preferred Networks) running on Core AI.
Translation runs on the Neural Engine. **Built with PLaMo.** [日本語](README.ja.md)

- Japanese, English, Chinese, Korean and more (`to: "en"`, `"zh-hans"`, `"ko"`, …)
- Pass the previous lines (`history`) and notes such as the speaker (`context`) for consistent dialogue
- About 160 ms per short sentence on an M5 Mac; a 430 MB model (int4)
- macOS 27 and iOS 27, Swift 6

Not affiliated with or endorsed by Preferred Networks.

## Models

An app can download the model on first launch:

```swift
try await PlamoTranslator.download(to: modelsURL) { fraction in print(fraction) }
```

It fetches the files of the release this version of the library is built for (430 MB), checks their SHA-256, and keeps
files already downloaded, so an interrupted download continues. Or download `PLaMo-3-Translate-0.8B-CoreAI-int4.zip`
from [Releases](../../releases) and unzip it:

```sh
shasum -a 256 -c PLaMo-3-Translate-0.8B-CoreAI-int4.zip.sha256
unzip PLaMo-3-Translate-0.8B-CoreAI-int4.zip -d models
```

The first load specializes the model for the device (about 17 s on an M5); Core AI caches the result, later loads are
much faster.

## Usage

```swift
.package(url: "https://github.com/sudosanet/swift-plamo-translate-coreai.git", from: "0.2.0")
```

```swift
import PlamoTranslate

let translator = try await PlamoTranslator(modelDirectory: modelsURL)
let en = try await translator.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
// en.text == "Wait a second! Senpai, that's my pudding!", en.finishReason == .stop

// As it is generated; leaving the loop or cancelling the task stops the generation
for try await partial in translator.stream("勇者よ、よくぞ来た。", to: "en") {
    label.text = partial.text
}

// Options from the model card
let options = PlamoTranslator.Options(
    source: "ja",                              // nil (the default) lets the model tell
    context: "話し手: 王様",                    // the speaker, the situation, …
    glossary: [.init("オーナー", "assignee")],   // fixed translations of terms
    history: [.init(source: "ここは北の村です。", translation: "This is the northern village.")])
let line = try await translator.translate("オーナーに会いに来たのか。", to: "en", options: options)
let polite = try await translator.translate("This system is convenient.", to: "ja", options: .init(form: .polite))

// A conversation: each line becomes history for the next, and only the new line is read
let scene = translator.session(to: "en", options: .init(context: "話し手: 王様"))
for line in ["勇者よ、よくぞ来た。", "この国は魔王に脅かされておる。"] {
    print(try await scene.translate(line).text)
}
```

- `PlamoTranslator.supportedLanguages` lists the 53 language codes (`ja`, `en`, `zh-hans`, `zh-hant`, `ko`, …).
- The context is 1024 tokens. The oldest half of `history` is dropped when the prompt and the expected output do not
  fit. Without `maxTokens` the output may use the rest of the context.
- `finishReason` tells why generation stopped: `.stop` (the end of the translation), `.length` (the limit), or
  `.repetition` (the output started looping).
- Requests run one at a time. The translator keeps the KV cache of the last prompt and reads only what changed, so
  the lines of a `Session` after the first read only themselves.
- Decoding is greedy (the most likely token each step).
- `PlamoTokenizer` is a port of the original tokenizer; tests check it against the Python implementation.
- macOS 27 and iOS 27 (iOS builds; not yet tested on a device).

Tests:

```sh
swift test                                        # prompts, tokenizer and generation helpers
PLAMO_MODELS=models swift test                    # translation too
PLAMO_RELEASE_URL=http://127.0.0.1:8000/ swift test  # download, from a server with manifest.json and the assets
```

Command line:

```sh
swift run -c release plamo-translate --models models --to en --stream "ちょっと待つっす！"
swift run -c release plamo-translate --models models --to en --glossary "オーナー=assignee" "オーナーです。"
```

## How it is built

`Tools/convert` rewrites the model with fixed shapes and converts it with coreai-torch: int4 weights, 16 layers in two
chunks with prefill (64 tokens) and decode (1 token) functions, and attention written so that MPSGraph keeps it on
the Neural Engine. [Tools/convert/README.md](Tools/convert/README.md) describes the Neural Engine issues
found and how they are avoided.

## License

Everything here, code and models, is under the **PLaMo Community License** ([LICENSE](LICENSE) Japanese,
[LICENSE.en](LICENSE.en) English), as it is derived from the PLaMo model, its model code and its tokenizer; see
[NOTICE](NOTICE).

- Non-commercial use is free. Commercial use needs prior registration with Preferred Networks
  ([form](https://forms.gle/mTL8tBLrMYXKNZD56)) and is limited to users whose revenue is 1 billion yen or less.
- If you ship an app with the model, read Article 4: show "Built with PLaMo", and either give users the license or
  use the end-user-only terms it describes.
