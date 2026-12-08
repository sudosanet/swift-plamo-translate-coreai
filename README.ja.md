# swift-plamo-translate-coreai

[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) (Preferred Networks) を Core AI で動かす、
Apple プラットフォーム向けの非公式の Swift 版です。翻訳は Neural Engine で動きます。**Built with PLaMo.** [English](README.md)

- 日本語・英語・中国語・韓国語など (`to: "en"`・`"zh-hans"`・`"ko"` …)
- 直前の原文と訳文 (`history`) や話し手などの情報 (`context`) を渡すと、会話の訳がそろいます
- M5 の Mac で短い文 1 つが約 160 ms。モデルは 430 MB (int4)
- macOS 27・iOS 27、Swift 6

Preferred Networks とは関係がなく、公式のものではありません。

## モデル

アプリなら、初回の起動でモデルを落とせます。

```swift
try await PlamoTranslator.download(to: modelsURL) { fraction in print(fraction) }
```

このライブラリの版に合うリリースのファイル (430 MB) を落とし、SHA-256 を確かめます。落とし終えたファイルは残すので、
途中で止まっても続きから落とせます。手で落とすなら、[Releases](../../releases) の
`PLaMo-3-Translate-0.8B-CoreAI-int4.zip` を展開します。

```sh
shasum -a 256 -c PLaMo-3-Translate-0.8B-CoreAI-int4.zip.sha256
unzip PLaMo-3-Translate-0.8B-CoreAI-int4.zip -d models
```

初回の読み込みは端末向けの最適化に約 17 秒 (M5) かかります。結果は Core AI がキャッシュするので、2 回目からはずっと速くなります。

## 使い方

```swift
.package(url: "https://github.com/sudosanet/swift-plamo-translate-coreai.git", from: "0.2.0")
```

```swift
import PlamoTranslate

let translator = try await PlamoTranslator(modelDirectory: modelsURL)
let en = try await translator.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
// en.text == "Wait a second! Senpai, that's my pudding!"、en.finishReason == .stop

// 訳しながら返す。ループを抜けるか Task を cancel すると、生成も止まる
for try await partial in translator.stream("勇者よ、よくぞ来た。", to: "en") {
    label.text = partial.text
}

// モデルカードにある指定
let options = PlamoTranslator.Options(
    source: "ja",                              // nil (既定) ならモデルが判断する
    context: "話し手: 王様",                    // 話し手や場面など
    glossary: [.init("オーナー", "assignee")],   // 用語の訳を決める
    history: [.init(source: "ここは北の村です。", translation: "This is the northern village.")])
let line = try await translator.translate("オーナーに会いに来たのか。", to: "en", options: options)
let polite = try await translator.translate("This system is convenient.", to: "ja", options: .init(form: .polite))

// 会話: 訳した文が次の文の history になり、新しい文の分だけ読む
let scene = translator.session(to: "en", options: .init(context: "話し手: 王様"))
for line in ["勇者よ、よくぞ来た。", "この国は魔王に脅かされておる。"] {
    print(try await scene.translate(line).text)
}
```

- `PlamoTranslator.supportedLanguages` に 53 言語のコードがあります (`ja`・`en`・`zh-hans`・`zh-hant`・`ko` …)。
- 文脈は 1024 トークンまでです。プロンプトと出力の見込みが収まらないときは、古い `history` を半分ずつ捨てます。
  `maxTokens` を指定しなければ、出力は残りの文脈をすべて使えます。
- `finishReason` で止まった理由が分かります。`.stop` (訳の終わり)、`.length` (上限)、`.repetition` (同じ語句の繰り返し)。
- 要求は 1 つずつ順に動きます。直前のプロンプトの KV キャッシュを残し、変わったところだけを読むので、`Session` の
  2 文目からは新しい文の分だけを読みます。
- 生成は、毎回いちばん確率の高いトークンを選ぶ方式 (greedy) です。
- `PlamoTokenizer` は元のトークナイザーを移したものです。テストで Python 版と比べています。
- macOS 27 と iOS 27 (iOS はビルドだけ確かめました。実機は未確認です)。

テスト:

```sh
swift test                                        # プロンプト、トークナイザー、生成の補助
PLAMO_MODELS=models swift test                    # 翻訳も
PLAMO_RELEASE_URL=http://127.0.0.1:8000/ swift test  # ダウンロード (manifest.json とファイルを置いたサーバーから)
```

コマンドライン:

```sh
swift run -c release plamo-translate --models models --to en --stream "ちょっと待つっす！"
swift run -c release plamo-translate --models models --to en --glossary "オーナー=assignee" "オーナーです。"
```

## 作り方

`Tools/convert` で、モデルを固定長の形に書き直して coreai-torch で変換します。重みは int4 で、16 層を 2 つの区間に分け、
区間ごとに prefill (64 トークン) と decode (1 トークン) の関数を持たせます。アテンションは、MPSGraph が Neural Engine に
載せたままにする書き方にしています。見つかった Neural Engine の不具合と避け方は
[Tools/convert/README.ja.md](Tools/convert/README.ja.md) にまとめています。

## ライセンス

コードもモデルも、すべて **PLaMo Community License** です ([LICENSE](LICENSE) 日本語、[LICENSE.en](LICENSE.en) 英語)。
PLaMo のモデル、モデルコード、トークナイザーから派生しているためです。詳しくは [NOTICE](NOTICE) を見てください。

- 商用でない利用は無料です。商用で使うには、Preferred Networks への事前の登録 ([フォーム](https://forms.gle/mTL8tBLrMYXKNZD56)) が必要で、
  直近の売上が 10 億円以下の場合に限られます。
- モデルを組み込んだアプリを配るときは、第 4 条を読んでください。「Built with PLaMo」を表示し、利用者にライセンスを渡すか、
  第 4 条に書かれたエンドユーザー限定提供の条件に従います。
