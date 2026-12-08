import Testing
@testable import PlamoTranslate

/// The PFML3 examples of the model card.
struct PromptTests {
    typealias T = PlamoTranslator

    @Test func glossary() {
        let o = T.Options(glossary: [.init("管理画面", "dashboard"), .init("プロジェクト", "project")])
        #expect(T.prompt("プロジェクトの管理画面を開いてください。", to: "en", options: o) ==
            "<|plamo:tag|>dataset<|plamo:msg|>translation"
            + "<|plamo:tag|>glossary"
            + "<|plamo:index|>管理画面<|plamo:item|>dashboard"
            + "<|plamo:index|>プロジェクト<|plamo:item|>project"
            + "<|plamo:tag|>input<|plamo:msg|>プロジェクトの管理画面を開いてください。"
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
    }

    @Test func context() {
        #expect(T.prompt("かみを切りました。", to: "en", options: .init(context: "工作で折り紙を作っています。")) ==
            "<|plamo:tag|>dataset<|plamo:msg|>translation"
            + "<|plamo:tag|>context<|plamo:msg|>工作で折り紙を作っています。"
            + "<|plamo:tag|>input<|plamo:msg|>かみを切りました。"
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
    }

    @Test func form() {
        #expect(T.prompt("This system is convenient.", to: "ja", options: .init(form: .plain)) ==
            "<|plamo:tag|>dataset<|plamo:msg|>translation"
            + "<|plamo:tag|>input<|plamo:msg|>This system is convenient."
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja"
            + "<|plamo:key|>form<|plamo:val|>plain<|plamo:msg|>")
    }

    @Test func everything() {
        let o = T.Options(source: "ja", context: "プロジェクト管理ツールのヘルプページです。",
                          glossary: [.init("オーナー", "assignee")],
                          history: [.init(source: "プロジェクトの管理画面を開きます。", translation: "Open the project dashboard."),
                                    .init(source: "進行中のタスクがすべて表示されます。", translation: "It lists all active tasks.")])
        #expect(T.prompt("オーナーでフィルタリングすることもできます。", to: "en", options: o) ==
            "<|plamo:tag|>dataset<|plamo:msg|>translation"
            + "<|plamo:tag|>context<|plamo:msg|>プロジェクト管理ツールのヘルプページです。"
            + "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>プロジェクトの管理画面を開きます。"
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Open the project dashboard."
            + "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>進行中のタスクがすべて表示されます。"
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>It lists all active tasks."
            + "<|plamo:tag|>glossary<|plamo:index|>オーナー<|plamo:item|>assignee"
            + "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>オーナーでフィルタリングすることもできます。"
            + "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
    }

    @Test func validation() throws {
        #expect(T.supportedLanguages.count == 53)
        try T.validate("zh-hant", .init(source: "ja"))
        try T.validate("ja", .init(form: .polite))
        #expect(throws: PlamoError.self) { try T.validate("xx", .init()) }
        #expect(throws: PlamoError.self) { try T.validate("en", .init(source: "jp")) }
        #expect(throws: PlamoError.self) { try T.validate("en", .init(form: .plain)) }
        #expect(throws: PlamoError.self) { try T.validate("en", .init(maxTokens: 0)) }
    }
}

struct GenerationTests {
    typealias T = PlamoTranslator

    @Test func repetition() {
        #expect(T.repeats(Array(repeating: 5, count: 32)))
        #expect(!T.repeats(Array(repeating: 5, count: 31)))
        #expect(T.repeats([1, 2, 3] + Array(repeating: [7, 8, 9], count: 8).flatMap { $0 }))     // 24 tokens
        #expect(!T.repeats(Array(repeating: [7, 8, 9], count: 7).flatMap { $0 }))                 // 21 tokens
        #expect(T.repeats(Array(repeating: Array(10..<26), count: 4).flatMap { $0 }))           // 16 × 4
        #expect(!T.repeats(Array(1...100)))
    }

    /// True if the check stops generation at some token (it runs after every generated token).
    static func stops(_ ids: [Int32]) -> Bool {
        (1...ids.count).contains { T.repeats(Array(ids.prefix($0))) }
    }

    @Test func repetitionOfRealText() throws {
        let tok = try PlamoTokenizer(vocabulary: TokenizerTests.fixtures.appending(path: "tokenizer.jsonl"))
        for s in ["ああああああああああ、うわーーーーーーーーーー！！！！！", "ドンドンドンドンドンドン！", "Ha ha ha ha ha ha ha ha!",
                  "はぁ……はぁ……はぁ……はぁ……", "Wait a second! Senpai, that's my pudding!"] {
            #expect(!Self.stops(Array(tok.encode(s).dropFirst())), "\(s)")
        }
        #expect(Self.stops(Array(tok.encode(String(repeating: "I will protect you. ", count: 12)).dropFirst())))
        #expect(Self.stops(Array(tok.encode(String(repeating: "ありがとう、", count: 12)).dropFirst())))
    }

    @Test func partialText() {
        #expect(T.complete(" Hello ") == "Hello")
        #expect(T.complete("Hello \u{FFFD}") == nil)
    }

    @Test func prefix() {
        #expect(T.commonPrefix([1, 2, 3], [1, 2, 4, 5]) == 2)
        #expect(T.commonPrefix([], [1]) == 0)
        #expect(T.commonPrefix([1, 2], [1, 2]) == 2)
    }
}
