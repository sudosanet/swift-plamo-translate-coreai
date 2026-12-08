import Foundation
import Testing
@testable import PlamoCoreAI

/// `PLAMO_DIR` に PLaMo 3 Translate の `tokenizer.jsonl` と、Python 版で作った `golden.json` を置いたときだけ動く。
@Suite(.enabled(if: ProcessInfo.processInfo.environment["PLAMO_DIR"] != nil))
struct PlamoTokenizerTests {
    struct Golden: Decodable {
        struct Encode: Decodable { let text: String; let ids: [Int32] }
        let encode: [Encode]
    }
    let dir = URL(filePath: ProcessInfo.processInfo.environment["PLAMO_DIR"] ?? "/")

    @Test func matchesPython() throws {
        let tok = try PlamoTokenizer(vocabulary: dir.appending(path: "tokenizer.jsonl"))
        let golden = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: dir.appending(path: "golden.json")))
        for c in golden.encode {
            #expect(tok.encode(c.text) == c.ids, "\(c.text.debugDescription)")
            // 特殊トークンと区切り用の私用文字 (U+EE00、捨てる) を含まない文は、戻すと元の文字列になる
            if !c.text.contains("<|plamo:"), !c.text.unicodeScalars.contains("\u{EE00}") {
                #expect(tok.decode(c.ids.dropFirst()) == c.text, "\(c.text.debugDescription)")
            }
        }
    }
}

/// 同じフォルダに `PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel` も置いたときだけ動く。
@Suite(.enabled(if: ProcessInfo.processInfo.environment["PLAMO_DIR"].map {
    FileManager.default.fileExists(atPath: $0 + "/PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel")
} ?? false))
struct PlamoTranslatorTests {
    let dir = URL(filePath: ProcessInfo.processInfo.environment["PLAMO_DIR"] ?? "/")

    @Test func translatesLikePython() async throws {
        let t = try await PlamoTranslator(model: dir.appending(path: "PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel"),
                                          vocabulary: dir.appending(path: "tokenizer.jsonl"))
        let out = try await t.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
        #expect(out.contains("pudding"), "\(out)")
        print("short:", out)
        // 64 トークンを超えるプロンプト (読み込みが複数回に分かれる)
        let long = try await t.translate("勇者よ、よくぞ来た。", to: "en", context: "話し手: 王様",
            history: Array(repeating: .init(source: "ここは北の村です。", translation: "This is the northern village."), count: 6))
        #expect(!long.isEmpty)
        print("long:", long)
    }
}
