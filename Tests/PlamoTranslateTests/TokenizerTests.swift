import Foundation
import Testing
@testable import PlamoTranslate

/// Compares with the Python tokenizer (`tokenization_plamo.py`). Fixtures/golden.json comes from Tools/convert/fixtures.py.
struct TokenizerTests {
    struct Golden: Decodable {
        struct Encode: Decodable { let text: String; let ids: [Int32] }
        let encode: [Encode]
    }
    static let fixtures = Bundle.module.url(forResource: "Fixtures", withExtension: nil)!

    @Test func matchesPython() throws {
        let tok = try PlamoTokenizer(vocabulary: Self.fixtures.appending(path: "tokenizer.jsonl"))
        let golden = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: Self.fixtures.appending(path: "golden.json")))
        for c in golden.encode {
            #expect(tok.encode(c.text) == c.ids, "\(c.text.debugDescription)")
            // Text without special tokens or the separator U+EE00 (dropped) decodes back to itself
            if !c.text.contains("<|plamo:"), !c.text.unicodeScalars.contains("\u{EE00}") {
                #expect(tok.decode(c.ids.dropFirst()) == c.text, "\(c.text.debugDescription)")
            }
        }
    }
}
