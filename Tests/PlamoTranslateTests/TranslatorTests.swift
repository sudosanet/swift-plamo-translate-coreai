import Foundation
import Testing
@testable import PlamoTranslate

/// Needs PLAMO_MODELS (the unzipped model release); skipped otherwise.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["PLAMO_MODELS"] != nil))
struct TranslatorTests {
    @Test func translates() async throws {
        let t = try await PlamoTranslator(modelDirectory: URL(filePath: ProcessInfo.processInfo.environment["PLAMO_MODELS"]!))
        let out = try await t.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en")
        #expect(out.contains("pudding"), "\(out)")
        // A prompt over 64 tokens is read in several prefill calls
        let long = try await t.translate("勇者よ、よくぞ来た。", to: "en", context: "話し手: 王様",
            history: Array(repeating: .init(source: "ここは北の村です。", translation: "This is the northern village."), count: 6))
        #expect(!long.isEmpty)
    }
}
