import Foundation
import Testing
@testable import PlamoTranslate

/// Needs PLAMO_MODELS (the unzipped model release); skipped otherwise. One translator is shared and the tests run in
/// order, because they count the tokens read by prefill.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["PLAMO_MODELS"] != nil))
struct TranslatorTests {
    static let translator = Task {
        try await PlamoTranslator(modelDirectory: URL(filePath: ProcessInfo.processInfo.environment["PLAMO_MODELS"]!))
    }
    static let pudding = "ちょっと待つっす！先輩、それ俺のプリンっすよ！"
    static let long = "むかしむかし、山奥の小さな村に、剣の腕だけが取り柄の若者が住んでいました。ある日、魔王の手下が村に現れ、村長の娘をさらっていきました。"

    @Test func translates() async throws {
        let t = try await Self.translator.value
        let r = try await t.translate(Self.pudding, to: "en")
        #expect(r.text == "Wait a second! Senpai, that's my pudding!")
        #expect(r.finishReason == .stop)
        let short = try await t.translate(Self.pudding, to: "en", options: .init(maxTokens: 3))
        #expect(short.finishReason == .length)
    }

    @Test func streamEndsWithTheTranslation() async throws {
        let t = try await Self.translator.value
        var partials: [PlamoTranslator.Partial] = []
        for try await p in t.stream(Self.long, to: "en") { partials.append(p) }
        let whole = try await t.translate(Self.long, to: "en")
        #expect(partials.count > 10)
        #expect(partials.dropLast().allSatisfy { $0.finishReason == nil })
        #expect(partials.last?.text == whole.text)
        #expect(partials.last?.finishReason == .stop)
    }

    @Test func cancels() async throws {
        let t = try await Self.translator.value
        var seen = 0
        for try await _ in t.stream(Self.long, to: "en") {   // leaving the loop cancels the generation
            seen += 1
            if seen == 3 { break }
        }
        let task = Task { try await t.translate(Self.long, to: "ko") }
        try await Task.sleep(for: .milliseconds(300))
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(try await t.translate(Self.pudding, to: "en").text == "Wait a second! Senpai, that's my pudding!")
    }

    @Test func runsConcurrentRequestsOneAtATime() async throws {
        let t = try await Self.translator.value
        async let a = t.translate(Self.pudding, to: "en")
        async let b = t.translate(Self.pudding, to: "ko")
        let (en, ko) = try await (a, b)
        #expect(en.text == "Wait a second! Senpai, that's my pudding!")
        #expect(ko.text == (try await t.translate(Self.pudding, to: "ko")).text)
    }

    @Test func sessionReusesTheCache() async throws {
        let t = try await Self.translator.value
        let lines = ["勇者よ、よくぞ来た。", "この国は魔王に脅かされておる。", "どうか姫を救い出してくれ。"]
        let session = t.session(to: "en", options: .init(context: "話し手: 王様"))
        var withCache: [String] = [], read: [Int] = []
        for line in lines {
            let before = await t.prefilledTokens
            withCache.append(try await session.translate(line).text)
            read.append(await t.prefilledTokens - before)
        }
        #expect(await session.history.count == 3)
        #expect(read[1] < 40 && read[2] < 40, "\(read)")   // only the new line, not the whole prompt

        var history: [PlamoTranslator.Line] = [], fresh: [String] = []
        for line in lines {
            await t.clearCache()
            let r = try await t.translate(line, to: "en", options: .init(context: "話し手: 王様", history: history))
            fresh.append(r.text)
            history.append(.init(source: line, translation: r.text))
        }
        #expect(withCache == fresh)
        print("session:", withCache, read)
    }

    @Test func glossaryAndForm() async throws {
        let t = try await Self.translator.value
        let owner = try await t.translate("オーナーでフィルタリングすることもできます。", to: "en",
                                          options: .init(glossary: [.init("オーナー", "assignee")]))
        #expect(owner.text.contains("assignee"), "\(owner.text)")
        let plain = try await t.translate("This system is convenient.", to: "ja", options: .init(form: .plain))
        let polite = try await t.translate("This system is convenient.", to: "ja", options: .init(form: .polite))
        #expect(plain.text.hasSuffix("だ。"), "\(plain.text)")
        #expect(polite.text.hasSuffix("です。"), "\(polite.text)")
    }
}
