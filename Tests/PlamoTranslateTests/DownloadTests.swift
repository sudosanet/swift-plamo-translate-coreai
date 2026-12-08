import Foundation
import Synchronization
import Testing
@testable import PlamoTranslate

/// Needs PLAMO_RELEASE_URL, a URL serving manifest.json and the release assets (e.g. a local HTTP server); skipped
/// otherwise.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["PLAMO_RELEASE_URL"] != nil))
struct DownloadTests {
    @Test func downloadsAndResumes() async throws {
        let release = URL(string: ProcessInfo.processInfo.environment["PLAMO_RELEASE_URL"]!)!
        let dir = FileManager.default.temporaryDirectory.appending(path: "plamo-download-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let last = Mutex(0.0)
        try await PlamoTranslator.download(to: dir, from: release) { p in last.withLock { $0 = p } }
        #expect(last.withLock { $0 } == 1)
        let model = try FileManager.default.contentsOfDirectory(atPath: dir.path).first { $0.hasSuffix(".aimodel") }
        #expect(model != nil)

        // Only the missing or damaged files are fetched again
        try FileManager.default.removeItem(at: dir.appending(path: "tokenizer.jsonl"))
        try Data("x".utf8).write(to: dir.appending(path: "LICENSE"))
        let start = ContinuousClock.now
        try await PlamoTranslator.download(to: dir, from: release)
        print("resume:", ContinuousClock.now - start)
        let manifest = try JSONDecoder().decode(PlamoTranslator.Manifest.self,
                                                from: Data(contentsOf: release.appending(path: "manifest.json")))
        for f in manifest.files { #expect(try PlamoTranslator.matches(dir.appending(path: f.path), f), "\(f.path)") }

        let t = try await PlamoTranslator(modelDirectory: dir)
        #expect(try await t.translate("ちょっと待つっす！先輩、それ俺のプリンっすよ！", to: "en").text.contains("pudding"))
    }
}
