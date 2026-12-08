import CryptoKit
import Foundation

extension PlamoTranslator {
    /// The model release this version of the library is built for.
    public static let modelRelease = URL(string: "https://github.com/sudosanet/swift-plamo-translate-coreai/releases/download/v0.2.0/")!

    struct Manifest: Decodable {
        struct File: Decodable {
            let asset: String
            let path: String
            let size: Int
            let sha256: String
        }
        let files: [File]
    }

    /// Downloads the model release into `directory` (then pass it to ``init(modelDirectory:)``). Files already there
    /// with the right size and hash are kept, so an interrupted download continues where it stopped.
    /// - Parameter progress: the fraction done, from 0 to 1.
    public static func download(to directory: URL, from release: URL = modelRelease,
                                progress: (@Sendable (Double) -> Void)? = nil) async throws {
        let (data, response) = try await URLSession.shared.data(from: release.appending(path: "manifest.json"))
        try check(response, "manifest.json")
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        let total = Double(manifest.files.reduce(0) { $0 + $1.size })
        var done = 0
        for file in manifest.files {
            try Task.checkCancellation()
            let destination = directory.appending(path: file.path)
            if try matches(destination, file) {
                done += file.size
                progress?(Double(done) / total)
                continue
            }
            let base = done
            let temporary = try await fetch(release.appending(path: file.asset)) { bytes in
                progress?(Double(base + Int(bytes)) / total)
            }
            defer { try? FileManager.default.removeItem(at: temporary) }
            guard try matches(temporary, file) else { throw PlamoError.download("\(file.asset) does not match the manifest") }
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: destination.path) { try FileManager.default.removeItem(at: destination) }
            try FileManager.default.moveItem(at: temporary, to: destination)
            done += file.size
            progress?(Double(done) / total)
        }
    }

    static func check(_ response: URLResponse, _ name: String) throws {
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            throw PlamoError.download("\(name): HTTP \(http.statusCode)")
        }
    }

    static func matches(_ url: URL, _ file: Manifest.File) throws -> Bool {
        guard let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size == file.size else { return false }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 22), !chunk.isEmpty { hash.update(data: chunk) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined() == file.sha256
    }

    /// Downloads to a temporary file of our own, reporting the bytes written so far.
    static func fetch(_ url: URL, written: @escaping @Sendable (Int64) -> Void) async throws -> URL {
        let task = Box<URLSessionDownloadTask>()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let t = URLSession.shared.downloadTask(with: url) { location, response, error in
                    do {
                        if let error { throw error }
                        guard let location, let response else { throw PlamoError.download(url.lastPathComponent) }
                        try check(response, url.lastPathComponent)
                        let kept = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
                        try FileManager.default.moveItem(at: location, to: kept)
                        continuation.resume(returning: kept)
                    } catch {
                        continuation.resume(throwing: (error as? URLError)?.code == .cancelled ? CancellationError() : error)
                    }
                }
                task.value = t
                task.observation = t.progress.observe(\.completedUnitCount) { p, _ in written(p.completedUnitCount) }
                t.resume()
                if Task.isCancelled { t.cancel() }   // cancelled before the task was stored
            }
        } onCancel: {
            task.value?.cancel()
        }
    }
}

/// Holds the download task for cancellation and keeps the progress observation alive.
private final class Box<T>: @unchecked Sendable {
    var value: T?
    var observation: NSKeyValueObservation?
}
