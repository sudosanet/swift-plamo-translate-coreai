import Foundation

public enum PlamoError: Error, LocalizedError {
    case invalidModel(String)
    case tooLong(tokens: Int, limit: Int)
    case unsupportedLanguage(String)
    case invalidOption(String)
    case download(String)

    public var errorDescription: String? {
        switch self {
        case let .invalidModel(s): "Invalid model files: \(s)"
        case let .tooLong(tokens, limit): "The prompt is too long: \(tokens) tokens (limit \(limit))"
        case let .unsupportedLanguage(s): "Unsupported language code: \(s)"
        case let .invalidOption(s): "Invalid option: \(s)"
        case let .download(s): "Download failed: \(s)"
        }
    }
}
