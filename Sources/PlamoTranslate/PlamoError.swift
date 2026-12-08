import Foundation

public enum PlamoError: Error, LocalizedError {
    case invalidModel(String)
    case tooLong(tokens: Int, limit: Int)

    public var errorDescription: String? {
        switch self {
        case let .invalidModel(s): "Invalid model files: \(s)"
        case let .tooLong(tokens, limit): "The prompt is too long: \(tokens) tokens (limit \(limit))"
        }
    }
}
