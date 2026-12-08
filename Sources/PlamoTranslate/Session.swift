/// A conversation: each finished line and its translation become history for the next line, and the translator
/// reuses the cached prompt so that only the new line is read.
public actor Session {
    public let translator: PlamoTranslator
    public let target: String
    /// Options for every line; `history` grows as lines are translated.
    public private(set) var options: PlamoTranslator.Options

    init(translator: PlamoTranslator, target: String, options: PlamoTranslator.Options) {
        (self.translator, self.target, self.options) = (translator, target, options)
    }

    public var history: [PlamoTranslator.Line] { options.history }

    public func translate(_ text: String) async throws -> PlamoTranslator.Translation {
        try await translate(text) { _ in }
    }

    public nonisolated func stream(_ text: String) -> AsyncThrowingStream<PlamoTranslator.Partial, any Error> {
        PlamoTranslator.stream { emit in _ = try await self.translate(text, emit: emit) }
    }

    /// Changes the options (context, glossary, form, …) for the following lines.
    public func update(_ change: @Sendable (inout PlamoTranslator.Options) -> Void) {
        change(&options)
    }

    public func reset() {
        options.history = []
    }

    private func translate(_ text: String, emit: @Sendable (PlamoTranslator.Partial) -> Void) async throws
        -> PlamoTranslator.Translation {
        let (translation, history) = try await translator.generate(text, to: target, options: options, emit: emit)
        options.history = history
        if translation.finishReason == .stop {   // a cut-off or looping translation would mislead the next lines
            options.history.append(.init(source: text, translation: translation.text))
        }
        return translation
    }
}
