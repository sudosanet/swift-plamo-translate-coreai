import CoreAI
import Foundation

/// Translates with PLaMo 3 Translate converted to Core AI, preferring the Neural Engine.
///
/// Requests run one at a time (the model keeps one KV cache). When a prompt starts with the tokens already in the
/// cache, such as the next line of a ``Session``, only the new part is read.
///
/// The model is split into chunks of layers; chunk n has two functions:
/// - `prefill_<n>` (64 tokens) and `decode_<n>` (1 token)
/// - inputs: `input_ids` [1,T] int32 for the first chunk, otherwise `hidden` [1,T,hid] f16;
///   `cos_full`, `sin_full`, `cos_local`, `sin_local` [1,1,T,128] f16; `onehot` [1,1,ctx,T] f16;
///   `keep` [1,1,ctx,1] f16; `mask` [1,1,T,ctx+T] f16; last chunk only `lastsel` [1,1,T] f16
/// - output: `logits` [1,vocab] f16 for the last chunk, otherwise `hidden`
/// - states: `k`, `v` [layers in the chunk,1,1,ctx,128] f16 (keys already rotated)
public actor PlamoTranslator {
    /// A previous source line and its translation.
    public struct Line: Sendable, Hashable {
        public var source: String
        public var translation: String
        public init(source: String, translation: String) { (self.source, self.translation) = (source, translation) }
    }

    /// A glossary entry: how to translate a term.
    public struct Term: Sendable, Hashable {
        public var source: String
        public var target: String
        public init(_ source: String, _ target: String) { (self.source, self.target) = (source, target) }
    }

    /// Style of Japanese translations.
    public enum Form: String, Sendable { case plain, polite }

    public struct Options: Sendable {
        /// Language of the source text; `nil` lets the model tell.
        public var source: String?
        /// Notes for reading the text, such as the speaker or the situation.
        public var context: String?
        public var glossary: [Term]
        /// Only when translating into Japanese (`to: "ja"`).
        public var form: Form?
        /// Previous lines, oldest first. The oldest are dropped when the prompt does not fit.
        public var history: [Line]
        /// Upper limit of generated tokens; `nil` allows the rest of the context.
        public var maxTokens: Int?

        public init(source: String? = nil, context: String? = nil, glossary: [Term] = [], form: Form? = nil,
                    history: [Line] = [], maxTokens: Int? = nil) {
            (self.source, self.context, self.glossary, self.form, self.history, self.maxTokens) =
                (source, context, glossary, form, history, maxTokens)
        }
    }

    public enum FinishReason: Sendable { case stop, length, repetition }

    public struct Translation: Sendable {
        public var text: String
        public var finishReason: FinishReason
    }

    /// The translation so far; `finishReason` is set on the last one.
    public struct Partial: Sendable {
        public var text: String
        public var finishReason: FinishReason?
    }

    struct Chunk {
        let prefill: InferenceFunction
        let decode: InferenceFunction
        let cacheShape: [Int]
    }

    /// KV cache of one chunk
    final class Cache {
        var k: NDArray, v: NDArray
        init(shape: [Int]) {
            let zeros = repeatElement(Float16(0), count: shape.reduce(1, *))
            (k, v) = (NDArray(scalars: zeros, shape: shape), NDArray(scalars: zeros, shape: shape))
        }
    }

    static let prefillLength = 64
    static let negative: Float16 = -30000   // stands in for -inf in fp16
    let chunks: [Chunk]
    let tokenizer: PlamoTokenizer
    let contextLength: Int
    let stops: Set<Int32>
    let rope: Rope
    let caches: [Cache]
    /// Tokens whose keys and values are in `caches`, from position 0.
    var cachedIDs: [Int32] = []
    /// Tokens read by prefill so far (for tests).
    var prefilledTokens = 0
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    /// - Parameter modelDirectory: the unzipped model release (one `.aimodel` and `tokenizer.jsonl`).
    public init(modelDirectory: URL) async throws {
        let models = try FileManager.default.contentsOfDirectory(at: modelDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "aimodel" }
        guard models.count == 1 else { throw PlamoError.invalidModel("expected one .aimodel in \(modelDirectory.path), found \(models.count)") }
        try await self.init(model: models[0], vocabulary: modelDirectory.appending(path: "tokenizer.jsonl"))
    }

    public init(model: URL, vocabulary: URL) async throws {
        tokenizer = try PlamoTokenizer(vocabulary: vocabulary)
        let ai = try await AIModel(contentsOf: model, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        var chunks: [Chunk] = []
        while let p = try ai.loadFunction(named: "prefill_\(chunks.count)"),
              let d = try ai.loadFunction(named: "decode_\(chunks.count)") {
            guard case .ndArray(let k)? = p.descriptor.stateDescriptor(of: "k") else { throw PlamoError.invalidModel("no k state in prefill_\(chunks.count)") }
            chunks.append(Chunk(prefill: p, decode: d, cacheShape: k.shape))
        }
        guard let shape = chunks.first?.cacheShape else { throw PlamoError.invalidModel("no prefill_0 / decode_0 functions") }
        self.chunks = chunks
        caches = chunks.map { Cache(shape: $0.cacheShape) }
        contextLength = shape[3]
        rope = Rope(length: shape[3], dim: shape[4])
        stops = Set(["<|plamo:tag|>", "<|plamo:bos|>"].compactMap(tokenizer.id(of:)) + [PlamoTokenizer.bos])
    }

    // MARK: - Translation

    public func translate(_ text: String, to target: String, options: Options = .init()) async throws -> Translation {
        try await generate(text, to: target, options: options) { _ in }.translation
    }

    /// Streams the translation as it is generated. Stop it by leaving the loop or cancelling the task.
    public nonisolated func stream(_ text: String, to target: String, options: Options = .init())
        -> AsyncThrowingStream<Partial, any Error> {
        Self.stream { emit in _ = try await self.generate(text, to: target, options: options, emit: emit) }
    }

    /// A conversation that passes its previous lines to the next translation.
    public nonisolated func session(to target: String, options: Options = .init()) -> Session {
        Session(translator: self, target: target, options: options)
    }

    static func stream(_ body: @escaping @Sendable (@escaping @Sendable (Partial) -> Void) async throws -> Void)
        -> AsyncThrowingStream<Partial, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await body { continuation.yield($0) }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// PFML3 prompt, in the order of the model card: context, history, glossary, input, output.
    static func prompt(_ text: String, to target: String, options o: Options) -> String {
        var p = "<|plamo:tag|>dataset<|plamo:msg|>translation"
        if let c = o.context, !c.isEmpty { p += "<|plamo:tag|>context<|plamo:msg|>\(c)" }
        let lang = o.source.map { "<|plamo:key|>lang<|plamo:val|>\($0)" } ?? ""
        func input(_ s: String) -> String { "<|plamo:tag|>input\(lang)<|plamo:msg|>\(s)" }
        let output = "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>\(target)"
        for h in o.history { p += input(h.source) + output + "<|plamo:msg|>" + h.translation }
        if !o.glossary.isEmpty {
            p += "<|plamo:tag|>glossary" + o.glossary.map { "<|plamo:index|>\($0.source)<|plamo:item|>\($0.target)" }.joined()
        }
        return p + input(text) + output + (o.form.map { "<|plamo:key|>form<|plamo:val|>\($0.rawValue)" } ?? "") + "<|plamo:msg|>"
    }

    static func validate(_ target: String, _ o: Options) throws {
        for code in [target] + (o.source.map { [$0] } ?? []) where supportedLanguages[code] == nil {
            throw PlamoError.unsupportedLanguage(code)
        }
        if o.form != nil, target != "ja" { throw PlamoError.invalidOption("form is only for translations into Japanese") }
        if let m = o.maxTokens, m < 1 { throw PlamoError.invalidOption("maxTokens must be at least 1") }
    }

    /// Translates `text`; returns the result and the history that fit in the context.
    func generate(_ text: String, to target: String, options: Options,
                  emit: @Sendable (Partial) -> Void) async throws -> (translation: Translation, history: [Line]) {
        try Self.validate(target, options)
        await acquire()
        defer { release() }
        try Task.checkCancellation()

        // Drop the oldest half of the history until the prompt and the expected output fit
        var o = options
        let expected = o.maxTokens ?? min(2 * tokenizer.encode(text).count + 32, contextLength / 2)
        var ids = tokenizer.encode(Self.prompt(text, to: target, options: o))
        while ids.count + expected > contextLength, !o.history.isEmpty {
            o.history.removeFirst(max(1, o.history.count / 2))
            ids = tokenizer.encode(Self.prompt(text, to: target, options: o))
        }
        let limit = min(o.maxTokens ?? .max, contextLength - ids.count)
        guard limit > 0 else { throw PlamoError.tooLong(tokens: ids.count, limit: contextLength) }

        // Reuse the cache up to the common prefix; the last prompt token is read again for its logits
        var start = min(Self.commonPrefix(cachedIDs, ids), ids.count - 1)
        cachedIDs.removeSubrange(start...)
        var logits: NDArray?
        while start < ids.count {
            try Task.checkCancellation()
            let part = Array(ids[start..<min(start + Self.prefillLength, ids.count)])
            logits = try await step(prefill: true, ids: part, start: start)
            cachedIDs += part
            prefilledTokens += part.count
            start += part.count
        }

        var out: [Int32] = [], reason = FinishReason.length
        while out.count < limit, let l = logits {
            let next = Self.argmax(l)
            if stops.contains(next) { reason = .stop; break }
            out.append(next)
            if Self.repeats(out) { reason = .repetition; break }
            if let partial = Self.complete(tokenizer.decode(out)) { emit(Partial(text: partial, finishReason: nil)) }
            guard out.count < limit else { break }
            try Task.checkCancellation()
            logits = try await step(prefill: false, ids: [next], start: cachedIDs.count)
            cachedIDs.append(next)
        }
        let translation = Translation(text: tokenizer.decode(out).trimmingCharacters(in: .whitespacesAndNewlines),
                                      finishReason: reason)
        emit(Partial(text: translation.text, finishReason: reason))
        return (translation, o.history)
    }

    /// The text without surrounding white space, or `nil` if it ends inside a UTF-8 sequence.
    static func complete(_ s: String) -> String? {
        s.hasSuffix("\u{FFFD}") ? nil : s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func commonPrefix(_ a: [Int32], _ b: [Int32]) -> Int {
        zip(a, b).prefix { $0 == $1 }.count
    }

    /// True when the output ends in a loop: one token 32 times, or a block of 2–16 tokens repeated at least 4 times
    /// over at least 24 tokens.
    static func repeats(_ t: [Int32]) -> Bool {
        let n = t.count
        for p in 1...16 where n >= 2 * p {
            if p > 1, Set(t[(n - p)...]).count == 1 { continue }   // one token over and over: only the p == 1 rule
            var periodic = p   // length of the suffix with period p
            while periodic < n, t[n - 1 - periodic] == t[n - 1 - periodic + p] { periodic += 1 }
            if periodic >= (p == 1 ? 32 : max(4 * p, 24)) { return true }
        }
        return false
    }

    /// Forgets the cached prompt (for tests).
    func clearCache() { cachedIDs = [] }

    private func acquire() async {
        if busy { await withCheckedContinuation { waiters.append($0) } } else { busy = true }
    }

    private func release() {
        if waiters.isEmpty { busy = false } else { waiters.removeFirst().resume() }   // hand over without clearing busy
    }

    /// Reads `ids` from position `start` and returns the logits of the last one. Prefill pads to 64 tokens.
    private func step(prefill: Bool, ids: [Int32], start: Int) async throws -> NDArray? {
        let t = prefill ? Self.prefillLength : 1, n = ids.count, ctx = contextLength
        let pos = (0..<t).map { min(start + $0, ctx - 1) }
        var onehot = [Float16](repeating: 0, count: ctx * t), keep = [Float16](repeating: 1, count: ctx)
        for j in 0..<n { onehot[pos[j] * t + j] = 1; keep[pos[j]] = 0 }   // padding is not written to the cache
        var mask = [Float16](repeating: Self.negative, count: t * (ctx + t))
        for q in 0..<t {
            for key in 0..<start { mask[q * (ctx + t) + key] = 0 }        // cache: only before start
            for key in 0...q { mask[q * (ctx + t) + ctx + key] = 0 }      // this call: causal
        }
        var lastsel = [Float16](repeating: 0, count: t)
        lastsel[n - 1] = 1
        var common: [String: NDArray] = [
            "onehot": NDArray(scalars: onehot, shape: [1, 1, ctx, t]),
            "keep": NDArray(scalars: keep, shape: [1, 1, ctx, 1]),
            "mask": NDArray(scalars: mask, shape: [1, 1, t, ctx + t]),
            "lastsel": NDArray(scalars: lastsel, shape: [1, 1, t]),
        ]
        for (name, table) in rope.tables { common[name] = rope.rows(table, at: pos) }

        var hidden = NDArray(scalars: ids + Array(repeating: 3, count: t - n), shape: [1, t])
        for (c, chunk) in chunks.enumerated() {
            let f = prefill ? chunk.prefill : chunk.decode
            var inputs = common.filter { f.descriptor.inputNames.contains($0.key) }
            inputs[c == 0 ? "input_ids" : "hidden"] = hidden
            var outputs = try await run(f, inputs: inputs, cache: caches[c])
            guard let next = outputs.remove(c == chunks.count - 1 ? "logits" : "hidden")?.ndArray else { return nil }
            hidden = next
        }
        return hidden
    }

    private func run(_ f: InferenceFunction, inputs: [String: NDArray], cache: Cache) async throws -> InferenceFunction.Outputs {
        var (k, v) = (cache.k, cache.v)
        defer { (cache.k, cache.v) = (k, v) }
        var states = InferenceFunction.MutableViews()
        states.insert(&k, for: "k")
        states.insert(&v, for: "v")
        return try await f.run(inputs: inputs, states: states)
    }

    static func argmax(_ a: NDArray) -> Int32 {
        let view = a.view(as: Float16.self)
        guard let e = view.contiguousElements else { return 0 }
        var best = 0, bestValue = -Float16.infinity
        for i in 0..<e.count where e[i] > bestValue { (best, bestValue) = (i, e[i]) }
        return Int32(best)
    }
}

/// RoPE の cos・sin の表 (PLaMo 3 の config.json の値)。全体注意の層は YaRN、窓つきの層は普通の RoPE。
struct Rope: Sendable {
    let dim: Int
    let tables: [(String, [Float16])]

    init(length: Int, dim: Int) {
        self.dim = dim
        let full = Self.table(length: length, dim: dim, base: 1_000_000,
                              yarn: (factor: 256, original: 4096, betaFast: 32, betaSlow: 1))
        let local = Self.table(length: length, dim: dim, base: 10_000, yarn: nil)
        tables = [("cos_full", full.cos), ("sin_full", full.sin), ("cos_local", local.cos), ("sin_local", local.sin)]
    }

    static func table(length: Int, dim: Int, base: Double,
                      yarn: (factor: Double, original: Double, betaFast: Double, betaSlow: Double)?) -> (cos: [Float16], sin: [Float16]) {
        let half = dim / 2
        var inv = (0..<half).map { 1 / pow(base, Double(2 * $0) / Double(dim)) }
        var scale = 1.0
        if let y = yarn {
            let low = Double(half) * log(y.original / (y.betaFast * 2 * .pi)) / log(base)
            let high = Double(half) * log(y.original / (y.betaSlow * 2 * .pi)) / log(base)
            inv = inv.enumerated().map { j, f in
                let m = 1 - min(max((Double(j) - low) / (high - low), 0), 1)
                return f / y.factor * (1 - m) + f * m
            }
            scale = 0.1 * log(y.factor) + 1
        }
        var c = [Float16](), s = [Float16]()
        c.reserveCapacity(length * dim); s.reserveCapacity(length * dim)
        for t in 0..<length {
            let row = inv.map { Double(t) * $0 }
            for a in row + row { c.append(Float16(cos(a) * scale)); s.append(Float16(sin(a) * scale)) }
        }
        return (c, s)
    }

    /// 表から `pos` の行を取り出して [1,1,T,dim] にする。
    func rows(_ table: [Float16], at pos: [Int]) -> NDArray {
        NDArray(scalars: pos.flatMap { table[$0 * dim..<($0 + 1) * dim] }, shape: [1, 1, pos.count, dim])
    }
}
