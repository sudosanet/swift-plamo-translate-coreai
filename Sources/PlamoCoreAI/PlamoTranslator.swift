import CoreAI
import Foundation

/// Core AI に変換した PLaMo 3 Translate で 1 文ずつ訳す。
///
/// モデルの関数 (変換スクリプトで決めた形):
/// - `prefill`: `input_ids` [1, 64] int32、`positions` [64] int32、`mask` [1, 1, 64, ctx] f16、`last` [1] int32 → `logits` [1, vocab] f16
/// - `decode`: 同じ入力で長さが 1
/// - 状態: `k_cache`・`v_cache` [層, 1, 1, ctx, 128] f16 (回転済みのキーと値)
public actor PlamoTranslator {
    public struct Line: Sendable {
        public var source: String
        public var translation: String
        public init(source: String, translation: String) { (self.source, self.translation) = (source, translation) }
    }

    static let chunk = 64
    let prefill: InferenceFunction
    let decode: InferenceFunction
    let tokenizer: PlamoTokenizer
    let cacheShape: [Int]
    let stops: Set<Int32>

    public init(model: URL, vocabulary: URL) async throws {
        tokenizer = try PlamoTokenizer(vocabulary: vocabulary)
        let ai = try await AIModel(contentsOf: model)
        guard let p = try ai.loadFunction(named: "prefill"), let d = try ai.loadFunction(named: "decode"),
              case .ndArray(let k)? = p.descriptor.stateDescriptor(of: "k_cache") else {
            throw CocoaError(.fileReadCorruptFile)
        }
        (prefill, decode, cacheShape) = (p, d, k.shape)
        stops = Set(["<|plamo:tag|>", "<|plamo:bos|>"].compactMap(tokenizer.id(of:)) + [PlamoTokenizer.bos])
    }

    var contextLength: Int { cacheShape[3] }

    /// PFML3 のプロンプト。`history` は直前の原文と訳文、`context` は話し手などの参考情報。
    static func prompt(_ text: String, from source: String, to target: String, context: String?, history: [Line]) -> String {
        var p = "<|plamo:tag|>dataset<|plamo:msg|>translation"
        if let context, !context.isEmpty { p += "<|plamo:tag|>context<|plamo:msg|>\(context)" }
        func input(_ s: String) -> String { "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>\(source)<|plamo:msg|>\(s)" }
        let output = "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>\(target)<|plamo:msg|>"
        for h in history { p += input(h.source) + output + h.translation }
        return p + input(text) + output
    }

    public func translate(_ text: String, from source: String = "ja", to target: String,
                          context: String? = nil, history: [Line] = [], maxTokens: Int = 160) async throws -> String {
        var ids = tokenizer.encode(Self.prompt(text, from: source, to: target, context: context, history: history))
        // 長すぎるときは古い履歴から捨てる
        var history = history
        while ids.count + maxTokens > contextLength, !history.isEmpty {
            history.removeFirst()
            ids = tokenizer.encode(Self.prompt(text, from: source, to: target, context: context, history: history))
        }
        guard ids.count + maxTokens <= contextLength else { throw CocoaError(.fileReadTooLarge) }

        var k = NDArray(scalars: repeatElement(Float16(0), count: cacheShape.reduce(1, *)), shape: cacheShape)
        var v = NDArray(scalars: repeatElement(Float16(0), count: cacheShape.reduce(1, *)), shape: cacheShape)
        var logits: NDArray?
        for start in stride(from: 0, to: ids.count, by: Self.chunk) {
            let part = Array(ids[start..<min(start + Self.chunk, ids.count)])
            logits = try await run(prefill, ids: part + Array(repeating: 3, count: Self.chunk - part.count),
                                   start: start, last: part.count - 1, k: &k, v: &v)
        }
        var out: [Int32] = [], pos = ids.count
        while out.count < maxTokens, let l = logits {
            let next = Self.argmax(l)
            if stops.contains(next) { break }
            out.append(next)
            logits = try await run(decode, ids: [next], start: pos, last: 0, k: &k, v: &v)
            pos += 1
        }
        return tokenizer.decode(out).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func run(_ f: InferenceFunction, ids: [Int32], start: Int, last: Int,
                     k: inout NDArray, v: inout NDArray) async throws -> NDArray? {
        let t = ids.count, ctx = contextLength
        var mask = [Float16](repeating: -.infinity, count: t * ctx)
        for q in 0..<t { for key in 0...(start + q) { mask[q * ctx + key] = 0 } }
        let inputs: [String: NDArray] = [
            "input_ids": NDArray(scalars: ids, shape: [1, t]),
            "positions": NDArray(scalars: (start..<start + t).map(Int32.init), shape: [t]),
            "mask": NDArray(scalars: mask, shape: [1, 1, t, ctx]),
            "last": NDArray(scalars: [Int32(last)], shape: [1]),
        ]
        var states = InferenceFunction.MutableViews()
        states.insert(&k, for: "k_cache")
        states.insert(&v, for: "v_cache")
        var outputs = try await f.run(inputs: inputs, states: states)
        return outputs.remove("logits")?.ndArray
    }

    static func argmax(_ a: NDArray) -> Int32 {
        let view = a.view(as: Float16.self)
        guard let e = view.contiguousElements else { return 0 }
        var best = 0, bestValue = -Float16.infinity
        for i in 0..<e.count where e[i] > bestValue { (best, bestValue) = (i, e[i]) }
        return Int32(best)
    }
}
