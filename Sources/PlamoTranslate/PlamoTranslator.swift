import CoreAI
import Foundation

/// Core AI に変換した PLaMo 3 Translate で 1 文ずつ訳す。Neural Engine を優先して動かす。
///
/// モデルは層を区間に分けてあり (Neural Engine に載る大きさにするため)、区間 n ごとに関数を持つ。
/// - `prefill_<n>` (64 トークン)・`decode_<n>` (1 トークン)
/// - 入力: 最初の区間は `input_ids` [1,T] int32、それ以外は `hidden` [1,T,hid] f16、
///   `cos_full`・`sin_full`・`cos_local`・`sin_local` [1,1,T,128] f16、`onehot` [1,1,ctx,T] f16、
///   `keep` [1,1,ctx,1] f16、`mask` [1,1,T,ctx+T] f16、最後の区間だけ `lastsel` [1,1,T] f16
/// - 出力: 最後の区間は `logits` [1,vocab] f16、それ以外は `hidden`
/// - 状態: `k`・`v` [区間の層の数,1,1,ctx,128] f16 (回転済みのキーと値)
public actor PlamoTranslator {
    public struct Line: Sendable {
        public var source: String
        public var translation: String
        public init(source: String, translation: String) { (self.source, self.translation) = (source, translation) }
    }

    struct Chunk {
        let prefill: InferenceFunction
        let decode: InferenceFunction
        let cacheShape: [Int]
    }

    /// 区間ごとの KV キャッシュ
    final class Cache {
        var k: NDArray, v: NDArray
        init(shape: [Int]) {
            let zeros = repeatElement(Float16(0), count: shape.reduce(1, *))
            (k, v) = (NDArray(scalars: zeros, shape: shape), NDArray(scalars: zeros, shape: shape))
        }
    }

    static let prefillLength = 64
    static let negative: Float16 = -30000   // fp16 で -inf の代わり
    let chunks: [Chunk]
    let tokenizer: PlamoTokenizer
    let contextLength: Int
    let stops: Set<Int32>
    let rope: Rope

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
        contextLength = shape[3]
        rope = Rope(length: shape[3], dim: shape[4])
        stops = Set(["<|plamo:tag|>", "<|plamo:bos|>"].compactMap(tokenizer.id(of:)) + [PlamoTokenizer.bos])
    }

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
        guard ids.count + maxTokens <= contextLength else { throw PlamoError.tooLong(tokens: ids.count + maxTokens, limit: contextLength) }

        let caches = chunks.map { Cache(shape: $0.cacheShape) }
        var logits: NDArray?
        for start in stride(from: 0, to: ids.count, by: Self.prefillLength) {
            let part = Array(ids[start..<min(start + Self.prefillLength, ids.count)])
            logits = try await step(prefill: true, ids: part, start: start, caches: caches)
        }
        var out: [Int32] = [], pos = ids.count
        while out.count < maxTokens, let l = logits {
            let next = Self.argmax(l)
            if stops.contains(next) { break }
            out.append(next)
            logits = try await step(prefill: false, ids: [next], start: pos, caches: caches)
            pos += 1
        }
        return tokenizer.decode(out).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 位置 `start` から `ids` を読み、最後のトークンの logits を返す。prefill では 64 個まで埋めて読む。
    private func step(prefill: Bool, ids: [Int32], start: Int, caches: [Cache]) async throws -> NDArray? {
        let t = prefill ? Self.prefillLength : 1, n = ids.count, ctx = contextLength
        let pos = (0..<t).map { min(start + $0, ctx - 1) }
        var onehot = [Float16](repeating: 0, count: ctx * t), keep = [Float16](repeating: 1, count: ctx)
        for j in 0..<n { onehot[pos[j] * t + j] = 1; keep[pos[j]] = 0 }   // パディングはキャッシュに書かない
        var mask = [Float16](repeating: Self.negative, count: t * (ctx + t))
        for q in 0..<t {
            for key in 0..<start { mask[q * (ctx + t) + key] = 0 }        // キャッシュは start より前だけ
            for key in 0...q { mask[q * (ctx + t) + ctx + key] = 0 }      // 今回の分は因果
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
