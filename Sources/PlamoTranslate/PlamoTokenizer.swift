import Foundation

/// PLaMo 3 のトークナイザー (`tokenizer.jsonl`)。PFN の `tokenization_plamo.py` と同じ結果を返す。
///
/// Unigram: 文字列を後ろから見て、語彙の得点の合計が最大になる区切りを選ぶ (同点なら長いトークン)。
/// 語彙に無い文字は UTF-8 のバイトトークンにする。Python 版の Aho-Corasick は速さのためなので、ここではトライ木で引く。
public struct PlamoTokenizer: Sendable {
    public static let bos: Int32 = 1
    static let boundary: Unicode.Scalar = "\u{EE00}"
    static let boundaryID: Int32 = 10_000_000
    static let unknownScore: Int64 = -10_000_000

    /// 語彙 (ID 順)。バイトトークンは `<0xNN>`。
    let tokens: [String]
    let byteTokens: [Int32]           // バイト値 → ID
    let edges: [UInt64: Int32]        // (ノード << 32 | 文字) → 子ノード
    let nodeToken: [Int32]            // ノード → トークン ID (-1 は無し)
    let nodeScore: [Int64]            // ノード → 得点 × 1e4 (丸め)
    let specialPattern = try! NSRegularExpression(pattern: #"(<\|plamo:[^|\s]{0,64}\|>)"#)
    let breakPattern: NSRegularExpression?

    /// `tokenizer.jsonl` (1 行に `[文字列, 得点, 種類]`) を読む。区切りのしきい値は `tokenizer_config.json` の値。
    public init(vocabulary url: URL, repeatedChars: Int? = 4, consecutiveSpaces: Int? = 2) throws {
        var tokens: [String] = [], bytes = [Int32](repeating: 0, count: 256)
        var edges: [UInt64: Int32] = [:], nodeToken: [Int32] = [-1], nodeScore: [Int64] = [0]
        func insert(_ token: String, id: Int32, score: Double) {
            var node: Int32 = 0
            for s in token.unicodeScalars {
                let key = UInt64(UInt32(node)) << 32 | UInt64(s.value)
                if let next = edges[key] { node = next; continue }
                let next = Int32(nodeToken.count)
                nodeToken.append(-1); nodeScore.append(0)
                edges[key] = next; node = next
            }
            nodeToken[Int(node)] = id
            nodeScore[Int(node)] = Int64((score * 1e4).rounded(.toNearestOrEven))   // Python の round と同じ
        }
        let data = try Data(contentsOf: url)
        var id: Int32 = 0
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            guard let row = try JSONSerialization.jsonObject(with: line) as? [Any],
                  let text = row.first as? String, let score = (row[1] as? NSNumber)?.doubleValue else {
                throw PlamoError.invalidModel("bad line in \(url.lastPathComponent)")
            }
            tokens.append(text)
            if row.count > 2, row[2] as? String == "BYTE", let b = UInt8(text.dropFirst(3).prefix(2), radix: 16) {
                bytes[Int(b)] = id
            } else {
                insert(text, id: id, score: score)
            }
            id += 1
        }
        insert(String(Self.boundary), id: Self.boundaryID, score: 0)
        (self.tokens, self.byteTokens, self.edges, self.nodeToken, self.nodeScore) = (tokens, bytes, edges, nodeToken, nodeScore)
        var parts: [String] = []
        if let n = repeatedChars { parts.append("(.)\\2{\(n - 1),}") }
        if let n = consecutiveSpaces { parts.append(" {\(n),}") }
        breakPattern = parts.isEmpty ? nil : try NSRegularExpression(pattern: "(\(parts.joined(separator: "|")))")
    }

    /// 先頭に BOS を付けた ID 列。
    public func encode(_ text: String) -> [Int32] {
        var text = text
        for re in [specialPattern, breakPattern].compactMap({ $0 }) {
            text = re.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text),
                                               withTemplate: "\u{EE00}$1\u{EE00}")
        }
        let s = Array(text.unicodeScalars)
        let n = s.count
        // best[i]: i から末尾までの最小コスト。choice[i]: (長さ, トークン ID。-1 はバイトに分ける)
        var best = [Int64](repeating: 1 << 60, count: n + 1)
        var choice = [(len: Int32, id: Int32)](repeating: (0, 0), count: n + 1)
        best[n] = 0
        for i in stride(from: n - 1, through: 0, by: -1) {
            var node: Int32 = 0, j = i
            while j < n, let next = edges[UInt64(UInt32(node)) << 32 | UInt64(s[j].value)] {
                node = next; j += 1
                let id = nodeToken[Int(node)]
                guard id >= 0 else { continue }
                let cost = best[j] - nodeScore[Int(node)]
                if cost < best[i] || (cost == best[i] && Int32(j - i) > choice[i].len) {
                    best[i] = cost; choice[i] = (Int32(j - i), id)
                }
            }
            let unknown = best[i + 1] - Self.unknownScore   // どの位置でも 1 文字の「不明」を選べる
            if unknown < best[i] { best[i] = unknown; choice[i] = (1, -1) }
        }
        var ids: [Int32] = [Self.bos], i = 0
        while i < n {
            let c = choice[i]
            if c.id == Self.boundaryID {
            } else if c.id >= 0 {
                ids.append(c.id)
            } else {
                ids += String(s[i]).utf8.map { byteTokens[Int($0)] }
            }
            i += Int(c.len)
        }
        return ids
    }

    /// ID 列を文字列に戻す。バイトトークンはまとめて UTF-8 として読む (不正なら U+FFFD)。
    public func decode(_ ids: some Sequence<Int32>) -> String {
        var bytes: [UInt8] = []
        for id in ids where id >= 0 && Int(id) < tokens.count {
            let t = tokens[Int(id)]
            if t.hasPrefix("<0x"), t.count == 6, let b = UInt8(t.dropFirst(3).prefix(2), radix: 16) {
                bytes.append(b)
            } else {
                bytes += t.utf8
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func id(of token: String) -> Int32? {
        tokens.firstIndex(of: token).map(Int32.init)
    }
}
