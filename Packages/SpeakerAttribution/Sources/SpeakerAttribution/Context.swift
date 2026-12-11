import Foundation

/// The tokenizer operates on Unicode scalars and original UTF-8 byte ranges, as in context.py.
struct PhonePieces {
    let vocab: [String: Int32]
    private let titles: Set<String> = ["the","mr","mrs","miss","dr","sir","lady","lord","master","captain",
                                      "professor","saint","prince","princess","awakened","ascended"]

    init(vocabulary: String) {
        var index: [String: Int32] = [:]
        for (i,w) in vocabulary.split(whereSeparator: \.isNewline).enumerated() { index[String(w)] = Int32(i) }
        vocab = index
    }

    func basic(_ text: String) -> [String] {
        var out: [String] = [], word = ""
        for s in text.unicodeScalars {
            let n = s.value
            if (65...90).contains(n) || (97...122).contains(n) || (48...57).contains(n) {
                word.unicodeScalars.append((65...90).contains(n) ? Unicode.Scalar(n+32)! : s)
            } else {
                if !word.isEmpty { out.append(word); word = "" }
                if !s.properties.isWhitespace && !(28...31).contains(n) { out.append(String(s)) }
            }
        }
        if !word.isEmpty { out.append(word) }
        return out
    }

    func pieces(_ word: String) -> [Int32] {
        if let id = vocab[word] { return [id] }
        if word.unicodeScalars.count > 100 { return [100] }
        var out: [Int32] = [], start = word.startIndex
        while start < word.endIndex {
            var end = word.endIndex, matched = false
            while end > start {
                let part = (start == word.startIndex ? "" : "##") + String(word[start..<end])
                if let id = vocab[part] {
                    out.append(id); start = end; matched = true; break
                }
                end = word.index(before: end)
            }
            if !matched { return [100] }
        }
        return out
    }

    func encoded(_ tokens: [String], masking name: [String], markPieces: Bool = false) -> [Int32] {
        var out: [Int32] = [], i = 0
        while i < tokens.count {
            if !name.isEmpty && tokens[i...].starts(with: name) {
                if markPieces { for token in name { out += pieces(token).map { $0 + 32768 } } }
                else { out.append(103) }
                i += name.count
            }
            else { out.append(contentsOf: pieces(tokens[i])); i += 1 }
        }
        return out
    }

    func marked(_ tokens: [String], _ forms: [[String]]) -> [Int32] {
        var out: [Int32] = [], i = 0
        while i < tokens.count {
            if let match = forms.first(where: { $0.first == tokens[i] && tokens[i...].starts(with:$0) }) {
                for t in match { out += pieces(t).map { $0+32768 } }; i += match.count
            } else { out += pieces(tokens[i]); i += 1 }
        }
        return out
    }

    func input(left: [String], utterance: [String], right: [String], name: String?, layout: String,
               evidence: PhoneGroundedEvidence?, a: Int, b: Int) -> [Int32] {
        var core = basic(name ?? "")
        while core.count > 1, titles.contains(core[0]) { core.removeFirst() }
        if layout == "qa" || layout == "qa-grounded" {
            let quote = encoded(utterance,masking:[])
            var passage: [Int32]
            if let evidence {
                let (forms,context) = evidence.get(name:name,searched:core,a:a,b:b)
                passage = Array(marked(left,forms).suffix(42))
                passage += pieces("\""); passage += quote.prefix(8); passage += pieces("\"")
                passage += marked(right,forms).prefix(32); passage.append(102); passage += marked(context,forms).prefix(24)
            } else {
                passage = Array(encoded(left,masking:core,markPieces:true).suffix(51))
                passage += pieces("\""); passage += quote.prefix(10); passage += pieces("\"")
                passage += encoded(right,masking:core,markPieces:true).prefix(43)
            }
            var appendix = Array(encoded(basic(name ?? ""),masking:[]).prefix(8))
            if !passage.contains(where: { $0 >= 32768 }) { appendix = appendix.map { $0 + 32768 } }
            var row: [Int32] = [name == nil ? 32869 : 101]
            row += encoded(["who","said","these","words","?"],masking:[])
            row += quote.prefix(evidence == nil ? 16 : 14); row.append(102); row += passage; row.append(102); row += appendix; row.append(102)
            return row
        }
        var row: [Int32] = [101]
        var prefix = name == nil ? ["unknown","participant"] : ["participant"]
        if layout == "named", let name { prefix += basic(name) }
        row += encoded(prefix, masking: []).prefix(10)
        row.append(102); row += encoded(left, masking: core).suffix(layout == "named" ? 53 : 62); row.append(102)
        row += pieces("double"); row += encoded(utterance, masking: core).prefix(22); row.append(102)
        row += encoded(right, masking: core).prefix(50); row.append(102)
        return row
    }
}

func utf8Window(_ bytes: [UInt8], _ start: Int, _ end: Int) -> String {
    var lower = start, upper = end
    while lower < upper && bytes[lower] & 0xC0 == 0x80 { lower += 1 }
    // The upper bound may cut through a multi-byte scalar.
    while upper > lower && upper < bytes.count && bytes[upper] & 0xC0 == 0x80 { upper -= 1 }
    return String(decoding: bytes[lower..<upper], as: UTF8.self)
}
