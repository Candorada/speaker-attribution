import Foundation

/// Resolves each gendered English description to a named character or the attributed first-person speaker.
public struct RoleAttribution {
    private struct Model: Decodable {
        let terms: [String: String]
        let classes: [String: String]
        let honorifics: Set<String>?
        let phrases: [String: String]?
        let reporting_patterns: [String]?
        let veto: [String]
        let intercept: Double
        let weights: [String: Double]
        let min_logit: Double
        let margin: Double
    }

    public enum InputError: Error { case quoteSpan, castRecord }
    private struct Token {
        let word: String
        let start: Int
        let end: Int
    }
    private struct Node {
        let kind: String
        let value: String?
        let token: Int
    }
    private let model: Model
    private let reportingPatterns: [NSRegularExpression]
    private struct Region {
        let start: Int, end: Int, kind: String, owner: String?, confidence: Double
    }
    private static let ends: Set<String> = [".", "?", "!", "…", ";", "\n"]
    private static let abbreviations: Set<String> = ["mr", "mrs", "ms", "dr", "sr", "jr", "mme", "mlle"]
    private static let firstPerson: Set<String> = ["i", "me", "myself"]
    private static let modifiers: Set<String> = ["art", "poss", "adj", "indeed", "also", "still", "now", "once",
                                                 "just", "only", "both", "officially", "born"]

    public init(modelURL: URL) throws {
        model = try JSONDecoder().decode(Model.self, from: Data(contentsOf: modelURL))
        reportingPatterns = try (model.reporting_patterns ?? []).map { try NSRegularExpression(pattern: $0, options: .caseInsensitive) }
    }

    public func evidence(text: String, cast: [[String: Any]], quotes: [[String: Any]]) throws -> [[String: Any]] {
        var mappings: [[String]: Set<String>] = [:]
        for person in cast {
            guard let name = person["name"] as? String, let id = person["id"] as? String else {
                throw InputError.castRecord
            }
            for label in [name] + ((person["aliases"] as? [Any]) ?? []).compactMap({ $0 as? String }) {
                let key = Self.tokens(label).map(\.word)
                if !key.isEmpty { mappings[key, default: []].insert(id) }
            }
        }
        let names = mappings.compactMapValues { $0.count == 1 ? $0.first : nil }
        let lengths = Set(names.keys.map(\.count)).sorted(by: >)
        let bytes = Array(text.utf8)
        var regions: [Region] = []
        for quote in quotes {
            guard let spans = quote["spans"] as? [[Int]], let kind = quote["kind"] as? String else {
                throw InputError.quoteSpan
            }
            for span in spans {
                guard span.count == 2 else { throw InputError.quoteSpan }
                regions.append(Region(start: span[0], end: span[1], kind: kind, owner: quote["speaker_id"] as? String,
                                      confidence: quote["confidence"] as? Double ?? 0))
            }
        }
        var events: [[String: Any]] = []
        func process(_ begin: Int, _ end: Int, _ speaker: String?) throws {
            guard begin < end else { return }
            guard let part = String(bytes: bytes[begin..<end], encoding: .utf8) else { throw InputError.quoteSpan }
            let tokens = Self.tokens(part, offset: begin)
            var start = 0
            for (i, token) in tokens.enumerated() where Self.ends.contains(token.word) {
                if token.word == ".", i > 0, Self.abbreviations.contains(tokens[i - 1].word) { continue }
                if token.word != "?", i > start {
                    events += sentence(Array(tokens[start..<i]), names, lengths, speaker)
                }
                start = i + 1
            }
            if start < tokens.count { events += sentence(Array(tokens[start...]), names, lengths, speaker) }
        }
        var cursor = 0
        regions.sort { ($0.start, $0.end) < ($1.start, $1.end) }
        for region in regions {
            guard cursor <= region.start, region.start < region.end, region.end <= bytes.count else {
                throw InputError.quoteSpan
            }
            try process(cursor, region.start, nil)
            if ["speech", "thought"].contains(region.kind) {
                try process(region.start, region.end, region.owner)
            }
            cursor = region.end
        }
        try process(cursor, bytes.count, nil)
        return events + reportingEvents(bytes, regions)
    }

    private func reportingEvents(_ bytes: [UInt8], _ regions: [Region]) -> [[String: Any]] {
        var events: [[String: Any]] = []
        for (i, region) in regions.enumerated() {
            guard region.kind == "speech", let owner = region.owner, !owner.isEmpty, region.confidence >= 0.9 else { continue }
            var left = max(0, region.start - 180, i == 0 ? 0 : regions[i - 1].end)
            var right = min(bytes.count, region.end + 180, i + 1 == regions.count ? bytes.count : regions[i + 1].start)
            while left < region.start, (bytes[left] & 0xc0) == 0x80 { left += 1 }
            while right > region.end, right < bytes.count, (bytes[right] & 0xc0) == 0x80 { right -= 1 }
            for (j, pattern) in reportingPatterns.enumerated() {
                let start = j == 0 ? left : region.end
                let end = j == 0 ? region.start : right
                let passage = String(decoding: bytes[start..<end], as: UTF8.self) as NSString
                guard let match = pattern.firstMatch(in: passage as String, range: NSRange(location: 0, length: passage.length)) else { continue }
                let group = match.range(at: 1)
                let surface = passage.substring(with: group)
                guard let form = model.terms[surface.lowercased()] else { continue }
                let begin = start + passage.substring(to: group.location).utf8.count
                let available = start + passage.substring(to: NSMaxRange(match.range)).utf8.count
                events.append(["character_id": owner, "form": form, "start": begin, "end": begin + surface.utf8.count,
                               "available_at": max(region.end, available), "score": region.confidence, "reason": "reporting-description"])
            }
        }
        return events
    }

    private func sentence(_ items: [Token], _ names: [[String]: String], _ lengths: [Int],
                          _ speaker: String?) -> [[String: Any]] {
        let words = items.map(\.word)
        guard words.contains(where: { model.terms[$0] != nil || $0 == "ma" || $0 == "non" }) else { return [] }
        let phrase = " " + words.joined(separator: " ") + " "
        guard !model.veto.contains(where: { phrase.contains(" " + $0 + " ") }) else { return [] }
        var nodes: [Node] = []
        var i = 0
        while i < words.count {
            var hit: (String, Int)?
            for length in lengths where length <= words.count - i {
                if let owner = names[Array(words[i..<(i + length)])] { hit = (owner, length); break }
            }
            let word = words[i]
            if let (owner, length) = hit, length > 1, model.honorifics?.contains(word) == true,
               let form = model.terms[word] {
                nodes.append(Node(kind: "role", value: form, token: i))
                nodes.append(Node(kind: "person", value: owner, token: i + 1))
                i += length
                continue
            }
            if let (owner, length) = hit, length > 1 || model.terms[word] == nil {
                nodes.append(Node(kind: "person", value: owner, token: i))
                i += length
                continue
            }
            if i + 3 <= words.count, let form = model.phrases?[words[i..<(i + 3)].joined(separator: " ")] {
                nodes.append(Node(kind: "role", value: form, token: i))
                i += 3
                continue
            }
            if word == "miss", i > 0, ["i", "we", "will", "would", "never", "all", "to", "really"].contains(words[i - 1]) {
                nodes.append(Node(kind: "verb", value: nil, token: i))
                i += 1
                continue
            }
            if let form = model.terms[word] { nodes.append(Node(kind: "role", value: form, token: i)) }
            else if let speaker, !speaker.isEmpty, Self.firstPerson.contains(word) {
                nodes.append(Node(kind: "self", value: speaker, token: i))
            } else { nodes.append(Node(kind: model.classes[word] ?? word, value: nil, token: i)) }
            i += 1
        }
        var result: [[String: Any]] = []
        for (cue, role) in nodes.enumerated() where role.kind == "role" {
            var votes: [String: (logit: Double, kind: String, order: Int)] = [:]
            for (anchor, node) in nodes.enumerated() where abs(anchor - cue) <= 14 {
                guard ["person", "self"].contains(node.kind), let owner = node.value else { continue }
                let after = words.dropFirst(role.token + 1)
                if anchor < cue, after.starts(with: ["'", "s"]) { continue }
                if node.kind == "self", !selfReference(nodes, anchor, cue, words) { continue }
                var value = model.intercept + features(nodes, anchor, cue).reduce(0.0) { $0 + (model.weights[$1] ?? 0) }
                if node.kind == "self", directSelf(nodes, anchor, cue, words) { value = max(value, 8.0) }
                if node.kind == "person", anchor < cue, nodes[anchor + 1].kind == "be",
                   after.isEmpty || after.first == "," || after.first == "of", selfReference(nodes, anchor, cue, words) {
                    value = max(value, 8.0)
                }
                if let old = votes[owner], old.logit >= value { continue }
                votes[owner] = (value, node.kind, votes[owner]?.order ?? anchor)
            }
            let ordered = votes.sorted { a, b in
                a.value.logit == b.value.logit ? a.value.order < b.value.order : a.value.logit > b.value.logit
            }
            guard let top = ordered.first, top.value.logit >= model.min_logit else { continue }
            if ordered.count > 1, top.value.logit - ordered[1].value.logit < model.margin { continue }
            let token = items[role.token]
            let phraseEnd = role.token + 3
            let isPhrase = phraseEnd <= words.count && model.phrases?[words[role.token..<phraseEnd].joined(separator: " ")] != nil
            result.append(["character_id": top.key, "form": role.value!, "start": token.start, "end": isPhrase ? items[phraseEnd - 1].end : token.end,
                           "available_at": items[items.count - 1].end,
                           "reason": top.value.kind == "self" ? "self-description" : "named-description",
                           "score": 1.0 / (1.0 + exp(-max(-40.0, min(40.0, top.value.logit))))])
        }
        return result
    }

    private func directSelf(_ nodes: [Node], _ anchor: Int, _ cue: Int, _ words: [String]) -> Bool {
        guard anchor < cue, words[nodes[anchor].token] == "i" else { return false }
        let phrase = words[(nodes[anchor].token + 1)..<nodes[cue].token]
        let after = nodes[cue].token + 1
        let isCopula = phrase.first == "am" || phrase.first == "was" || phrase.starts(with: ["'", "m"])
            || phrase.starts(with: ["identify", "as"])
        return isCopula && (after == words.count || [",", "of", "and", "who", "here", "now", "too", "as"].contains(words[after]))
    }

    private func selfReference(_ nodes: [Node], _ anchor: Int, _ cue: Int, _ words: [String]) -> Bool {
        let left = min(anchor, cue), right = max(anchor, cue)
        var path = ArraySlice(nodes[(left + 1)..<right].map(\.kind))
        if cue < anchor {
            if path.elementsEqual(["be"]) { return words[nodes[anchor].token] == "me" }
            return path.elementsEqual([","]) && nodes[max(0, cue - 7)..<cue].contains { $0.kind == "as" }
        }
        if words.dropFirst(nodes[cue].token + 1).starts(with: ["'", "s"]) { return false }
        if path.first == "'" { path = path.dropFirst() }
        if path.first == "have" { path = path.dropFirst() }
        if path.starts(with: ["identify", "as"]) { path = path.dropFirst(2) }
        else if path.first == "be" || path.first == "," { path = path.dropFirst() }
        else { return false }
        for i in path.indices where path[i] == "role" || path[i] == "person" {
            if path[(i + 1)...].starts(with: ["'", "be"]), path[..<i].allSatisfy(Self.modifiers.contains) {
                path = path.dropFirst(i - path.startIndex + 3)
                break
            }
        }
        return path.allSatisfy(Self.modifiers.contains)
    }

    private func features(_ nodes: [Node], _ anchor: Int, _ cue: Int) -> [String] {
        let left = min(anchor, cue), right = max(anchor, cue)
        let between = nodes[(left + 1)..<right].map(\.kind)
        let side = anchor < cue ? "before" : "after"
        let path = between.prefix(10).joined(separator: "/")
        var keys: Set<String> = ["pos:\(side)", "distance:\(min(between.count, 7))", "anchor:\(nodes[anchor].kind)",
                                 "path:\(side):\(path)", "anchor_path:\(nodes[anchor].kind):\(side):\(path)"]
        for offset in [-3, -2, -1, 1, 2, 3] {
            for (index, label) in [(anchor, "a"), (cue, "c")] {
                let position = index + offset
                let kind = nodes.indices.contains(position) ? nodes[position].kind : "_"
                keys.insert("\(label)\(offset):\(side):\(kind)")
            }
        }
        let sequence = (left...right).map { $0 == anchor ? "A" : ($0 == cue ? "R" : nodes[$0].kind) }
        for length in 2...4 where length <= sequence.count {
            for start in 0...(sequence.count - length) {
                keys.insert("ng:\(side):" + sequence[start..<(start + length)].joined(separator: "/"))
            }
        }
        return keys.sorted()
    }

    private static func tokens(_ text: String, offset: Int = 0) -> [Token] {
        let scalars = Array(text.unicodeScalars)
        var offsets = [offset]
        for scalar in scalars { offsets.append(offsets.last! + scalar.utf8.count) }
        func category(_ s: Unicode.Scalar) -> Int {
            switch s.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
                 .letterNumber, .otherNumber: return 1
            case .decimalNumber: return 2
            default: return 0
            }
        }
        var words: [Token] = [], i = 0
        while i < scalars.count {
            let a = i, s = scalars[i], type = category(s)
            i += 1
            if type != 0 {
                while i < scalars.count && category(scalars[i]) == type { i += 1 }
            } else if s != "\n", s.properties.isWhitespace { continue }
            let word = String(String.UnicodeScalarView(scalars[a..<i])).lowercased().replacingOccurrences(of: "’", with: "'")
            words.append(Token(word: word, start: offsets[a], end: offsets[i]))
        }
        return words
    }
}
