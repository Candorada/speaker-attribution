import Foundation

/// Retrieve the closest supporting narrative paragraph for each speaker candidate.
final class PhoneGroundedEvidence {
    private struct Paragraph { let a,b: Int; let words: [String] }
    private struct Hit { let a,b: Int; let canonical, grammatical: Bool; let words: [String] }
    private var paragraphs: [Paragraph] = []
    private var aliases: [String:[String]] = [:]
    private var cache: [String:([[String]],[Hit])] = [:]
    private let tokenizer: PhonePieces
    private static let actions = Set("said asked replied answered spoke called shouted yelled whispered murmured cried laughed smiled nodded turned stepped walked paused looked stared".split(separator:" ").map(String.init))
    private static let families: [String:[String]] = {
        var index: [String:[String]] = [:]
        for line in ["guard guards sentinel sentinels sentry sentries jailer gaoler warden watchman",
                     "crowd crowds spectators audience onlookers mob","announcer announcers commentator commentators",
                     "spokesperson spokespeople spokesman spokeswoman","officer officers","paramedic paramedics",
                     "reporter reporters journalist journalists","prisoner prisoners captive captives","soldier soldiers warrior warriors"] {
            let list = line.split(separator:" ").map(String.init)
            for word in list { index[word] = list }
        }
        return index
    }()

    init(bytes: [UInt8], quotes: [[String:Any]], cast: [[String:Any]], tokenizer: PhonePieces) {
        self.tokenizer = tokenizer
        var spans: [[Int]] = []
        for q in quotes {
            for entry in q["spans"] as? [[Int]] ?? [] {
                if entry.count == 2 && entry[0] >= 0 && entry[0] < entry[1] && entry[1] <= bytes.count {
                    spans.append(entry)
                }
            }
        }
        spans.sort { $0.lexicographicallyPrecedes($1) }
        var pos = 0, at = 0
        while pos < bytes.count {
            if bytes[pos] == 10 || bytes[pos] == 13 { pos += 1; continue }
            let a = pos
            while pos < bytes.count && bytes[pos] != 10 && bytes[pos] != 13 { pos += 1 }
            let b = pos
            while at < spans.count && spans[at][1] <= a { at += 1 }
            var k = at, p = a, words: [String] = []
            while k < spans.count && spans[k][0] < b {
                words += tokenizer.basic(utf8Window(bytes,p,max(p,spans[k][0])))
                p = max(p,min(b,spans[k][1])); k += 1
            }
            words += tokenizer.basic(utf8Window(bytes,p,b))
            if !words.isEmpty { paragraphs.append(Paragraph(a:a,b:b,words:words)) }
        }
        for person in cast {
            if let name = person["name"] as? String { aliases[name] = person["aliases"] as? [String] ?? [] }
        }
    }

    private func options(_ name: String, _ searched: [String]) -> ([[String]],[Hit]) {
        if let found = cache[name] { return found }
        let exact = Set(([searched] + (aliases[name] ?? []).map(tokenizer.basic)).filter { !$0.isEmpty })
        var all = exact
        if searched.count>1, let role = searched.last, let terms = Self.families[role] {
            for term in terms { all.insert([term]) }
        }
        let forms = all.sorted { $0.count != $1.count ? $0.count > $1.count : $0.lexicographicallyPrecedes($1) }
        var hits: [Hit] = []
        for paragraph in paragraphs {
            let words = paragraph.words
            for (i,w) in words.enumerated() {
                guard let match = forms.first(where: { $0.first == w && words[i...].starts(with:$0) }) else { continue }
                let k = i+match.count
                let grammar = words[max(i-2,0)..<min(k+3,words.count)].contains(where:Self.actions.contains)
                hits.append(Hit(a:paragraph.a,b:paragraph.b,canonical:exact.contains(match),grammatical:grammar,
                                words:Array(words[max(i-8,0)..<min(k+11,words.count)])))
            }
        }
        cache[name] = (forms,hits)
        return (forms,hits)
    }

    func get(name: String?, searched: [String], a: Int, b: Int) -> ([[String]],[String]) {
        guard let name else { return ([],[]) }
        let (forms,hits) = options(name,searched)
        var best: Hit?, bestScore = Double.infinity
        for h in hits {
            let gap = max(a-h.b,h.a-b,0)
            if gap < 230 { continue }
            let score = Double(gap)/((h.canonical ? 1.5 : 1.0)*(h.grammatical ? 1.6 : 1.0))
            if score < bestScore || (score == bestScore && h.a < (best?.a ?? Int.max)) {
                best=h; bestScore=score
            }
        }
        return (forms,best?.words ?? [])
    }
}
