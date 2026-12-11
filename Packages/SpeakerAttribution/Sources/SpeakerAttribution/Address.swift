import Foundation

struct AddressPolicy: Decodable {
    let strength, cutoff: Double
    private static let title = #"(?:(?:lady|lord|sir|captain|master|saint|miss|dr|ascended|awakened|professor|mr|mrs)\.?\s+)*"#
    private func folded(_ s: String) -> String {
        s.folding(options:[.caseInsensitive], locale:Locale(identifier:"en_US_POSIX"))
    }

    func directions(line: String, names: [String?]) -> [Int] {
        let text = folded(line)
        func contains(_ pattern: String) -> Bool { text.range(of:pattern,options:.regularExpression) != nil }
        return names.map { name in
            guard let name, !name.isEmpty else { return 0 }
            let phrase = #"\b"# + Self.title + NSRegularExpression.escapedPattern(for:folded(name)) + #"\b"#
            if contains(#"\b(?:i am|i['’]m|my name is|you (?:may|can) call me)\s+"# + phrase) { return 1 }
            if contains(phrase + #"\s*[,!?]\s*(?:wait\b|listen\b|you\b|do\b|can\b|please\b)"#) ||
               contains(#"[,!?]\s*(?:(?:my|dear)\s+)?"# + phrase + #"\s*(?:[.,!?…]|$)"#) { return -1 }
            return 0
        }
    }
}
