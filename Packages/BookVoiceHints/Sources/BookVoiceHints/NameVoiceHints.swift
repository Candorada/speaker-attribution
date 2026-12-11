import Foundation

/// A provisional voice suggestion for a fictional character before book-specific evidence is available.
public struct NameVoiceHint: Codable, Equatable, Sendable {
    public enum Voice: String, Codable, Sendable { case female, male, neutral }
    public enum Source: String, Codable, Sendable {
        case knownName = "known-name"
        case nickname, spelling, unknown
    }

    public let voice: Voice
    public let source: Source
    public let spellingScore: Double?
}

/// Load the model once and call `hint(for:)` on a single given name or nickname at a time.
public struct NameVoiceHints: Sendable {
    private struct Script: Decodable, Sendable {
        let name: String
        let ranges: [[UInt32]]
    }

    private struct Model: Decodable, Sendable {
        let format: String
        let weights: [String: Double]
        let intercept: Double
        let thresholds: [String: [Double]]
        let seen: [String: NameVoiceHint.Voice]
        let nicknames: [String: NameVoiceHint.Voice]
        let scripts: [Script]
    }

    public enum ModelError: Error { case missingResource, unsupportedFormat, invalidThresholds, invalidScriptRanges }
    private let model: Model
    private static let unknown = NameVoiceHint(voice: .neutral, source: .unknown, spellingScore: nil)

    public init() throws {
        guard let url = Bundle.module.url(forResource: "name-voice-hints", withExtension: "json") else {
            throw ModelError.missingResource
        }
        try self.init(contentsOf: url)
    }

    public init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url, options: [.mappedIfSafe])
        let decoded = try JSONDecoder().decode(Model.self, from: data)
        guard decoded.format == "name-voice-hint/v1" else { throw ModelError.unsupportedFormat }
        guard decoded.thresholds.values.allSatisfy({
            $0.count == 2 && 0 <= $0[0] && $0[0] < $0[1] && $0[1] <= 1
        }) else { throw ModelError.invalidThresholds }
        guard decoded.scripts.allSatisfy({ script in
            script.ranges.allSatisfy { $0.count == 2 && $0[0] <= $0[1] && $0[1] <= 0x10ffff }
        }) else { throw ModelError.invalidScriptRanges }
        self.model = decoded
    }

    public func hint(for input: String) -> NameVoiceHint {
        let name = Self.normalized(input)
        let scalars = Array(name.unicodeScalars)
        guard scalars.count <= 40, scalars.allSatisfy(Self.isNameScalar) else { return Self.unknown }
        let letters = scalars.filter(Self.isLetter)
        guard letters.count >= 2 else { return Self.unknown }
        if let voice = model.nicknames[name] {
            return NameVoiceHint(voice: voice, source: .nickname, spellingScore: nil)
        }
        if let voice = model.seen[name] {
            return NameVoiceHint(voice: voice, source: .knownName, spellingScore: nil)
        }
        guard letters.count >= 3, let script = script(for: letters),
              let limits = model.thresholds[script] else { return Self.unknown }

        var recognizedPairs = 0
        for i in 1..<scalars.count where Self.isLetter(scalars[i - 1]) && Self.isLetter(scalars[i]) {
            let pair = String(String.UnicodeScalarView(scalars[(i - 1)...i]))
            if model.weights[pair] != nil { recognizedPairs += 1 }
        }
        guard recognizedPairs >= 2 else { return Self.unknown }

        let padded = Array(("^" + name + "$").unicodeScalars)
        var features = Set<String>()
        var logit = model.intercept
        for length in 1...4 {
            for start in 0...(padded.count - length) {
                let feature = String(String.UnicodeScalarView(padded[start..<(start + length)]))
                if features.insert(feature).inserted, let weight = model.weights[feature] {
                    logit += weight
                }
            }
        }
        let score = 1 / (1 + exp(-logit))
        let voice: NameVoiceHint.Voice
        if score <= limits[0] { voice = .male }
        else if score >= limits[1] { voice = .female }
        else { voice = .neutral }
        return NameVoiceHint(voice: voice, source: .spelling, spellingScore: score)
    }

    private static func normalized(_ input: String) -> String {
        input.precomposedStringWithCanonicalMapping.lowercased()
            .precomposedStringWithCanonicalMapping
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‐", with: "-")
            .replacingOccurrences(of: "‑", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func isLetter(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
        default: return false
        }
    }

    private static func isNameScalar(_ scalar: Unicode.Scalar) -> Bool {
        if isLetter(scalar) || scalar == "-" || scalar == "'" { return true }
        switch scalar.properties.generalCategory {
        case .spacingMark, .nonspacingMark, .enclosingMark: return true
        default: return false
        }
    }

    private func script(for letters: [Unicode.Scalar]) -> String? {
        var result: String?
        for letter in letters {
            let script = model.scripts.first { script in
                script.ranges.contains { $0[0] <= letter.value && letter.value <= $0[1] }
            }
            guard let script, result == nil || result == script.name else { return nil }
            result = script.name
        }
        return result
    }
}
