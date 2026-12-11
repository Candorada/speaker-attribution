import BookVoiceHints
import Foundation
import SpeakerAttribution

/// Scan UTF-8 English chapters using the released v3 proposer, v4 reranker, and v4 chapter voice estimator.
public actor PhoneV4Detector {
    public enum InputError: Error, LocalizedError {
        case utf8, chapter, previousChapter
        public var errorDescription: String? {
            switch self {
            case .utf8: return "The chapter must contain valid UTF-8."
            case .chapter: return "Supply a nonempty book ID and a positive chapter number."
            case .previousChapter: return "Use the preceding chapter from the same book for history."
            }
        }
    }

    private let reader: PhoneV4Reader
    private let voices: BookVoiceAnnotator

    /// The extracted phone-v4-coreml.zip contains the compiled ranker, vocabulary and selection policy.
    public init(resourceDirectory: URL) throws {
        reader = try PhoneV4Reader(
            compiledModel: resourceDirectory.appendingPathComponent("SpeakerV4.mlmodelc", isDirectory: true),
            vocabulary: resourceDirectory.appendingPathComponent("vocab.txt"),
            selection: resourceDirectory.appendingPathComponent("selection.json")
        )
        voices = try BookVoiceAnnotator()
    }

    /// Keep the returned JSON as history when scanning the next chapter of the same book.
    public func attribute(utf8 bytes: Data, book: String, chapter: Int, previousResult: Data? = nil) async throws -> Data {
        guard !book.isEmpty, chapter > 0 else { throw InputError.chapter }
        guard let text = String(data: bytes, encoding: .utf8) else { throw InputError.utf8 }
        var state: String?
        if let previousResult {
            struct History: Decodable { let book: String; let chapter: Int; let state: String }
            let previous = try JSONDecoder().decode(History.self, from: previousResult)
            guard previous.book == book, previous.chapter == chapter - 1 else { throw InputError.previousChapter }
            state = previous.state
        }
        let base = try await SpeakerAttributor.shared.attribute(
            utf8: bytes, book: book, chapter: chapter, previousState: state)
        let reranked = try await reader.attribute(text: text, phoneV3JSON: base.json)
        return try voices.annotateV4(text: text, result: reranked, previousState: previousResult)
    }
}
