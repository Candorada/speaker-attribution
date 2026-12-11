import Foundation
import SpeakerAttribution
import BookVoiceHints

struct ChapterInputError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    guard [3, 4].contains(args.count), let number = Int(args[2]), number > 0 else {
        throw ChapterInputError(message: "Usage: chapter-scan <chapter.txt> <book-id> <chapter-number> [previous-result.json]")
    }
    let bytes = try Data(contentsOf: URL(fileURLWithPath: args[0]))
    let text = String(decoding: bytes, as: UTF8.self)
    guard text.utf8.elementsEqual(bytes) else {
        throw ChapterInputError(message: "The chapter must contain valid UTF-8.")
    }
    var history: Data?
    var speakerState: String?
    if args.count == 4 {
        let saved = try Data(contentsOf: URL(fileURLWithPath: args[3]))
        struct Previous: Decodable { let book: String; let chapter: Int; let state: String }
        let previous = try JSONDecoder().decode(Previous.self, from: saved)
        guard previous.book == args[1], previous.chapter == number - 1 else {
            throw ChapterInputError(message: "The previous result must be the preceding chapter of the same book.")
        }
        history = saved
        speakerState = previous.state
    }
    let attributed = try await SpeakerAttributor.shared.attribute(
        utf8: bytes, book: args[1], chapter: number, previousState: speakerState)
    let voices = try BookVoiceAnnotator()
    let result = try voices.annotate(
        text: text, result: attributed.json, previousState: history, chapterReview: true)
    FileHandle.standardOutput.write(result)
    FileHandle.standardOutput.write(Data([10]))
} catch {
    FileHandle.standardError.write(Data(("chapter-scan: " + error.localizedDescription + "\n").utf8))
    exit(1)
}
