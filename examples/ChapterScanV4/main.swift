import Foundation
import PhoneV4

let args = Array(CommandLine.arguments.dropFirst())
guard [4,5].contains(args.count), let chapter = Int(args[2]), chapter > 0 else {
    FileHandle.standardError.write(Data("Usage: chapter-scan-v4 <chapter.txt> <book-id> <chapter-number> <resources-dir> [previous-result.json]\n".utf8))
    exit(2)
}
do {
    let source = try Data(contentsOf: URL(fileURLWithPath: args[0]))
    let previous = args.count == 5 ? try Data(contentsOf: URL(fileURLWithPath: args[4])) : nil
    let detector = try PhoneV4Detector(resourceDirectory: URL(fileURLWithPath: args[3], isDirectory: true))
    let result = try await detector.attribute(utf8: source, book: args[1], chapter: chapter, previousResult: previous)
    FileHandle.standardOutput.write(result)
    FileHandle.standardOutput.write(Data([10]))
} catch {
    FileHandle.standardError.write(Data(("chapter-scan-v4: " + error.localizedDescription + "\n").utf8))
    exit(1)
}
