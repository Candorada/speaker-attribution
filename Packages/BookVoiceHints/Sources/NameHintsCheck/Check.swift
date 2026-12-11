import Foundation
import BookVoiceHints

/// Runs a file of synthetic names or public validation examples against the shipping Swift code.
@main
enum Check {
    static func main() throws {
        let arguments = CommandLine.arguments
        if arguments.count == 3, arguments[1] == "chapters" {
            let data = try Data(contentsOf: URL(fileURLWithPath: arguments[2]))
            guard let cases = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { exit(2) }
            let reader = try BookVoiceAnnotator()
            var history: Data?
            var outputs: [Any] = []
            for item in cases {
                guard let text = item["text"] as? String, let result = item["result"] else { throw BookVoiceAnnotator.InputError.chapter }
                if item["reset"] as? Bool == true { history = nil }
                let enriched = try reader.annotate(text: text, result: JSONSerialization.data(withJSONObject: result),
                                                   previousState: history, chapterReview: item["chapter_review"] as? Bool ?? false)
                let object = try JSONSerialization.jsonObject(with: enriched)
                outputs.append(object)
                history = enriched
            }
            FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: outputs))
            return
        }
        if arguments.count == 4, arguments[1] == "roles" {
            let model = try RoleAttribution(modelURL: URL(fileURLWithPath: arguments[2]))
            let data = try Data(contentsOf: URL(fileURLWithPath: arguments[3]))
            guard let cases = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { exit(2) }
            let rows = try cases.map { item -> [[String: Any]] in
                guard let text = item["text"] as? String, let cast = item["cast"] as? [[String: Any]],
                      let quotes = item["quotes"] as? [[String: Any]] else { throw RoleAttribution.InputError.castRecord }
                return try model.evidence(text: text, cast: cast, quotes: quotes)
            }
            FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
            return
        }
        guard arguments.count == 3 else {
            FileHandle.standardError.write(Data("Usage: name-hints-check MODEL.json NAMES.json\n".utf8))
            exit(2)
        }
        let model = try NameVoiceHints(contentsOf: URL(fileURLWithPath: arguments[1]))
        let data = try Data(contentsOf: URL(fileURLWithPath: arguments[2]))
        let names = try JSONDecoder().decode([String].self, from: data)
        let results = names.map { model.hint(for: $0) }
        FileHandle.standardOutput.write(try JSONEncoder().encode(results))
    }
}
