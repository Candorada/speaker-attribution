import Foundation
import CoreML
import Darwin
import CryptoKit
import SpeakerAttribution

struct Chapter: Decodable { let text, book: String; let chapter: Int }
struct TensorCase: Decodable { let ids: [[Int32]], numeric: [[Float]], used: Int }

func usage() -> (Double,Int) {
    var u = rusage()
    getrusage(RUSAGE_SELF,&u)
    let seconds = Double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) +
        Double(u.ru_utime.tv_usec + u.ru_stime.tv_usec)/1e6
    return (seconds,Int(u.ru_maxrss))
}

@main struct Check {
    static func main() async throws {
        let args = CommandLine.arguments
        let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
        if args[1] == "tensor" {
            let sample = try JSONDecoder().decode(TensorCase.self, from: data)
            let model = try MLModel(contentsOf: URL(fileURLWithPath: args[3]))
            let ids = try MLMultiArray(shape:[8,144],dataType:.int32)
            let numeric = try MLMultiArray(shape:[8,8],dataType:.float32)
            for j in 0..<8 {
                for t in 0..<144 { ids[j*144+t] = NSNumber(value:sample.ids[j][t]) }
                for t in 0..<8 { numeric[j*8+t] = NSNumber(value:sample.numeric[j][t]) }
            }
            let input = try MLDictionaryFeatureProvider(dictionary:["input_ids":ids, "numeric":numeric])
            let output = try model.prediction(from: input).featureValue(for:"logits")!.multiArrayValue!
            let numbers = (0..<sample.used).map { output[$0].doubleValue }
            print(String(decoding: try JSONEncoder().encode(numbers), as: UTF8.self))
            return
        }
        let chapters = try JSONDecoder().decode([Chapter].self, from:data)
        var records: [[String:Any]] = []
        let start = ProcessInfo.processInfo.systemUptime, initialCPU = usage().0
        for _ in 0..<(args[1] == "features" ? 1 : 3) {
            var prior: String?, last: Int?, book: String?
            for c in chapters {
                if last.map({ $0+1 }) != c.chapter || book != c.book { prior = nil }
                let result = try await SpeakerAttributor.shared.attribute(utf8: Data(c.text.utf8),book:c.book,
                                                                          chapter:c.chapter,previousState:prior)
                let doc = try JSONSerialization.jsonObject(with:result.json) as! [String:Any]
                let quotes = doc["quotes"] as! [[String:Any]]
                records.append(["chapter":c.chapter, "groups":doc["neural_groups"] ?? 0,
                                "seconds":result.activeSeconds,
                                "state_sha256":SHA256.hash(data:Data(result.state.utf8)).map { String(format:"%02x",$0) }.joined(),
                                "source_sha256":doc["source_sha256"] ?? NSNull(),
                                "quotes":quotes.map { q in q.filter { ["spans","kind","speaker_id","speaker_label",
                                                                      "status","confidence","confidence_basis","verification_ids",
                                                                      "verification_features"].contains($0.key) } }])
                prior = result.state; last = c.chapter; book = c.book
            }
        }
        let (cpu, peak) = usage()
        let output: [String:Any] = ["elapsed":ProcessInfo.processInfo.systemUptime-start,"records":records,
                                   "cpu_seconds":cpu-initialCPU,"peak_rss_bytes":peak]
        print(String(decoding:try JSONSerialization.data(withJSONObject:output),as:UTF8.self))
    }
}
