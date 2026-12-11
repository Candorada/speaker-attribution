import CoreML
import Foundation
#if PHONE_V3_VERIFY
import CryptoKit
#endif
#if os(iOS)
import UIKit
#endif

private typealias Row = [String: Any]

struct PhoneNeuralResult {
    let json: Data
    let idle, paid: UInt64
}

final class PhoneContextPass {
    private var reader: PhoneNeuralReader?

    func attribute(bytes: Data, native: Data, owner: isolated SpeakerAttributor) async throws -> PhoneNeuralResult {
        guard var result = try JSONSerialization.jsonObject(with: native) as? Row,
              var quotes = result["quotes"] as? [Row] else { throw AttributionError.native("Invalid native quote list") }
        guard quotes.count > 1, quotes.contains(where: {
            $0["kind"] as? String == "speech" && $0["confidence_basis"] as? String != "explicit-tag"
        }) else { return PhoneNeuralResult(json:native,idle:0,paid:0) }
        if reader == nil { reader = try PhoneNeuralReader() }
        let (updated,idle,paid) = try await reader!.attribute(bytes:bytes, quotes:&quotes, cast:result["cast"] as? [Row] ?? [], owner:owner)
        result["quotes"] = quotes
        result["neural_groups"] = updated
        return PhoneNeuralResult(json:try JSONSerialization.data(withJSONObject: result),idle:idle,paid:paid)
    }
}

final class PhoneNeuralReader {
    private struct Policy: Decodable { let blend, cutoff, keep_above: Double; let layout: String; let address: AddressPolicy? }
    private let policy: Policy
    private let pieces: PhonePieces
    private let model: MLModel
    private let ids: MLMultiArray
    private let numeric: MLMultiArray

    init() throws {
        func resource(_ stem: String, _ ext: String) throws -> URL {
            guard let url = Bundle.module.url(forResource: stem, withExtension: ext) else {
                throw AttributionError.native("Missing Phone v3 resource " + stem)
            }
            return url
        }
        pieces = try PhonePieces(vocabulary: String(contentsOf: resource("vocab","txt"), encoding: .utf8))
        policy = try JSONDecoder().decode(Policy.self, from: Data(contentsOf: resource("policy","json")))
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try MLModel(contentsOf: resource("SpeakerRanker","mlmodelc"), configuration: config)
        ids = try MLMultiArray(shape: [8,144], dataType: .int32)
        numeric = try MLMultiArray(shape: [8,8], dataType: .float32)
    }

    fileprivate func attribute(bytes: Data, quotes: inout [Row], cast: [Row], owner: isolated SpeakerAttributor)
        async throws -> (Int,UInt64,UInt64) {
        let raw = Array(bytes)
        let evidence = policy.layout == "qa-grounded" ? PhoneGroundedEvidence(bytes:raw,quotes:quotes,cast:cast,tokenizer:pieces) : nil
        let speech = quotes.indices.filter { quotes[$0]["kind"] as? String == "speech" }
        let sources = speech.map { i in quotes[i]["candidates"] as? [Row] ?? [] }
        var evaluated = 0, idle: UInt64 = 0, paid: UInt64 = 0
        var burst = DispatchTime.now().uptimeNanoseconds
        for (pos,i) in speech.enumerated() {
            let q = quotes[i]
            if quotes.count == 1 || q["confidence_basis"] as? String == "explicit-tag" { continue }
            if q["status"] as? String == "assigned" && (q["confidence"] as? Double ?? 0) >= policy.keep_above { continue }
            try Task.checkCancellation()
            let now = DispatchTime.now().uptimeNanoseconds
            if now - burst >= 250_000_000 {
                let info = ProcessInfo.processInfo
                let multiplier = info.isLowPowerModeEnabled ? 49.0 : (info.thermalState == .fair ? 24.0 : 11.5)
                try await Task.sleep(nanoseconds: UInt64(Double(now-burst)*multiplier))
                let wake = DispatchTime.now().uptimeNanoseconds
                idle += wake-now; paid += wake-burst; burst = wake
            }
            #if os(iOS)
            let active = await MainActor.run { UIApplication.shared.applicationState == .active }
            guard active else { throw AttributionError.inactive }
            #endif
            let heat = ProcessInfo.processInfo.thermalState
            if heat == .serious || heat == .critical { throw AttributionError.thermalPressure }
            let candidates = sources[pos]
            guard let unknown = candidates.first(where: { $0["name"] as? String == nil }),
                  let spans = q["spans"] as? [[Int]], let first = spans.first, let last = spans.last,
                  spans.allSatisfy({ $0.count == 2 && $0[0] >= 0 && $0[0] < $0[1] && $0[1] <= raw.count })
                  else { throw AttributionError.native("Invalid native speaker candidates or offsets") }
            func probability(_ c: Row) -> Double { (c["probability"] as? NSNumber)?.doubleValue ?? 0 }
            let ranked = candidates.enumerated().filter { $0.element["name"] as? String != nil }.sorted {
                let a = probability($0.element), b = probability($1.element)
                return a == b ? $0.offset < $1.offset : a > b
            }
            var slots = [unknown] + ranked.prefix(7).map(\.element)
            let left = pieces.basic(utf8Window(raw, max(0, first[0]-1500), first[0]))
            let right = pieces.basic(utf8Window(raw, last[1], min(raw.count, last[1]+1100)))
            let line = spans.map { utf8Window(raw,$0[0],$0[1]) }.joined(separator: " ")
            let utterance = pieces.basic(line)
            let idsPtr = ids.dataPointer.assumingMemoryBound(to: Int32.self)
            let numPtr = numeric.dataPointer.assumingMemoryBound(to: Float.self)
            idsPtr.update(repeating: 0, count: 8*144); numPtr.update(repeating: 0, count: 8*8)
            for (j,c) in slots.enumerated() {
                let name = c["name"] as? String, p = probability(c)
                let row = pieces.input(left: left, utterance: utterance, right: right, name: name, layout: policy.layout,
                                       evidence:evidence,a:first[0],b:last[1])
                guard row.count <= 144 else { throw AttributionError.native("Exceeded neural input width") }
                for (k,v) in row.enumerated() { idsPtr[j*144+k] = v }
                let nativeLabel = q["speaker_label"] as? String
                var features = [log(max(0.00001,p)),p,name == nil ? 1.0 : 0.0,name != nil && name == nativeLabel ? 1.0 : 0.0]
                for delta in [-1,1,-2,2] {
                    let neighbor = pos + delta
                    let near = sources.indices.contains(neighbor) ? sources[neighbor].first(where: { ($0["name"] as? String) == name }) : nil
                    features.append(near.map(probability) ?? 0)
                }
                for (k,v) in features.enumerated() { numPtr[j*8+k] = Float(v) }
            }
            let provider = try MLDictionaryFeatureProvider(dictionary: ["input_ids":ids, "numeric":numeric])
            #if PHONE_V3_VERIFY
            let tokenBytes = Data(bytes:idsPtr,count:8*144*MemoryLayout<Int32>.size)
            quotes[i]["verification_ids"] = SHA256.hash(data:tokenBytes).map { String(format:"%02x",$0) }.joined()
            quotes[i]["verification_features"] = Array(UnsafeBufferPointer(start:numPtr,count:64))
            #endif
            guard let logits = try model.prediction(from: provider).featureValue(for: "logits")?.multiArrayValue else {
                throw AttributionError.native("Missing model logits")
            }
            let scores = slots.indices.map { j in
                policy.blend * logits[j].doubleValue + (1-policy.blend) * log(max(0.00001,probability(slots[j])))
            }
            guard scores.allSatisfy(\.isFinite), let high = scores.max(), let winner = scores.firstIndex(of: high)
                else { throw AttributionError.native("Invalid model logits") }
            let scaled = scores.map { exp($0 - high) }, sum = scaled.reduce(0,+)
            var posterior = scaled.map { $0 / sum }
            var selected = winner, cutoff = policy.cutoff, basis = "contextual-reader"
            if let address = policy.address {
                let direction = address.directions(line:line,names:slots.map { $0["name"] as? String })
                if direction.contains(where:{ $0 != 0 }) {
                    let adjusted = zip(posterior,direction).map { max(0.00001,$0.0)*exp(address.strength*Double($0.1)) }
                    let scale = adjusted.reduce(0,+)
                    posterior = adjusted.map { $0/scale }
                    selected = posterior.firstIndex(of:posterior.max()!)!
                    cutoff = address.cutoff
                    basis = "context-and-address"
                }
            }
            for j in slots.indices { slots[j]["probability"] = posterior[j] }
            let owner = selected > 0 && posterior[selected] >= cutoff ? slots[selected] : nil
            quotes[i]["speaker_label"] = owner?["name"] ?? NSNull()
            quotes[i]["speaker_id"] = owner?["id"] ?? NSNull()
            quotes[i]["status"] = owner == nil ? "unknown" : "assigned"
            quotes[i]["confidence"] = posterior[selected]
            quotes[i]["unknown_probability"] = posterior[0]
            quotes[i]["confidence_basis"] = basis
            quotes[i]["candidates"] = slots
            evaluated += 1
        }
        return (evaluated,idle,paid)
    }
}
