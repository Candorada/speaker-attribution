import Foundation
import SpeakerCore
#if canImport(CryptoKit)
import CryptoKit
#endif
#if os(iOS)
import UIKit
#endif

public enum AttributionError: Error, LocalizedError {
    case inactive, thermalPressure, invalidInput(String), missingModel, native(String)

    public var errorDescription: String? {
        switch self {
        case .inactive: return "Attribution is paused while the app is inactive."
        case .thermalPressure: return "Attribution is paused until the device cools."
        case .invalidInput(let reason), .native(let reason): return reason
        case .missingModel: return "The installed package is missing speaker.bin."
        }
    }
}

public struct AttributionResult: Sendable {
    /// Full native output, including byte spans, cast, aliases, confidences and unknowns.
    public let json: Data
    /// Pass this opaque string along with the next chapter from the same book.
    public let state: String
    public let detectedGroups: Int
    /// Time spent in the chapter service, including lazy model load and result decoding.
    public let activeSeconds: Double
}

struct Budget {
    private(set) var end: UInt64 = 0
    private(set) var active: UInt64 = 0

    mutating func record(start: UInt64, end: UInt64) {
        self.end = end
        active = end - start
    }

    func remaining(at now: UInt64, lowPower: Bool, fair: Bool) -> UInt64 {
        let multiplier = lowPower ? 49.0 : (fair ? 24.0 : 11.5)
        let rest = UInt64(ceil(Double(active) * multiplier))
        let elapsed = now >= end ? now - end : 0
        return rest > elapsed ? rest - elapsed : 0
    }
}

/// One service per process serializes native work even when several views submit requests.
public actor SpeakerAttributor {
    public static let shared = SpeakerAttributor()
    public static let maximumChapterBytes = 262_144
    private init() {}
    private var budget = Budget()
    private var weights: Data?
    private let neural = PhoneContextPass()
    private var processing = false
    /// Attribution benchmarks request the fingerprint after the timed interval.
    public func loadedModelSHA256() -> String? {
        #if canImport(CryptoKit)
        guard let weights = weights else { return nil }
        return SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
        #else
        return nil
        #endif
    }
    private struct Envelope: Decodable {
        let state: String?
        let error: String?
        let detectedGroups: Int?
        enum Keys: String, CodingKey { case state, error, quotes }
        init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: Keys.self)
            state = try values.decodeIfPresent(String.self, forKey: .state)
            error = try values.decodeIfPresent(String.self, forKey: .error)
            detectedGroups = values.contains(.quotes) ? try values.nestedUnkeyedContainer(forKey: .quotes).count : nil
        }
    }

    public func attribute(utf8 bytes: Data, book: String, chapter: Int,
                          previousState: String? = nil) async throws -> AttributionResult {
        guard bytes.count <= Self.maximumChapterBytes,
              !book.isEmpty, book.utf8.count <= 256, !book.utf8.contains(0),
              chapter > 0, chapter <= Int(Int32.max),
              (previousState?.utf8.count ?? 0) <= 65_536,
              previousState?.utf8.contains(0) != true else {
            throw AttributionError.invalidInput("Chapter, book identifier, chapter number or prior state exceeds the native input contract.")
        }
        while true {
            try Task.checkCancellation()
            #if os(iOS)
            let foreground = await MainActor.run { UIApplication.shared.applicationState == .active }
            guard foreground else { throw AttributionError.inactive }
            #endif
            #if os(iOS) || os(macOS)
            let process = ProcessInfo.processInfo
            let heat = process.thermalState
            if heat == .serious || heat == .critical { throw AttributionError.thermalPressure }
            let delay = budget.remaining(at: DispatchTime.now().uptimeNanoseconds,
                                         lowPower: process.isLowPowerModeEnabled, fair: heat == .fair)
            #else
            let delay = budget.remaining(at: DispatchTime.now().uptimeNanoseconds, lowPower: false, fair: false)
            #endif
            if processing { try await Task.sleep(nanoseconds:50_000_000); continue }
            if delay == 0 { break }
            try await Task.sleep(nanoseconds: min(delay, 1_000_000_000))
        }

        // No suspension between admission and accounting. Calls waking together recheck the debt.
        try Task.checkCancellation()
        let start = DispatchTime.now().uptimeNanoseconds
        processing = true
        var paid: UInt64 = 0
        defer { processing = false; budget.record(start:start+paid, end:DispatchTime.now().uptimeNanoseconds) }
        if weights == nil {
            guard let url = Bundle.module.url(forResource: "speaker", withExtension: "bin") else {
                throw AttributionError.missingModel
            }
            weights = try Data(contentsOf: url, options: [.mappedIfSafe])
        }
        guard let weights = weights else { throw AttributionError.missingModel }
        let rawJSON: Data = try bytes.withUnsafeBytes { input in
            try weights.withUnsafeBytes { model in
                try book.withCString { bookName in
                    try (previousState ?? "").withCString { state in
                        let ptr = input.bindMemory(to: CChar.self).baseAddress
                        // The native API accepts an empty chapter with a valid (zero-length) buffer.
                        var zero: CChar = 0
                        let output = withUnsafePointer(to: &zero) { empty in
                            sa_infer_json(ptr ?? empty, input.count, bookName, Int32(chapter), state,
                                          model.baseAddress, model.count)
                        }
                        guard let output = output else { throw AttributionError.native("Native attribution returned no result.") }
                        defer { sa_free(output) }
                        return Data(bytes: output, count: strlen(output))
                    }
                }
            }
        }
        let envelope = try JSONDecoder().decode(Envelope.self, from: rawJSON)
        if let message = envelope.error { throw AttributionError.native(message) }
        guard let state = envelope.state, let count = envelope.detectedGroups else {
            throw AttributionError.native("Native result is missing book state or quotes.")
        }
        try Task.checkCancellation()
        let revised = try await neural.attribute(bytes:bytes, native:rawJSON, owner:self)
        paid = revised.paid
        let elapsed = DispatchTime.now().uptimeNanoseconds - start - revised.idle
        return AttributionResult(json: revised.json, state: state, detectedGroups: count, activeSeconds: Double(elapsed) / 1e9)
    }
}
