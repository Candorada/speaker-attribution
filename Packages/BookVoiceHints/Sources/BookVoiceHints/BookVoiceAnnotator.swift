import Foundation
import CryptoKit

/// Enriches a speaker-attribution chapter with provisional voice defaults and reader-time evidence.
public struct BookVoiceAnnotator {
    public enum InputError: Error { case missingResource(String), chapter, sourceDigest, history, evidence }
    private let names: NameVoiceHints?
    private let roles: RoleAttribution
    private let pronouns: PronounCoreference
    private static let stateFormat = "book-voice-state/v1"

    public init(useNameHints: Bool = false) throws {
        func asset(_ name: String) throws -> URL {
            guard let url = Bundle.module.url(forResource: name, withExtension: "json") else {
                throw InputError.missingResource(name)
            }
            return url
        }
        names = useNameHints ? try NameVoiceHints() : nil
        roles = try RoleAttribution(modelURL: asset("role-model"))
        pronouns = try PronounCoreference()
    }

    /// Accepts raw UTF-8 chapter text, the corresponding speaker reader JSON, and optional previous
    /// result or `voice_state` JSON. Reuse an annotator for sequential chapters of a book.
    public func annotate(text: String, result: Data, previousState: Data? = nil, chapterReview: Bool = false) throws -> Data {
        guard var chapterOutput = try JSONSerialization.jsonObject(with: result) as? [String: Any],
              let book = chapterOutput["book"] as? String, let chapter = chapterOutput["chapter"] as? Int,
              let cast = chapterOutput["cast"] as? [[String: Any]],
              let quotes = (chapterOutput["quotes"] ?? chapterOutput["rows"]) as? [[String: Any]]
        else { throw InputError.chapter }
        let bytes = Data(text.utf8)
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        if let sourceDigest = chapterOutput["source_sha256"], sourceDigest as? String != digest {
            throw InputError.sourceDigest
        }
        var people: [String: Person] = [:]
        if let previousState {
            guard let previous = try JSONSerialization.jsonObject(with: previousState) as? [String: Any] else {
                throw InputError.history
            }
            let object = previous["voice_state"] ?? previous
            let state = try JSONDecoder().decode(BookState.self, from: JSONSerialization.data(withJSONObject: object))
            guard state.format == Self.stateFormat, state.book == book, state.chapter == chapter - 1 else {
                throw InputError.history
            }
            people = state.people
        }
        var hints: [String: NameVoiceHint] = [:], ids = Set<String>()
        for person in cast {
            guard let id = person["id"] as? String, let name = person["name"] as? String else { throw InputError.chapter }
            ids.insert(id)
            if people[id] == nil { people[id] = Person() }
            hints[id] = names?.hint(for: name)
        }
        let roleEvents = try roles.evidence(text: text, cast: cast, quotes: quotes)
        let narration = pronouns.analyze(text: text, cast: cast, quotes: quotes, chapterReview: chapterReview)
        var sortedEvents: [Event] = [], positions: [EventKey: Int] = [:]
        for raw in narration.events + roleEvents {
            let event = try Event(raw, byteCount: bytes.count)
            guard ids.contains(event.key.id) else { throw InputError.evidence }
            if let index = positions[event.key] {
                if event.score > sortedEvents[index].score { sortedEvents[index] = event }
            } else {
                positions[event.key] = sortedEvents.count
                sortedEvents.append(event)
            }
        }
        func chronological(_ a:Event,_ b:Event) -> Bool {
            (a.availableAt, a.key.end, a.key.start, a.key.id) < (b.availableAt, b.key.end, b.key.start, b.key.id)
        }
        var probable = sortedEvents.filter(\.provisional)
        sortedEvents.removeAll(where: \.provisional)
        sortedEvents.sort(by: chronological)
        var cursor = 0
        func consume(until byte: Int) throws {
            while cursor < sortedEvents.count, sortedEvents[cursor].availableAt <= byte {
                let event = sortedEvents[cursor]
                try people[event.key.id, default: Person()].observe(event, chapter: chapter)
                cursor += 1
            }
        }
        var enrichedQuotes = quotes
        let quoteEnds = try quotes.map { row -> Int in
            guard let spans = row["spans"] as? [[Int]], let end = spans.last?.last else { throw InputError.chapter }
            return end
        }
        func voice(for speaker: String?) -> [String:Any] {
            (speaker.flatMap { people[$0] } ?? Person()).decision(hint: speaker.flatMap { hints[$0] })
        }
        for i in quotes.indices.sorted(by: { quoteEnds[$0] < quoteEnds[$1] }) {
            try consume(until: quoteEnds[i])
            let speaker = quotes[i]["speaker_id"] as? String
            let decision = voice(for: speaker)
            enrichedQuotes[i].merge(decision) { _, value in value }
        }
        try consume(until: bytes.count)
        var decisions = Dictionary(uniqueKeysWithValues: ids.map { ($0,voice(for:$0)) })
        if chapterReview {
            let directSpans = Set(sortedEvents.map { $0.key.start..<$0.key.end })
            probable.removeAll { event in
                let decision=decisions[event.key.id]!, gender=decision["gender_hint"] as? String
                return directSpans.contains(event.key.start..<event.key.end) ||
                    (gender != nil && gender != event.key.form) ||
                    ["conflicting-text","they-default"].contains(decision["voice_basis"] as? String ?? "")
            }
            var best: [String:[String:Event]] = [:]
            for e in probable where e.score > (best[e.key.id]?[e.key.form]?.score ?? -1) {
                best[e.key.id,default: [:]][e.key.form] = e
            }
            for id in narration.eligible {
                guard let base = decisions[id], let basis = base["voice_basis"] as? String,
                      ["unresolved","known-name","nickname","spelling"].contains(basis) else { continue }
                let estimate = narration.estimates[id], options = best[id] ?? [:]
                let form: String
                if let guess = estimate?["gender_hint"] as? String { form = guess }
                else if options.count == 1, let cue=options.values.first, cue.score >= 0.90 { form = cue.key.form }
                else { continue }
                if let cue = options[form] {
                    var decision: [String:Any] = ["voice_default":form,"gender_hint":form,"voice_basis":"probable-pronoun",
                        "voice_provisional":true,"voice_confidence":cue.score,"voice_evidence":cue.citation(chapter).json]
                    decision["voice_context"] = estimate?["voice_context"]
                    decisions[id] = decision
                } else if let estimate { decisions[id] = estimate }
            }
            var first: [String:[String:Citation]] = [:]
            for event in sortedEvents {
                if people[event.key.id]?.declared.isEmpty == false && !event.declared { continue }
                if first[event.key.id]?[event.key.form] == nil {
                    first[event.key.id,default: [:]][event.key.form] = event.citation(chapter)
                }
            }
            for i in enrichedQuotes.indices {
                guard let id=enrichedQuotes[i]["speaker_id"] as? String, let final=decisions[id] else { continue }
                let basis=final["voice_basis"] as? String, form=final["gender_hint"] as? String
                if enrichedQuotes[i]["voice_basis"] as? String == basis && enrichedQuotes[i]["gender_hint"] as? String == form { continue }
                enrichedQuotes[i].merge(final) { _,value in value }
                if basis == "text", let form, let cue=first[id]?[form] { enrichedQuotes[i]["voice_evidence"] = cue.json }
            }
        }
        let enrichedCast = try cast.map { row -> [String: Any] in
            guard let id = row["id"] as? String, let decision=decisions[id] else { throw InputError.chapter }
            return row.merging(decision) { _, value in value }
        }
        let state = BookState(format: Self.stateFormat, book: book, chapter: chapter, source_sha256: digest, people: people)
        chapterOutput["voice_state"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(state))
        chapterOutput["cast"] = enrichedCast
        chapterOutput["quotes"] = enrichedQuotes
        chapterOutput["voice_events"] = (sortedEvents+probable).sorted(by: chronological).map(\.raw)
        chapterOutput["voice_revision"] = "chapter-voices/v2"
        return try JSONSerialization.data(withJSONObject: chapterOutput)
    }

    private struct BookState: Codable {
        let format: String
        let book: String
        let chapter: Int
        let source_sha256: String
        let people: [String: Person]
    }

    private struct EventKey: Hashable {
        let id: String
        let start: Int
        let end: Int
        let form: String
    }

    private struct Event {
        let key: EventKey
        let availableAt: Int
        let score: Double
        let reason: String
        let raw: [String: Any]
        var provisional: Bool { reason == "learned-literary-coreference" || reason == "learned-discourse-coreference" }
        var declared: Bool { ["self-pronouns", "declared-pronouns", "self-declared-pronouns"].contains(reason) }
        func citation(_ chapter: Int) -> Citation {
            Citation(chapter:chapter,start:key.start,end:key.end,reason:reason,form:key.form)
        }

        init(_ raw: [String: Any], byteCount: Int) throws {
            guard let id = raw["character_id"] as? String, let form = raw["form"] as? String,
                  let a = raw["start"] as? Int, let b = raw["end"] as? Int,
                  let reason = raw["reason"] as? String, let score = raw["score"] as? Double else { throw InputError.evidence }
            let available = (raw["available_at"] as? Int) ?? b
            guard 0 <= a, a < b, b <= available, available <= byteCount else { throw InputError.evidence }
            key = EventKey(id: id, start: a, end: b, form: form)
            availableAt = available
            self.reason = reason
            self.score = score
            self.raw = raw
        }
    }

    private struct Citation: Codable {
        let chapter: Int, start: Int, end: Int
        let reason: String, form: String
        var json: [String: Any] { ["chapter": chapter, "start": start, "end": end, "reason": reason, "form": form] }
    }

    private struct Person: Codable {
        var counts: [String: Int] = [:]
        var declared: [String: Int] = [:]
        var they = false
        var latest: [String: Citation]?

        mutating func observe(_ event: Event, chapter: Int) throws {
            let form = event.key.form
            switch form {
            case "they": they = true
            case "male", "female", "nonbinary":
                counts[form, default: 0] += 1
                if event.declared {
                    declared[form, default: 0] += 1
                }
            default: throw InputError.evidence
            }
            if latest == nil { latest = [:] }
            latest?[form] = event.citation(chapter)
        }

        func decision(hint: NameVoiceHint?) -> [String: Any] {
            func fields(_ voice: String, _ gender: String?, _ basis: String, _ provisional: Bool,
                        _ evidence: Citation? = nil) -> [String: Any] {
                ["voice_default": voice, "gender_hint": gender as Any? ?? NSNull(), "voice_basis": basis,
                 "voice_provisional": provisional, "voice_evidence": evidence?.json as Any? ?? NSNull()]
            }
            let known = declared.isEmpty ? counts : declared
            let ranked = known.sorted { $0.value > $1.value }
            if let best = ranked.first,
               known.count == 1 || (declared.isEmpty && best.value >= 3 * ranked.dropFirst().reduce(0) { $0 + $1.value }) {
                let form = best.key
                if form == "nonbinary" {
                    return fields(they ? "male" : "neutral", form, they ? "they-default" : "text", they, latest?[form])
                }
                return fields(form, form, "text", false, latest?[form])
            }
            if known.count > 1 { return fields("neutral", nil, "conflicting-text", true) }
            if they { return fields("male", nil, "they-default", true, latest?["they"]) }
            if let hint, hint.voice != .neutral { return fields(hint.voice.rawValue, nil, hint.source.rawValue, true) }
            return fields("neutral", nil, "unresolved", true)
        }
    }
}
