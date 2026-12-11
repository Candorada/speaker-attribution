import XCTest
import BookVoiceHints

final class BookVoiceHintsTests: XCTestCase {
    private let people = [["id": "n", "name": "Néri"], ["id": "s", "name": "Sol"], ["id": "v", "name": "Vale"]]

    private func chapter(_ number: Int, _ text: String, _ lines: [(String, String)]) throws -> Data {
        let rows: [[String: Any]] = try lines.map { line, owner in
            let range = try XCTUnwrap(Data(text.utf8).range(of: Data(line.utf8)))
            return ["spans": [[range.lowerBound, range.upperBound]], "kind": "speech", "speaker_id": owner]
        }
        return try JSONSerialization.data(withJSONObject: ["chapter": number, "book": "fixture", "cast": people, "quotes": rows])
    }

    func testContextAccumulatesInReadingOrderAcrossChapters() throws {
        let reader = try BookVoiceAnnotator()
        let text1 = "Vale uses they/them. “Lead on.” Néri uses she/her. Sol uses he/him."
        let first = try reader.annotate(text: text1, result: chapter(1, text1, [("Lead on.", "v")]))
        let obj1 = try XCTUnwrap(JSONSerialization.jsonObject(with: first) as? [String: Any])
        let cast1 = try XCTUnwrap(obj1["cast"] as? [[String: Any]])
        XCTAssertEqual(cast1.compactMap { $0["voice_default"] as? String }, ["female", "male", "male"])
        XCTAssertEqual(cast1[2]["voice_basis"] as? String, "they-default")
        XCTAssertTrue(cast1[2]["gender_hint"] is NSNull)

        let text2 = "“Wait.” Vale paused. “I use she/her.”"
        let input = try chapter(2, text2, [("Wait.", "v"), ("I use she/her.", "v")])
        let second = try reader.annotate(text: text2, result: input, previousState: first)
        let obj2 = try XCTUnwrap(JSONSerialization.jsonObject(with: second) as? [String: Any])
        let quotes = try XCTUnwrap(obj2["quotes"] as? [[String: Any]])
        XCTAssertEqual(quotes.compactMap { $0["voice_default"] as? String }, ["male", "female"])
        XCTAssertEqual(quotes.compactMap { $0["voice_basis"] as? String }, ["they-default", "text"])
        XCTAssertNotNil((quotes[1]["voice_evidence"] as? [String: Any])?["start"])
        XCTAssertThrowsError(try reader.annotate(text: text2, result: input, previousState: second))
    }

    func testNameEvidenceIsOptionalAndUnknownStaysNeutral() throws {
        let reader = try NameVoiceHints()
        XCTAssertEqual(reader.hint(for: "X9-?").voice, .neutral)
        XCTAssertEqual(reader.hint(for: "X9-?").source, .unknown)
        let text = "“Welcome.”"
        let document = try JSONSerialization.data(withJSONObject: [
            "book": "fixture", "chapter": 1, "cast": [["id": "c", "name": "Cassie"]],
            "quotes": [["kind": "speech", "speaker_id": "c", "spans": [[3, 11]]]]
        ])
        let result = try BookVoiceAnnotator().annotate(text: text, result: document)
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: result) as? [String: Any])
        let cast = try XCTUnwrap(obj["cast"] as? [[String: Any]])
        XCTAssertEqual(cast[0]["voice_default"] as? String, "neutral")
    }

    func testNamedTraineeAcrossAnExchange() throws {
        let reader = try PronounCoreference()
        let text = "He had been training Néri.\n\n“Already?”\n\nShe was looking at him."
        let events = reader.evidence(text: text, cast: people, quotes: [])
        let cue = try XCTUnwrap(Data(text.utf8).range(of: Data("She".utf8)))
        let event = try XCTUnwrap(events.first { $0["start"] as? Int == cue.lowerBound })
        XCTAssertEqual(event["character_id"] as? String, "n")
        XCTAssertEqual(event["form"] as? String, "female")
        XCTAssertEqual(event["end"] as? Int, cue.upperBound)
        XCTAssertFalse(events.contains { $0["form"] as? String == "male" })
        let crowded = text.replacingOccurrences(of: "Already?", with: "Already, Sol?")
        XCTAssertTrue(reader.evidence(text: crowded, cast: people, quotes: []).isEmpty)
    }

    func testChapterReviewCanUseALaterCue() throws {
        let reader = try BookVoiceAnnotator()
        let text = "“Wait.” Néri uses she/her."
        let input = try chapter(1, text, [("Wait.", "n")])
        for (review, expected) in [(false, "neutral"), (true, "female")] {
            let result = try reader.annotate(text: text, result: input, chapterReview: review)
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: result) as? [String: Any])
            let quotes = try XCTUnwrap(obj["quotes"] as? [[String: Any]])
            XCTAssertEqual(quotes[0]["voice_default"] as? String, expected)
            if review {
                let evidence = try XCTUnwrap(quotes[0]["voice_evidence"] as? [String: Any])
                let cue = try XCTUnwrap(Data(text.utf8).range(of: Data("she".utf8)))
                XCTAssertEqual(evidence["start"] as? Int, cue.lowerBound)
            }
        }
    }

    func testChapterContextUsesRepeatedCuesAndKeepsTheirOwnershipOpen() throws {
        let reader = try BookVoiceAnnotator()
        for (pronoun, form) in [("He","male"),("She","female")] {
            let text = "Vale carried a box. \(pronoun) put it away. Vale collected a parcel. \(pronoun) sorted it. “All done.”"
            let input = try chapter(1, text, [("All done.", "v")])
            let output = try reader.annotate(text: text, result: input, chapterReview: true)
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: output) as? [String:Any])
            let quote = try XCTUnwrap((obj["quotes"] as? [[String:Any]])?.first)
            XCTAssertEqual(quote["voice_basis"] as? String, "probable-pronoun")
            XCTAssertEqual(quote["voice_default"] as? String, form)
            XCTAssertEqual(quote["voice_provisional"] as? Bool, true)
            XCTAssertEqual((quote["voice_context"] as? [String:Int])?["cue_count"], 2)
            let cue = try XCTUnwrap(quote["voice_evidence"] as? [String:Any])
            XCTAssertTrue(["learned-literary-coreference","learned-discourse-coreference"].contains(cue["reason"] as? String ?? ""))
            let state = try XCTUnwrap(obj["voice_state"] as? [String:Any])
            let people = try XCTUnwrap(state["people"] as? [String:[String:Any]])
            XCTAssertTrue((people["v"]?["counts"] as? [String:Int])?.isEmpty == true)
        }
    }

    func testSceneLinksOnlyExtendNarrationInChapterReview() throws {
        let reader = try PronounCoreference()
        let text = "Vale raised his arm. He took the bag. “He left.” He pulled it closer. He glanced outside."
        let raw = Data(text.utf8), dialog = try XCTUnwrap(raw.range(of: Data("He left.".utf8)))
        for review in [false,true] {
            let events = reader.evidence(text:text,cast:people,quotes:[],chapterReview:review)
            let scene = events.filter { $0["reason"] as? String == "learned-discourse-coreference" }
            XCTAssertEqual(scene.isEmpty,!review)
            for event in scene {
                XCTAssertEqual(event["character_id"] as? String,"v")
                XCTAssertFalse(dialog.contains(try XCTUnwrap(event["start"] as? Int)))
                XCTAssertEqual(event["available_at"] as? Int,raw.count)
            }
        }
    }
}
