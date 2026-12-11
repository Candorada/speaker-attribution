# Add speaker attribution to an iOS reader

The package runs offline on iOS 16+ and macOS 13+. The input is one English chapter in its original UTF-8 bytes. The two library products run in the same process. `SpeakerAttribution` finds dialogue, characters and candidate speakers. `BookVoiceHints` adds pronoun links and voice suggestions. Your app chooses the actual playback voice.

## Install

In Xcode, choose **File → Add Package Dependencies**, enter `https://github.com/Candorada/speaker-attribution`, and add **SpeakerAttribution** and **BookVoiceHints** to the app target. Select the `main` branch to follow current development, or pin the commit used for a release. Xcode bundles the native forest, vocabulary, compiled Core ML ranker and selected library resources automatically. The source checkout also works as a local package. Building requires an Apple SDK with Swift 5.9 or later and Core ML. [Package manifest](../Package.swift)

## Scan a chapter

Keep one reader per book or maintain an explicit pair of state values per book. Run inference outside your UI actor. The example uses its own actor to serialize review work. A standalone scan starts with both states set to `nil`.

```swift
import Foundation
import SpeakerAttribution
import BookVoiceHints

actor ChapterReader {
    private let voices: BookVoiceAnnotator

    init() throws {
        voices = try BookVoiceAnnotator()
    }

    func scan(_ bytes: Data, bookID: String, chapter: Int,
              previousSpeakerState: String? = nil,
              previousVoiceResult: Data? = nil) async throws
              -> (review: Data, nextSpeakerState: String) {
        let text = String(decoding: bytes, as: UTF8.self)
        guard text.utf8.elementsEqual(bytes) else {
            throw CocoaError(.fileReadInapplicableStringEncoding)
        }
        let speaker = try await SpeakerAttributor.shared.attribute(
            utf8: bytes, book: bookID, chapter: chapter,
            previousState: previousSpeakerState
        )
        let review = try voices.annotate(
            text: text, result: speaker.json, previousState: previousVoiceResult,
            chapterReview: true
        )
        return (review, speaker.state)
    }
}
```

Save the returned `review` and `nextSpeakerState` together with the source chapter number and book ID. For the next consecutive chapter, pass those exact values back. For random access, load the state saved after the preceding chapter or scan in isolation. Use a stable, opaque ID for each book. A reader can also call `SpeakerAttributor.shared.attribute` alone and consume `speaker.json`.

With `chapterReview: true`, evidence from later in the current chapter can inform an earlier quote. The default `false` supports chronological voice decisions for playback. Tentative chapter-only links stay out of durable voice history. A user-selected voice keyed by the stable cast ID can override the suggested default. The optional `BookVoiceAnnotator(useNameHints: true)` enables provisional name/nickname evidence.

## Consume the JSON

| Field | App behavior |
|---|---|
| `book`, `chapter`, `source_sha256` | Bind cached predictions to the exact source bytes and book. |
| `cast[].id`, `.name`, `.aliases` | Use the ID for storage and the name for display. Separately inferred alias IDs can persist when the text gives ambiguous evidence. |
| `proposed_aliases` | Present suggestions for review before merging character records. |
| `quotes[].id`, `.kind`, `.spans` | Render each interval in the group. Kinds include `speech`, `thought` and `system`. |
| `status`, `speaker_id`, `speaker_label` on a quote | A named assignment has `status: "assigned"`. Route `"unknown"` and a null ID to your fallback. |
| `confidence`, `confidence_basis`, `unknown_probability`, `candidates` | Show the decision method and ranked candidate scores. Treat confidence as a model score. |
| `voice_default`, `gender_hint`, `voice_basis`, `voice_provisional` | Available on enriched quotes and cast entries. `voice_default` selects a suggested playback category. A `they-default` is provisional and can have a null gender hint. |
| `voice_evidence`, `voice_events` | Cite the source term and linked character when present. A `chapter-context` estimate pools narration and has no individual evidence pointer. |
| `state`, `voice_state` | The first is an opaque string. The second is a JSON object. The annotator accepts the previous enriched JSON or its serialized `voice_state` object. |

Spans are half-open UTF-8 byte intervals. They exclude the outer quotation delimiters. Preserve the bytes provided to inference, including line endings, Unicode normalization and whitespace. Map byte boundaries into the original text or decode the bytes directly:

```swift
func textForSpan(_ bounds: [Int], in source: Data) -> String? {
    guard bounds.count == 2, bounds[0] >= 0, bounds[0] < bounds[1],
          bounds[1] <= source.count else { return nil }
    let bytes = source.subdata(in: bounds[0]..<bounds[1])
    let text = String(decoding: bytes, as: UTF8.self)
    return text.utf8.elementsEqual(bytes) ? text : nil
}
```

Scan a chapter before splitting it for display. Pass each interrupted quote's spans to the renderer in source order. The selected speaker label and zero or more aliases are produced from the text and model features. The native ensemble includes 37 name-prior entries per head for its training book, applied when the supplied book ID equals the embedded training-book key. New books use the unseen-name features and candidates inferred from their text. [Native model reader](../Packages/SpeakerAttribution/Sources/SpeakerCore/Model.cpp)

## Handle scheduling and errors

- On iOS, submit work while the app is active. The shared actor serializes requests. When thermal pressure reaches serious or critical it can throw `AttributionError.thermalPressure`. Retry after a thermal-state change. Retry `.inactive` after the app returns to the foreground.
- Long runs deliberately pause between chapters and during extended neural passes. These waits grow under Low Power Mode and fair thermal pressure. Use the async API, cancel abandoned tasks, and cache completed results. The fixed idle schedule and the OS determine observed wall time.
- Validate decoded UTF-8 and keep each input at or below 262,144 bytes. Use chapter numbers from 1 through `Int32.max`, nonempty book IDs of at most 256 UTF-8 bytes, and preceding native state of at most 65,536 bytes. The native parser also limits paragraphs to 4,096, events to 2,048 and candidate identities to 256 per chapter. Surface its error if a chapter exceeds an input limit.
- Store complete results only after both stages succeed. Invalidate cached records when the source digest or model release changes. Keep separate caches for isolated and sequential reading.

## Run the example outside an app

On a Mac with Xcode selected, run from the checkout:

```sh
swift test -c release
swift run -c release chapter-scan chapter-01.txt my-book 1 > chapter-01.json
swift run -c release chapter-scan chapter-02.txt my-book 2 chapter-01.json > chapter-02.json
```

The executable checks input encoding and chapter continuity, runs both stages, and writes review JSON to standard output. [Example source](../examples/ChapterScan/main.swift) · [Footprint](footprint.md) · [Speaker API](../Packages/SpeakerAttribution/Sources/SpeakerAttribution/SpeakerAttributor.swift) · [Voice API](../Packages/BookVoiceHints/Sources/BookVoiceHints/BookVoiceAnnotator.swift)
