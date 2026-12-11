# BookVoiceHints

This offline Swift library adds voice suggestions to an attributed English chapter. It reads the chapter's UTF-8 bytes, the speaker reader's existing cast and quote records, and optional state from the immediately preceding chapter of the same book. Its deployment target is iOS 16 or macOS 13.

Add this directory as a local Swift package in Xcode and link the `BookVoiceHints` library. Create one annotator and reuse it while reading. The speaker reader returns `Data` in its `json` field.

```swift
import BookVoiceHints

let voices = try BookVoiceAnnotator()
let enriched = try voices.annotate(
    text: chapterText,
    result: attribution.json,
    previousState: previousVoiceJSON
)
```

Pass `nil` for the first chapter. For the next consecutive chapter pass the preceding enriched result, or serialize just its `voice_state` object and pass that. The chapter digest protects the UTF-8 evidence offsets. Run this work off the UI thread.

For a complete chapter scan, pass `chapterReview: true` to `annotate`. Every quote then uses voice evidence through the end of the chapter, including a cue after the dialogue. With the default `chapterReview: false`, each quote uses the evidence available by the end of its final span. Cast entries always include evidence through the end of the chapter. The `voice_evidence` object carries the chapter and half-open UTF-8 byte interval for the cue. A `they-default` basis marks the reader's provisional male voice preference. A `null` gender hint carries no character-gender assertion. Prioritize a user's saved voice for the stable character ID when choosing a synthesized voice.

Chapter review can also suggest a provisional voice from associations between a named character and nearby pronouns in narration. A `probable-pronoun` result includes the byte span of a pronoun the literary model links to the character. A `chapter-context` result uses aggregate evidence. These results include a model score in `voice_confidence`, and `voice_context` gives the number of cues and name mentions when aggregate evidence supports the estimate. Both types of estimate apply within the scanned chapter.

Use `BookVoiceAnnotator(useNameHints: true)` to allow a multilingual name or nickname hint when the text gives no answer. The optional lookup takes a single given name or nickname. Unresolved names keep a neutral voice. To use the name model alone:

```swift
let names = try NameVoiceHints()
let suggestion = names.hint(for: "Cassie")
```

From the package directory on a Mac with Xcode, run `swift test -c release` to check the real models on consecutive synthetic chapters. The tests cover the first-person update, reading order, optional name fallback and rejection of unrelated history. The data sources and redistribution notices are in [Licenses](Licenses/).
