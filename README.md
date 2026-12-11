# Chapter Speaker Attribution

**Phone v3 · Context** takes the original bytes of an English chapter and returns the cast and the speaker of each detected quotation. Every line carries exact UTF-8 byte spans, a character ID or an explicit unknown, a confidence score, and the ranked candidates. An optional second pass, **Chapter voices v2**, links gendered wording to characters and suggests revisable voice defaults. Both passes run offline.

Use `main` to integrate stable Phone v3. The model archive documents the desktop MiniBERT rankers, rules, local language-model experiments, and earlier phone models. [Model archive](https://github.com/Candorada/speaker-attribution/tree/other-models) · [Phone v3 downloads](https://github.com/Candorada/speaker-attribution/releases/tag/v1.0.0)

**Phone v4 beta** matched the exact spans and speaker on 126/138 quotes across seven held-out chapters, compared with 125/138 for v3. On 133 quotes with clear voice evidence, it matched both speaker and voice hint on 110, up from 96. Its full inference resources occupy 167.89 MiB. [Phone v4 integration and preview](https://github.com/Candorada/speaker-attribution/tree/phone-v4) · [Evaluation](https://github.com/Candorada/speaker-attribution/blob/v1.1.0-beta.1/docs/results-v4.md) · [Beta downloads](https://github.com/Candorada/speaker-attribution/releases/tag/v1.1.0-beta.1)

## What goes into your app

| Phone v3 release | Measured size or count |
|---|---:|
| Contextual MiniLM neural ranker | 33,289,239 parameters |
| Whole stack including native and voice models | 33,320,635 learned numeric values by the counting convention in the footprint report |
| Speaker assets, including compiled FP16 Core ML, vocabulary, native weights and policy | 66,822,274 bytes |
| Optional voice-library assets, including the name resource | 901,921 bytes |
| **All model and inference resources** | **67,724,195 bytes (64.59 MiB)** |
| Stripped arm64 iOS example executable linking both libraries | 787,792 bytes (0.75 MiB) |
| Example executable plus built resource bundles | 68,513,379 bytes (65.34 MiB) |
| Peak memory, fresh M3 Pro process, explicit-only / neural example | 12.8 MiB / 199.4 MiB |

For initial memory planning, the neural path reached about **200 MiB process RSS** in the measured Apple Silicon host. A device, sequence of chapters, or host app may differ. After Core ML caches warmed, fresh processes running the small neural example peaked at 44.7–44.8 MiB. The native-only example skipped the neural model. Core ML and the Swift system libraries are provided by the OS. There is no physical A-series measurement for this combined release. [Size breakdown, counting rules and measurements](docs/footprint.md)

## Integrate on iOS

Add this repository URL in **Xcode → File → Add Package Dependencies**, select version `1.0.0`, and link `SpeakerAttribution`. Also link `BookVoiceHints` for voices. The deployment targets are iOS 16+ and macOS 13+. The package contains the compiled Core ML weights and runs with no model downloads.

```swift
import Foundation
import SpeakerAttribution
import BookVoiceHints

func scanChapter(_ bytes: Data, book: String, chapter: Int,
                 previousSpeakerState: String?, previousVoiceResult: Data?,
                 voices: BookVoiceAnnotator) async throws -> (json: Data, speakerState: String) {
    let attribution = try await SpeakerAttributor.shared.attribute(
        utf8: bytes, book: book, chapter: chapter, previousState: previousSpeakerState
    )
    let json = try voices.annotate(
        text: String(decoding: bytes, as: UTF8.self), result: attribution.json,
        previousState: previousVoiceResult, chapterReview: true
    )
    return (json, attribution.state)
}
```

Create the annotator once with `try BookVoiceAnnotator()`. Pass two `nil` states for a standalone chapter. For the next consecutive chapter in the same book, pass the saved `speakerState` and the previous enriched JSON. Keep the synchronous voice pass off the main thread. The actor handles serialization and the speaker service's duty budget. [Integration guide](docs/ios.md) · [Complete client](examples/ChapterScan/main.swift)

## Run a chapter

From a checkout on a Mac with Xcode selected, this command writes the enriched JSON for the included original passage.

```sh
swift run -c release chapter-scan examples/sample.txt harbor-watch 1 > chapter.json
```

Windows users can build the included C++17 library and run the Python reference with the FP32 checkpoint. It uses the same candidate limits, model, span convention and voice policy. The reference also shows how to implement the Core ML host logic on another platform. [Desktop instructions](docs/desktop.md) · [JSON contract and evidence](docs/output.md)

## How it works

1. The native reader finds dialogue, thoughts and system messages. It proposes cast members and distinguishes a speaker tag from someone addressed in a line. Its candidate set includes unknown.
2. Ambiguous speech can invoke a fine-tuned, 12-layer MiniLM ranker. It reads surrounding paragraphs, a matching narrative passage and recent turn probabilities. Each group has up to seven named candidates plus unknown. The host combines neural and native scores and applies the selected threshold.
3. Chapter review links narrative pronouns and descriptions to cast IDs. A quote can use evidence later in the same chapter. A probable pronoun link exposes its source bytes. An estimate pooled from chapter context exposes its basis without a single cited word. Your app chooses the actual playback voice and can keep a user's override under the character ID.

## How well it works

On 28 held-out chapters of *Shadow Slave*, Phone v3 matched the saved editorial reference on **422/448** known-speaker utterances (94.20%), compared with 394/448 for Phone v2. A match required the exact spans, utterance kind and speaker. Across 458 emitted groups it assigned names to 447. Exact quote detection precision was 99.34% and recall was 100%. The correct speaker appeared in the candidate list on 444/448 evaluable groups. The references were AI editorial readings, and these numbers describe this author's test chapters.

In a separate chapter-only diagnostic on 12 chapters, **20/24** sampled quotes had both the correct speaker and voice hint. Two had a wrong speaker and two had an unresolved hint. Of 96 sampled narration pronouns, 25 were assigned to the reference character and 71 remained unresolved. These reference readings also await independent human verification. [Evaluation details](docs/evaluation.md)

On four PDNC novels by other authors, exact span-group and speaker matches fell to **561/3,714 (15.1%)**. Interrupted quotations accounted for many misses. [Cross-author results](docs/evaluation.md#other-authors)

## Speaker review preview

The original sample has five dialogue groups and six highlighted spans. Oren's interrupted quotation has two spans under one speaker ID. The preview also preserves a cast-discovery error. The model proposed the word “Beyond” as a character. Open the HTML locally to inspect quotes, speaker scores and voice evidence. GitHub displays the source when you browse the HTML file directly. [Download the standalone HTML](https://github.com/Candorada/speaker-attribution/releases/download/v1.0.0/speaker-review.html) · [Original chapter](examples/sample.txt) · [Model output](examples/sample.json)

[![Speaker review of the original harbor passage, with color-coded quotes and the inferred cast](examples/speaker-review.png)](examples/speaker-review.html)
