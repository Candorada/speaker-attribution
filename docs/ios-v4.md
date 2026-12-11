# Use Phone v4 in an iOS reader

Phone v4 takes one English chapter as UTF-8 data and returns JSON with dialogue spans, speaker IDs, candidate scores, a cast and chapter-wide voice hints. The package supports iOS 16+ and macOS 13+. Inference runs locally. The first call that needs the v4 neural reader loads its compiled Core ML model.

## Install the package and weights

1. In Xcode, add `https://github.com/Candorada/speaker-attribution` under **File → Add Package Dependencies**. Use exact version `1.1.0-beta.1` for this prerelease and link the **PhoneV4** product to your target. Its Swift dependencies include the Phone v3 proposal model and the voice annotator.
2. Download `phone-v4-coreml.zip` and the checksum list from the release. On macOS, `shasum -a 256 phone-v4-coreml.zip` prints the digest for comparison. [Version 1.1.0-beta.1 release](https://github.com/Candorada/speaker-attribution/releases/tag/v1.1.0-beta.1)
3. Extract the ZIP into a directory named `phone-v4-coreml`. Add this folder to your app’s resources as a folder reference that preserves its layout, or install the extracted folder in Application Support. Core ML reads the entire compiled model directory.

```text
phone-v4-coreml/
├── SpeakerV4.mlmodelc/
├── vocab.txt
└── selection.json
```

## Scan a chapter

Create a detector once and reuse it while the book is open. The outer actor accepts the original UTF-8 bytes and manages the base speaker detector, optional reranking for each eligible line, and the chapter voice pass.

```swift
import Foundation
import PhoneV4

func openDetector() throws -> PhoneV4Detector {
    guard let directory = Bundle.main.url(forResource: "phone-v4-coreml", withExtension: nil) else {
        throw CocoaError(.fileNoSuchFile)
    }
    return try PhoneV4Detector(resourceDirectory: directory)
}

func scan(
    _ bytes: Data, detector: PhoneV4Detector, bookID: String,
    chapter: Int, previousResult: Data? = nil
) async throws -> Data {
    try await detector.attribute(
        utf8: bytes, book: bookID, chapter: chapter, previousResult: previousResult
    )
}
```

Use a stable book ID. For sequential reading, persist the complete returned JSON and pass it as `previousResult` on the next chapter. Omit history for an isolated chapter. The detector checks the book ID and previous chapter number. It also checks for valid UTF-8 before running inference. Use the same bytes when rendering spans, since newline normalization changes byte offsets.

The native API supports cancellation and can throw on thermal pressure. In an iOS reader, start from the foreground, keep the user’s place if processing is interrupted, and retry the same input after conditions improve. The v4 stage checks thermal state before each scored quote and paces longer bursts.

## Try the included command

Run from the root of the checkout after extracting the archive.

```sh
swift run -c release chapter-scan-v4 examples/sample.txt harbor-watch 1 ./phone-v4-coreml > first.json
swift run -c release chapter-scan-v4 next-chapter.txt harbor-watch 2 ./phone-v4-coreml first.json > second.json
```

The example writes one JSON document to standard output. The original `chapter-scan` command still selects Phone v3. For an example of v4’s actual output on the included synthetic chapter, see the [saved output](../examples/phone-v4/sample.json).

## Use the output

- Index `cast` by `id`. Each assigned quote has a matching `speaker_id`. An unknown has `status: "unknown"` and a null speaker ID.
- Slice the original UTF-8 bytes for every half-open interval in `quotes[].spans`. Interrupted quotations can have several intervals.
- Show `candidates` and `confidence` when reviewing an assignment. The scores express model preference. Their numeric values have not been calibrated as probabilities of correctness.
- Keep the actual narrator voice as an app setting keyed by character ID. `voice_basis`, `gender_hint`, `voice_default` and `voice_evidence` expose the model’s suggestion and its source when available. `voice_basis: "chapter-evidence"` denotes a provisional gender estimate using narration across the chapter. The evidence span represents a contributing cue. Individual pronouns may still link to the wrong character.

The JSON also carries stable book state and proposed aliases. The release includes the full field descriptions and the interrupted-span convention. [Output schema](output.md)

## Size and runtime

| Measurement | Measured value |
| --- | ---: |
| V4 neural reranker | 107,721,219 parameters |
| Both speaker neural networks | 141,010,458 parameters |
| Compiled v4 Core ML model | 108,101,175 bytes (103.10 MiB) |
| Full inference resources, including Phone v3, vocabulary, voice models and selection policy | 176,047,783 bytes (167.89 MiB) |
| Additional low-level Swift reranker in a standalone arm64 iOS release dylib build | 229,520 bytes |
| Peak process RSS for the complete pipeline on an M3 Pro | 342.28 MiB |
| Median warm wall time for a synthetic 2–3-quote mini-chapter on the M3 Pro | 0.57 s |

The v4 model stores weights in 8-bit form and computes with float16. The deployment uses the frozen v3 candidate generator and contextual model as well as v4. The resource total measures files before app signing, compression and SwiftPM bundle metadata. Final app code size depends on the linker and the libraries your app already includes.

The Mac benchmark scanned three short synthetic chapters twice in one process, including reader pacing. All 16 repeated quote groups matched the Python pipeline on spans, speaker IDs and quote-level voice hints. Physical iPhone RAM, latency and thermal behavior remain unmeasured for this prerelease.
