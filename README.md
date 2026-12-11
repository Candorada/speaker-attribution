# Phone v4 speaker attribution

Phone v4 analyzes English narrative offline. Give it the original UTF-8 bytes of a chapter to get exact dialogue spans, a book-scoped cast, speaker IDs, candidate scores and explicit unknowns. A second pass links gendered wording in the narration to characters and can attach a voice hint and evidence range to a quote. The app chooses the playback voice.

This is the experimental Phone v4 branch. In the seven-chapter evaluation it gained one correct speaker over v3 and fourteen correct speaker-and-voice pairs on the subset with clear voice evidence. [Stable Phone v3](https://github.com/Candorada/speaker-attribution/tree/main) · [Other models](https://github.com/Candorada/speaker-attribution/tree/other-models) · [Download Phone v4](https://github.com/Candorada/speaker-attribution/releases/tag/v1.1.0-beta.1)

## Run it on Apple

Add this repository to Xcode at exact version `1.1.0-beta.1` and link the `PhoneV4` product. Download `phone-v4-coreml.zip` from the prerelease, extract it, and add its compiled model directory, vocabulary and selection file to your app resources. The package supplies the underlying v3 detector and voice resources. The deployment targets are iOS 16+ and macOS 13+. [Swift integration, resource layout and JSON output](docs/ios-v4.md)

From a checkout of this branch on a Mac, scan the included example using the extracted resource directory.

```sh
swift run -c release chapter-scan-v4 examples/sample.txt harbor-watch 1 /path/to/phone-v4-coreml > chapter.json
```

For Windows or Linux, the Python reference uses the C++ detector with the PyTorch models. The additional ranker also ships in ONNX format. [Desktop chapter command](docs/desktop-v4.md) · [Ranker model card](reference/phone_v4/README.md)

## Size and speed

| Measurement | Phone v4 |
|---|---:|
| Additional BERT ranker | 107,721,219 neural parameters |
| Both neural speaker stages combined | **141,010,458 neural parameters** |
| Additional compiled Core ML ranker | 108,101,175 bytes (103.10 MiB) |
| Full inference resources, including voices | **176,047,783 bytes (167.89 MiB)** |
| Additional arm64 iOS Swift wrapper, standalone build | 229,520 bytes |
| Full process peak RAM on M3 Pro | **342.28 MiB RSS** |
| Warm median on M3 Pro, three synthetic chapters of 2–3 quote groups | 0.567 seconds per chapter |

The wrapper size excludes the v3 executable code, host app and system frameworks. The M3 Pro benchmark ran each mini-chapter twice. All 16 outputs matched the Python reference on spans, speaker IDs and voice hints. A physical iPhone timing and memory measurement is still open. [Measurement data](docs/evaluation-v4.json)

## Accuracy

One dialogue-rich held-out chapter from each of seven volumes received an independent AI editorial reading. A speaker counted as correct only when the model also detected the exact quote spans. Voice scoring used a separate subset of lines with chapter-local evidence.

| Outcome | Phone v3 | Phone v4 | Qwen 9B comparison |
|---|---:|---:|---:|
| Exact spans and correct speaker | 125/138 | **126/138** | 137/138 |
| Untagged speech | 71/82 | **72/82** | 81/82 |
| Lines in sustained speeches | 13/19 | **14/19** | 19/19 |
| Exact speaker and voice hint on checkable lines | 96/133 | **110/133** | Unmeasured |

The correct speaker was among v4’s candidates for all 136 clear utterances it detected with exact spans. It still switched speakers during uninterrupted accounts. Across 28 earlier held-out chapters, v3 and v4 each matched 422/448 exact groups, kinds and speakers. The full-volume run covered 1,590 chapters and 22,207 groups. Independent readings cover a sample of that output. [Evaluation and limitations](docs/results-v4.md) · [Chapter splits and source digests](docs/splits-v4.json)

## Speaker review preview

Open the standalone HTML and hover, tap or focus a colored passage to inspect its speaker and voice evidence. This original example includes an interrupted quotation with two byte ranges. [Download the interactive HTML](https://github.com/Candorada/speaker-attribution/releases/download/v1.1.0-beta.1/speaker-review-v4.html) · [Chapter text](examples/sample.txt) · [Desktop JSON output](examples/sample-v4.json)

[![Phone v4 output for the original harbor scene](examples/speaker-review-v4.png)](https://github.com/Candorada/speaker-attribution/releases/download/v1.1.0-beta.1/speaker-review-v4.html)
