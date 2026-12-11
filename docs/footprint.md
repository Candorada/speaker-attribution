# Model size, runtime and memory

The full iOS integration ships **67,724,195 bytes (64.59 MiB) of inference resources**. The contextual neural ranker has **33,289,239 parameters**. One arm64 iOS release build of the example, linked to both libraries and stripped, produced **787,792 bytes of executable code and data** plus **67,725,587 bytes of resource bundles**, for **68,513,379 bytes (65.34 MiB)** combined. MiB means 1,048,576 bytes. These figures are uncompressed file lengths.

## What goes into the app

| Resource in the checkout | Bytes | Contents |
|---|---:|---|
| `SpeakerRanker.mlmodelc/` | 66,491,614 | Compiled FP16 Core ML program, including the 66,309,184-byte weight file |
| `speaker.bin` | 98,887 | Two native gradient-boosted forests, learned priors and combination policy |
| `vocab.txt` | 231,508 | WordPiece vocabulary |
| `policy.json` | 265 | Score combination, decision and address settings |
| **SpeakerAttribution subtotal** | **66,822,274** | Speaker detection and ranking |
| `role-model.json` | 228,373 | Description-owner model and role lexicon |
| `pronoun-coreference.json` | 7,098 | Local pronoun linker trained on GAP |
| `literary-pronouns.json` | 24,397 | Local literary pronoun ranker |
| `literary-voices.json` | 354 | Chapter-level voice estimate |
| `discourse-pronouns.json` | 419 | Scene pronoun ranker |
| `name-voice-hints.json` | 641,280 | Optional name/nickname lookups and spelling model, bundled with the voice library and loaded when enabled |
| **BookVoiceHints subtotal** | **901,921** | Voice and referent analysis |
| **Both libraries' resources** | **67,724,195** | Source resources, before SwiftPM bundle metadata |

Fit artifacts including the compiled neural program, forests and voice-model JSON total 67,492,422 bytes. The vocabulary and speaker policy account for the remainder. The original FP32 training checkpoint was 133,181,444 bytes. Apps use the packaged Core ML program.

## How parameters were counted

The 12-layer, 384-hidden MiniLM encoder contributes 33,212,160 parameters. The candidate scoring head contributes 75,748, the QA head 770 and the evidence head 561. These counts sum the tensor shapes of the selected training checkpoint. Core ML can fold constants such as fixed-length position embeddings during conversion.

The non-neural components use several different representations. With the convention below, the package contains **33,320,635 neural parameters and auxiliary fitted numeric values**.

| Component | Count | Counting convention |
|---|---:|---|
| Neural ranker | 33,289,239 | One entry per trainable tensor element |
| Native ensemble | 12,309 | 11,691 branch thresholds or leaf values across 645 trees, plus 592 named-prior entries, 16 unseen-name prior values and 10 output biases |
| Description-owner model | 4,710 | 4,709 feature weights and one intercept |
| GAP pronoun trees | 421 | 420 node values across 60 trees and one bias |
| Local literary pronoun trees | 1,361 | 1,360 node values across 96 trees and one bias |
| Chapter voice estimator | 11 | Linear coefficients |
| Scene pronoun model | 17 | 16 linear coefficients and one bias |
| Optional name-spelling model | 12,567 | 12,566 feature weights and one intercept |

Feature indices, tree topology, hand-written rules, selected operating thresholds, the native mixing factor, vocabulary entries and lookup labels are outside this count. The optional lookup includes 12,822 known spellings and 7,978 nickname entries. The native ensemble has 37 named-prior rows per head.

## Measured process memory and time

The table gives whole-process peak resident set size (RSS). The host was an Apple M3 Pro on macOS 26.6.2 with Xcode 27.2. The release executable read a UTF-8 file, ran the full chapter-review pipeline and serialized JSON. Each measured CLI run launched a new process. Later launches can reuse system-level caches. The test did not purge OS caches or isolate their individual effects.

| Workload | Peak RSS | Time |
|---|---:|---:|
| One explicit quote, native speaker path plus complete voice review | 13,402,112 bytes (12.8 MiB) | 0.01 s wall |
| 267-byte chapter, four quotes, two neural candidate groups, complete voice review | 209,108,992 bytes (199.4 MiB) | 3.23 s wall, 0.34 s user CPU, 0.08 s system CPU |
| Same two-group chapter, three later launches | 46,874,624–46,923,776 bytes (44.7–44.8 MiB) | 0.11–0.15 s wall |
| Prior speaker-only replay of eight synthetic inputs, three repetitions, 69 neural groups | 208,945,152 bytes (199.3 MiB) | Warm neural-chapter active time 72.5 ms median and 99.7 ms p95; 54.16 s total wall including pacing |
| Prior voice-only replay of 12 synthetic 5,206-byte chapters, 42 quotes each | 16,580,608 bytes (15.8 MiB) | 0.12 s wall including launch and JSON |

The neural path was the largest observed memory cost. Use roughly **200 MiB process RSS** as a starting reference for a standalone Apple Silicon neural scan. In a real app, measure peak physical footprint with Instruments on the target iPhone, with the reader UI, other models, representative chapters and thermal state present. These are Mac measurements. A physical A-series iPhone memory or sustained-throughput measurement for this integrated release is still outstanding. Code and resources were successfully linked for arm64 iOS 16 with the iPhoneOS 27.2 SDK.

The 787,792-byte runtime measurement includes the example CLI and both libraries' linked code. Its Swift runtime, Foundation, UIKit and Core ML come from the OS. Three later explicit-only scans peaked at 12.9–13.4 MiB. The two built resource bundles measured 66,822,974 and 902,613 bytes including generated metadata. The host app, signing, symbols, compressed distribution and toolchain differences affect final app and download sizes.

## Reproduce the checks

On a Mac with Xcode selected, run from the repository root. This passage is original test data.

```sh
swift test -c release
swift build -c release --product chapter-scan
runner="$(swift build -c release --show-bin-path)/chapter-scan"
cat > /tmp/lantern-chapter.txt <<'END'
Mira unpacked the lantern at the café. She wiped her hands on a cloth.

“Which lens do we need?” Mira asked.

“The blue lens,” Rowan replied.

Rowan placed the brass case beside the window.

“Are you sure?”

“Watch the glass.”

Mira tilted her head.
END
/usr/bin/time -lp "$runner" /tmp/lantern-chapter.txt lantern 1 > /tmp/lantern-review.json

sdk="$(xcrun --sdk iphoneos --show-sdk-path)"
swift build -c release --product chapter-scan --triple arm64-apple-ios16.0 --sdk "$sdk"
ios_bin="$(swift build -c release --triple arm64-apple-ios16.0 --sdk "$sdk" --show-bin-path)"
xcrun strip -S -x -o /tmp/chapter-scan.stripped "$ios_bin/chapter-scan"
stat -f %z /tmp/chapter-scan.stripped
```

In the recorded run, two rows had `confidence_basis: "contextual-reader"`. The two explicit tags identified Mira and Rowan. The first quote had a female text-grounded voice for Mira. The smoke check also read chapter 2 with chapter 1's result, verified both UTF-8 digests and decoded every quote span. It preserved a leading UTF-8 byte order mark, rejected malformed UTF-8, and rejected a previous result from a different book or nonconsecutive chapter. All six voice library tests passed. [Runnable example](../examples/ChapterScan/main.swift) · [Integration guide](ios.md)
