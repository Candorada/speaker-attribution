# Offline speaker attribution · model archive

Compare the detectors that preceded or competed with Phone v3. Each reads an English chapter, infers its cast, and can leave a speaker unknown. A named attribution carries the character's book-local ID and one or more exact UTF-8 byte ranges. For a new iPhone integration, the production Swift package, output contract and measured footprint are on [main](https://github.com/Candorada/speaker-attribution/tree/main).

| What you want to run | Start here |
|---|---|
| Phone v4 beta, the larger offline speaker and voice detector | [Model comparison](docs/OTHER_MODELS.md#phone-v4-beta) · [Swift integration and preview](https://github.com/Candorada/speaker-attribution/tree/phone-v4) |
| An explicit-tag baseline with Python and no weights | Run the command below |
| Desktop MiniBERT v1–v3, compact models, or either 4B adapter | [Desktop setup and commands](docs/OTHER_MODELS.md#desktop-inference) |
| The two small native phone models | [Swift and C++ integration](docs/OTHER_MODELS.md#phone-v1-and-v2) |
| A local Ollama reader or a book-specific continuity pipeline | [Ollama and author profiles](docs/OTHER_MODELS.md#ollama-and-author-profiles) |
| The size, parameters, runtime, memory and evaluation for every family | [Model inventory](docs/OTHER_MODELS.md) |
| The machine-readable list of 21 desktop trials | [Trial registry](archive/trial-registry.json) |

With Python 3.11 or later, from the repository root:

```sh
python archive/python/chapter.py archive/sample.txt --book demo --method baseline
```

In the sample, Mara asks the first question and Leon responds. The baseline outputs a cast and IDs. Join each `quotes[].speaker_id` to `cast[].id` to display the character's name. Slice the original UTF-8 bytes at each half-open span before decoding it. Keeping the original line endings and Unicode preserves the offsets. For an example that generates new interactive HTML alongside JSON, follow [the compact reader command](docs/OTHER_MODELS.md#desktop-inference).

The downloadable desktop bundle contains all three MiniBERT checkpoints, both compact checkpoints, and the two 4B adapter epochs. The release manifest gives file sizes and SHA-256 digests. Native v1 and v2 weights ship with their Swift packages. The historical comparison against private annotations is documented with aggregate counts. Profiles that depend on private examples can be fitted on the app developer's own training set. [Desktop weights](https://github.com/Candorada/speaker-attribution/releases/download/v1.0.0/desktop-weights.zip) · [Integrity manifest](archive/desktop-weights-manifest.json) · [Third-party notices](archive/licenses/NOTICE.md)

## Speaker review preview

The included preview shows Phone v3 output on original text. Hover, tap or focus a highlighted passage to see its attribution. To render output from an archived compact model, run the reader command under desktop inference. [Download the interactive HTML](https://github.com/Candorada/speaker-attribution/releases/download/v1.0.0/speaker-review.html) · [Archive reader command](docs/OTHER_MODELS.md#desktop-inference)

[![Highlighted chapter and inferred cast](examples/speaker-review.png)](examples/speaker-review.html)
