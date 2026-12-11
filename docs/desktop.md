# Run Phone v3 on a desktop

The reference implementation includes the same C++ proposal engine used by Swift, the FP32 PyTorch contextual ranker, and the chapter voice pass. It can run without a GPU. The instructions below were tested on Windows x64 with Python 3.11, CMake, and the Visual Studio C++ build tools.

## Install

1. Clone the repository and switch to `main` or tag `v1.0.0`.
2. Download `phone-v3-pytorch.zip` from the release. Extract its `phone-v3` folder into `weights` at the repository root. The expected layout is `weights/phone-v3/model.safetensors` and `weights/phone-v3/config.json`. Compare the archive's SHA-256 with the published `SHA256SUMS.txt`. [Versioned assets](https://github.com/Candorada/speaker-attribution/releases/tag/v1.0.0)
3. Use a shell with CMake and a C++17 compiler available. Run these commands from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r reference/requirements.txt
cmake -S reference -B reference/build
cmake --build reference/build --config Release
.\.venv\Scripts\python.exe -m reference.scan examples/sample.txt --book harbor-watch --chapter 1 --output chapter.json
```

The CLI searches the single-configuration build directory and its `Release` subdirectory for the native library. Use `--library PATH` for another location and `--weights PATH` for a different checkpoint directory. With a CUDA-enabled PyTorch build, `--device cuda` runs the neural scorer on the GPU. Model inference and tokenization use local files.

## Embed the scanner

Read source files as bytes. Instantiate the detector once per worker. Store its full output if you want to carry both speaker and voice history.

```python
from pathlib import Path
from reference.scan import Detector

detector = Detector()
first = detector.scan(Path("chapter1.txt").read_bytes(), "my-book", 1)
second = detector.scan(Path("chapter2.txt").read_bytes(), "my-book", 2, previous=first)
for quote in second["quotes"]:
    print(quote["spans"], quote["speaker_id"], quote["voice_basis"])
```

To pass a saved result to the CLI, add `--previous chapter.json` on the next consecutive chapter. The book ID and chapter sequence are checked. Pass no previous result to scan in isolation.

## Port the host

| Implementation | Responsibility |
|---|---|
| [Native C API](../Packages/SpeakerAttribution/Sources/SpeakerCore/include/SpeakerCore.h) | Pass text bytes, byte count, book, chapter, opaque speaker state and `speaker.bin`. Copy the returned JSON, then release the returned pointer with `sa_free`. |
| [Context builder](../reference/context.py) and [retrieval](../reference/retrieval.py) | Select and encode the target line, candidate mentions, surrounding text and recent turns. |
| [Neural scorer](../reference/neural.py) | Produce one logit per candidate. The selected checkpoint has a QA head and a learned evidence head. |
| [Ranking](../reference/ranking.py) and [address handling](../reference/address.py) | Combine native probabilities with neural logits, ignore unused slots and apply the threshold. |
| [Voice policy](../reference/voice/profile.py) | Attach text evidence, choose a revisable hint and produce separate voice history. |

Core ML accepts int32 `input_ids[8,144]` and float32 `numeric[8,8]`, and returns float32 `logits[8,1]`. Row zero represents unknown. Token IDs use a marker offset of 32768 on matching candidate pieces. The eight numeric columns are log native probability, native probability, unknown flag, native-winner flag, and candidate probabilities from speech turns −1, +1, −2 and +2. Keep the release vocabulary, tokenizer, retrieval rules, marking, slot order and policy together. The original Core ML source package is also available as `phone-v3-coreml.zip` in the release.

The sample was checked against a clean native build on Windows. The desktop and Apple representations can differ in floating-point scores, especially close to a threshold. Compare spans, selected IDs, kinds and unknown decisions when validating an app port.
