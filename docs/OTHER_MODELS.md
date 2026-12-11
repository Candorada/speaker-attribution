# Archived speaker detectors

The archive covers three PDNC-trained desktop rankers, two native phone releases, the author-specific desktop candidates, and the development trials leading to Phone v3. A “parameter” below means a tensor element for a neural network. For trees we count numeric leaves, split thresholds, priors, biases and calibration values separately from topology and strings. Disk figures use bytes unless a unit is given. Where a model runs in a separate service, its weights, service and client have different memory costs.

## Phone v4 beta

Phone v4 adds a 107,721,219-parameter BERT ranker after the v3 detector, bringing its two neural speaker stages to 141,010,458 parameters. Its chapter-level voice pass links wording in the narration to a character and returns a voice hint with supporting evidence. The full Apple inference resources occupy 167.89 MiB. On an M3 Pro the full process peaked at 342.28 MiB RSS. A physical iPhone measurement is pending. [Swift integration](https://github.com/Candorada/speaker-attribution/blob/v1.1.0-beta.1/docs/ios-v4.md) · [Desktop integration](https://github.com/Candorada/speaker-attribution/blob/v1.1.0-beta.1/docs/desktop-v4.md)

Across seven AI-reviewed held-out chapters, Phone v3 matched the exact spans and speaker on 125/138 quotes, Phone v4 on 126/138, and the Qwen 9B comparison on 137/138. The combined speaker and voice score rose from 96/133 for v3 to 110/133 for v4. The prerelease includes Core ML, PyTorch and ONNX downloads, checksums and an interactive HTML example. [Evaluation and limitations](https://github.com/Candorada/speaker-attribution/blob/v1.1.0-beta.1/docs/results-v4.md) · [Download Phone v4 beta](https://github.com/Candorada/speaker-attribution/releases/tag/v1.1.0-beta.1)

## Desktop inference

Use Python 3.11. The rules require only the standard library. The MiniBERT engines run locally on CPU or CUDA. In the following commands the current directory is `archive/python`. Put chapters and generated reviews under `archive/local/`, which Git ignores.

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('../local').mkdir(exist_ok=True)"
```

Save the [desktop weights ZIP](https://github.com/Candorada/speaker-attribution/releases/download/v1.0.0/desktop-weights.zip) as `archive/local/desktop-weights.zip`. Verify and extract it once. The extracted `artifacts/` directory and virtual environment are Git-ignored. [Per-file integrity manifest](../archive/desktop-weights-manifest.json)

```sh
python -c "from pathlib import Path; from hashlib import file_digest; f=Path('../local/desktop-weights.zip').open('rb'); assert file_digest(f,'sha256').hexdigest()=='3d9418dee06febaac9cc11f1eac1a60a30a015ae050cc7d1971311ad33496c19'"
python -m zipfile -e ../local/desktop-weights.zip .
python chapter.py ../sample.txt --book demo --model-dir artifacts/model -o ../local/v1.json
python chapter.py ../sample.txt --book demo --model-dir artifacts/v2/model -o ../local/v2.json
python chapter.py ../sample.txt --book demo --model-dir artifacts/v3/model -o ../local/v3.json
python -m v4.chapter ../sample.txt --book demo --chapter 1 --deployment deployments/compact-explicit.json --output ../local/compact.json --state-out ../local/book-state.json
```

The last command also writes `compact.speaker-review.json` and `compact.html`. Use `deployments/compact.json` for the unguarded model. Pass the saved `--state-in` to the next chapter with the same book key and deployment. The v4 reader validates its deployment fingerprint and resumes scene context only across consecutive chapters. It writes the original text into the local HTML and review JSON. [Attribution CLI](../archive/python/chapter.py) · [Reader CLI and deployment contract](../archive/python/v4/chapter.py) · [Reader output packaging](../archive/python/v4/packages.py)

| Engine | Model and inputs | Learned parameters | Standalone checkpoint bytes |
|---|---|---:|---:|
| Explicit rules | Dialogue tags plus conservative turn-taking | 0 | 0 |
| Desktop v1, SpeakerRanker | Contextual MiniBERT plus slot identities and linguistic features, including unknown | 11,599,106 | 46,405,888 |
| Desktop v2, MentionRanker | Candidate-specific mention evidence and structured discourse features | 11,781,570 | 47,136,240 |
| Desktop v3, PerspectiveRanker | MentionRanker extended with scene and perspective signals | 11,782,850 | 47,141,360 |
| Compact and compact-explicit | Desktop v3 evidence encoder, 286,495-parameter scene model and 11,155,428-parameter cross-encoder | 23,224,773 total | 92,920,036 combined |

The compact model uses a validation-weighted cross-encoder and a learned turn/scene scorer for utterance kind and candidate source. The explicit variant applies an additional named speech-tag pass. Small author-fit scene-encoder trials 1–3 preceded this exported model. Its name priors use normalized, hashed name keys in the distribution; both fit and lookup apply the same transformation. [Compact inference](../archive/python/v4/student.py) · [Desktop v3 inference](../archive/python/v3/infer.py)

On the Windows CUDA 12.8 reference installation, the installed distributions for Torch 2.8.0, Transformers 4.55.4, NumPy 2.2.6, safetensors 0.6.2 and their dependencies occupied **7,533,708,374 bytes** in total. This sums installed files once and excludes Python itself, drivers and checkpoint files. CPU wheels and other operating systems have different sizes. On the included two-line chapter, running MiniBERT on CPU used **665–666 MiB** peak worker working set and **5.7–5.9 s** including startup. Compact used **737–738 MiB** and about **6.0–6.1 s**. The baseline process used **19.2 MiB**. A long-running app can retain the model between calls. [Process and timing measurements](archive-smoke.json)

The first experiments used the official PDNC revision `e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4`. Its deterministic splitter keeps 20 books in training, 4 in validation and 4 in test. For a fresh fit, use a separate checkout with an empty `artifacts/` directory and a CUDA-enabled PyTorch install. Run `python prepare_pdnc.py`, `python features.py train validation`, then `python train_ranker.py`. The loader clones pinned Git objects and validates multi-part UTF-8 quote spans. Historical v2/v3 feature and fitting modules are included under their version directories. The exported checkpoints already contain the validation-selected operating points. [Pinned data and span checks](../archive/python/prepare_pdnc.py) · [v1 training](../archive/python/train_ranker.py) · [Dataset and upstream model credits](../archive/licenses/NOTICE.md)

## Phone v1 and v2

Add **one** archived directory as a local Swift package in Xcode and link its `SpeakerAttribution` product. Both versions use this module name and bundle their own model. They target iOS 16 or newer and contain a C++17 core with a Swift actor around it. [Phone v1 package](../archive/phone-v1/Package.swift) · [Phone v2 package](../archive/phone-v2/Package.swift)

```swift
import Foundation
import SpeakerAttribution

func scan(_ data: Data, book: String, chapter: Int, prior: String?) async throws -> (Data, String) {
    let result = try await SpeakerAttributor.shared.attribute(
        utf8: data, book: book, chapter: chapter, previousState: prior)
    return (result.json, result.state)
}
```

Keep the chapter's original bytes, persist the opaque state per book and model, and handle cancellation, inactive-state and thermal-pressure errors. The service limits one input to 262,144 bytes. For a C or C++ app use `sa_infer_json` and release its returned buffer with `sa_free`. The sample CLI demonstrates buffer lifetime and decoding. [C API](../archive/phone-v2/Sources/SpeakerCore/include/SpeakerCore.h) · [CLI](../archive/native_cli.cpp)

| Metric | Phone v1 | Phone v2 |
|---|---:|---:|
| Bundled speaker.bin | 50,472 B | 98,887 B |
| Stored floating-point values under the convention above | 6,295 | 12,314 |
| Trees / nodes | 300 / 5,984 | 645 / 11,691 |
| Original Windows inference DLL | 456,704 B | 493,056 B |
| Native Windows 300-call latency, median / p95 | 1.32 / 2.09 ms | 2.04 / 3.40 ms |
| Mac M3 Pro peak synthetic-process physical footprint | 5.95 MiB | 6.52 MiB |
| Mac M3 Pro p95 for synthetic prose / dialogue | 6.29 / 17.91 ms | 8.91 / 23.49 ms |

V1 combines trees trained on discourse and source/kind features with deterministic mention extraction. V2 adds action evidence and blends its new source probabilities geometrically with v1 (previous weight 0.85). V1 and v2 cutoffs are 0.55 and 0.50. The v1 iOS benchmark executable was 761,968 B and its signed bundle was 829,342 B. Linking and signing affect the result in a host app. A v2 iOS arm64 cross-build exists; an equivalent signed app size and physical-iPhone benchmark were not recorded. The M3 figures use an Apple Silicon Mac. [Independent archive CLI smoke measurements](archive-smoke.json)

## Ollama and author profiles

Start a local Ollama server on loopback at port 11434. The standard-library reader submits marked ranges and scene text, validates structured responses, and grounds each proposed name in text or prior state. The offline archive supplies prompt snapshots and the orchestration code. Obtain Ollama weights separately. For the raw 2B reader:

```sh
ollama pull qwen3.5:2b
python -m v4.chapter ../sample.txt --book demo --deployment deployments/2b.json --output ../local/qwen2.json
```

The 9B run used the local alias `speaker-qwen35:9b` with historical manifest digest `ddea16afe16ac5cd402c56ed3e7dcc0d9b250ff355e8913b3957f8ae80e4ed8b`. This is a local tag. If you have an equivalent 9B model, use `ollama cp your-installed-tag speaker-qwen35:9b`, then substitute `deployments/9b-initial.json` in the previous command. Copying a tag does not establish weight parity. Compare your digest and quantization when benchmarking. The 2B descriptor also works without a book-specific author profile. [Ollama model library](https://ollama.com/library/qwen3.5) · [Reader implementations](../archive/python/v4/prompts)

| Original local model | Tensor parameters reported by Ollama | Quantization | Installed model bytes |
|---|---:|---|---:|
| Qwen3.5 2B | 1,881,825,088 | Q8_0 | 2,683,396,812 |
| Qwen3.5 9B | 8,953,803,264 | Q4_K_M | 5,680,522,581 |
| Qwen3.6 36B MoE (retired) | 35,951,822,704 | Q4_K_M | 23,938,333,577 |

The historical 9B continuity pipeline also loads the compact stack (about 93.9 MB including runtime model files). It read 100 consecutive chapters in 718.3 s on an RTX 4070 Ti Super. Its 16 held chapters took 123.7 s at 7,631 MiB measured **whole-device VRAM**; 12 fresh chapters took 100.9 s at 7,702 MiB. The two-line 2B and 9B clients used about 24 MiB working set before accounting for the separately running model server. There is no comparable measurement here of the Ollama installation's disk footprint, total service RAM or retired 36B peak VRAM.

To fit the selected 9B pipeline architecture to your own data, supply one object per training chapter in UTF-8 JSON Lines. Each must contain `book` (string), `chapter` (number), `text`, `source_sha256` (lowercase hex digest of the UTF-8 text), and `refs` (array). Each reference has `spans` (one or more half-open UTF-8 byte pairs), `kind` (`speech`, `thought` or `system`), and `speaker` (a grounded name/role or null). Use training chapters disjoint from subsequent evaluation. Fitting learns source typography, recurring roles and continuity cues. Keep the resulting book-specific files private.

```sh
python fit_profile.py ../local/train.jsonl ../local/book-model --model speaker-qwen35:9b
python -m v4.chapter ../sample.txt --book demo --chapter 1 --deployment ../local/book-model/deployment.json --output ../local/scene.json
```

Historical profiles contained names, role inventories and sometimes literal context retrieved from training chapters. Fitting a new profile changes the model and its measured accuracy. The original book-specific profiles and retrieval examples remain local. The 36B was retired after validation and has no default inference descriptor. [Profile fitter](../archive/python/fit_profile.py) · [Role resolver](../archive/python/v4/roles.py) · [Continuity pass](../archive/python/v4/role_continuity.py)

## Qwen 4B adapters

The two QLoRA checkpoints use the same Qwen3-4B-Instruct-2507 base at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Its BF16 safetensors contain 4,022,468,096 parameters and occupy 8,044,982,000 B. Each additional adapter contains 1,638,400 trainable parameters in 6,564,168 B. The historical fit and runtime load the base through bitsandbytes with 4-bit NF4 quantization on CUDA. These are CUDA/Python research models. [Upstream Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Reader and trainer](../archive/python/v4/lora_reader.py)

```sh
python -m pip install -r requirements-lora.txt
python -m v4.fetch_lora_base
python -m v4.chapter ../sample.txt --book demo --deployment deployments/4b-lora-e2.json --output ../local/lora.json
```

Use `deployments/4b-lora-e1.json` for epoch 1. Set the environment variable `ATTRIBUTION_QWEN_BASE` to reuse an existing copy of the exact base. The tested host's expanded dependency installation, including PEFT, bitsandbytes and Accelerate, totaled **7,748,167,646 B** excluding Python, drivers and weights. The two-line checks used **4.61 GiB peak host worker working set** per adapter, including model initialization. The historical epoch-2 validation pass took 87.7 s after loading (95.0 s including load) and peaked at 4,022,468,096 B allocated / 4,141,875,200 B reserved CUDA memory. Torch's counters exclude external processes. Profile-enriched 4B diagnostics additionally used the compact model, book-specific typography and recurring-role evidence. [Measured archive smoke run](archive-smoke.json) · [Profile post-processing](../archive/python/v4/lora_profile.py)

## Historical comparisons

On four PDNC test books containing 3,714 annotated quote groups, the rules, v1, v2 and v3 made **785/883, 763/848, 1,357/1,973 and 1,510/2,139** correct named assignments respectively. The denominator here is the number assigned. All share 4,014 detected groups; 3,239 matched every annotated span (80.69% precision, 87.21% recall). Greater coverage accounts for much of the difference between the rankers. [PDNC source and annotation credits](../archive/licenses/NOTICE.md)

The author-specific study used 72 training chapters, 12 validation chapters, 16 held chapters and 12 further held chapters. Reference answers were saved AI editorial corrections. The stricter counts below require a known reference speaker, exact spans, matching kind and matching source. Unknown and missed groups count against the model. The two held sets contained 237 and 211 known-source groups. The consecutive 100-chapter replay also includes training chapters.

| System | Held volume | Further held | Combined |
|---|---:|---:|---:|
| Native phone v1 | 208 | 184 | 392 / 448 |
| Native phone v2 | 209 | 185 | 394 / 448 |
| Compact-explicit | 216 | 197 | 413 / 448 |
| 4B epoch 2 with author profile | 223 | 200 | 423 / 448 |
| 9B continuity and explicit tags | 227 | 198 | 425 / 448 |

The archive smoke test covers an original two-line scene. Desktop v1–v3, both native phone models, both 4B adapters, the baseline and the raw 2B reader returned both correct names. Compact detected one utterance, compact-explicit named Mara twice, and 9b-initial returned no utterances on this run. The later 9B pipeline's held score above includes additional fitting and stages. [Machine-readable predictions and runtime](archive-smoke.json)

### All desktop comparison variants

The historical registry has 21 entries. The eight 9B names below refer to one base checkpoint assembled with different prompts, adjudication or fitted context. An extra reading or a new profile does not increase the base model's parameter count. [Trial registry with exact IDs and artifact status](../archive/trial-registry.json)

| Historical IDs | What changed |
|---|---|
| `rules`, `v3` | Explicit dialogue/turn-taking baseline and the preceding PDNC model |
| `compact`, `compact-explicit` | Scene + cross-encoder with an optional explicit-tag pass |
| `9b-initial`, `9b-profiled`, `9b-memory` | Initial prompt, fitted author profile, and retrieval of labeled training context |
| `9b-viewpoint`, `9b-roles`, `9b-verified` | Compact viewpoint fusion, scene role normalization, and a second model reading |
| `9b-continuity-explicit`, `9b-consensus` | Recurring-role tracking plus explicit tags; separate selective agreement with the compact scorer |
| `2b`, `2b-continuity` | Smaller reader, then compact viewpoint and recurring-role tracking |
| `4b-lora-e1`, `4b-lora-e2`, `4b-lora-e1-profiled`, `4b-lora-e2-profiled` | Two adapter epochs, each measured alone and with the author/compact pipeline |
| `36b-profiled`, `36b-roles`, `36b-continuity` | Retired 36B validation experiments with profile, role normalization or role continuity |

### Phone v3 selection trials

The trials below used the same 149 known-source validation groups. Different checkpoints, discourse layouts, thresholds and blends were evaluated on these chapters. These are validation comparisons; their app bundle sizes and device peak RAM were not measured individually. FP32 tensor sizes for intermediate models can be estimated as parameters × 4 bytes, before tokenizer, graph or quantization costs. The original optimizer-containing training snapshots are retained in the research workspace. Released Phone v3 and its application contract are on [main](https://github.com/Candorada/speaker-attribution/tree/main).

| Trial | Tensor elements | Best cited validation result under the selection policy |
|---|---:|---|
| Phone v2, including native action evidence | 12,314 stored floats | 119/149 |
| Native scene vocabulary model | Tree model plus chapter vocabulary | 121/149 with 24 wrong names; rejected |
| MiniBERT masked and named candidates | 11,155,989 each | Named 120/149 |
| MS MARCO MiniLM L6 masked and named candidates | 22,641,685 each | Masked 120/149 |
| Literary BookNLP small, named candidates | 14,316,053 | 119/149 |
| Literary BookNLP mention-pointer head | 14,316,233 | 119/149 |
| FLAN-T5-small, one decoder step choosing a candidate | 76,961,152 | 117/149 |
| MiniLM QA with local context | 33,289,239 | 125/149 |
| QA chapter retrieval with a 3,000-quotation PDNC warm start | 33,289,239 | 124/149 |
| QA chapter retrieval with direct author adaptation | 33,289,239 | 128/149 |
| Same grounded ranker with introduction / addressee adjustment | 33,289,239 neural | Selected, 129/149 |

Upstream initializers for the research variants were MiniBERT revision `5e123abc2480f0c4b4cac186d3b3f09299c258fc`, MS MARCO MiniLM revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, BookNLP small literary speaker model v1.0.1 (SHA-256 `1f530622219b8d6d90881f0d2eaeeec08ff6b73287d9eac66a1505ee0e6887e5`), FLAN-T5-small revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` and deepset MiniLM QA revision `934656cdda79824eabf503ed56e15c01ddbdbe3f`. An upstream initializer is insufficient to reproduce author-adapted decisions without the corresponding training data and fitted weights. [MiniBERT](https://huggingface.co/prajjwal1/bert-mini) · [MS MARCO](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) · [BookNLP](https://github.com/booknlp/booknlp) · [FLAN-T5](https://huggingface.co/google/flan-t5-small) · [QA backbone](https://huggingface.co/deepset/minilm-uncased-squad2)

### Voice evidence

The separate voice experiments tried name spelling and nickname associations, pronoun antecedent ranking, description-owner and dialogue-role ranking, and scene continuity. The multilingual name artifact was 641,280 B with 12,566 weights. The app can use evidence such as a self-description or a pronoun referring to a named character after speaker attribution. The main release documents the exact active components, their size and interfaces. [Published voice and runtime footprints](footprint.md) · [App output and voice evidence](output.md)
