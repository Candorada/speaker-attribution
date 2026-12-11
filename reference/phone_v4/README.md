# Phone v4 speaker ranker

Phone v4 ranks up to 12 proposed speakers and an unknown outcome for English literary dialogue. It reads the quotation, nearby narration, and the proposed names in one pass through a 12-layer cased BERT encoder. Context after the quote helps with delayed dialogue tags. Longer speeches and an absent or aliased speaker remain sources of error.

## Run the standalone scorer

Download and extract `phone-v4-pytorch.zip` or `phone-v4-onnx.zip` from the release. Both archives include `score.py` and a synthetic `example.json`. Use Python 3.11 in the extracted directory. The PyTorch path defaults to CPU and accepts `--device cuda` with a CUDA-enabled PyTorch installation. [Release downloads](https://github.com/Candorada/speaker-attribution/releases/tag/v1.1.0-beta.1)

```sh
python -m pip install -r requirements.txt
python score.py pytorch . example.json
```

With the smaller ONNX download, use its own requirements and select the ONNX backend.

```sh
python -m pip install -r requirements.txt
python score.py onnx . example.json
```

The example attributes the first line to Jory and the second to Mira. A caller supplies an array of objects with string fields `quote`, `context_before`, `context_after` and a `candidates` array of names. The result gives each candidate's probability, the selected speaker and its confidence. A JSON `null` speaker represents unknown. Confidence is a softmax over the choices supplied for this particular line. For repeated calls, create `SpeakerRanker(folder, backend)` once and reuse its `score(rows)` method.

The standalone scorer starts with a detected quote and proposed names. The Swift chapter pipeline adds quote detection, stable character IDs, candidate discovery, v3 score fusion and chapter voice evidence. The `phone-v4-coreml.zip` archive places the compiled model, its cased vocabulary and the selected fusion configuration at the top level. [Swift package and chapter example](https://github.com/Candorada/speaker-attribution/tree/v1.1.0-beta.1)

## Model card

The additional ranker has **107,721,219 parameters**. The complete chapter pipeline also uses v3's 33,289,239 neural parameters, totaling **141,010,458**. The trained FP16 safetensors file occupies 215,466,294 bytes. The ONNX export uses per-channel eight-bit weights and floating-point activations. It occupies 108,895,419 bytes and preserved 184 of 185 validation winners compared with the PyTorch scorer. The compiled Core ML ranker uses eight-bit stored weights and FP16 computation.

| Deployment measurement | Result |
|---|---:|
| Complete v4 Apple chapter pipeline, all inference resources | 176,047,783 bytes (167.89 MiB) |
| Full-process peak RSS on M3 Pro | 342.28 MiB |
| Median warm M3 Pro latency on three short synthetic chapters, including pacing | 0.567 seconds |
| Weight-only ONNX ranker, Windows i7-12700K, two CPU threads, peak process working set | 265.4 MiB |
| Same Windows process, batch of one, median warm time per scored quote | 456 ms |

Apple timings cover synthetic chapters of two or three quote groups. Windows timings cover the ranker under concurrent workstation load. A physical iPhone benchmark for this version is pending.

On seven dialogue-heavy held-out chapters, v4 matched the exact spans and speaker on 126/138 clear lines. Phone v3 matched 125 and Qwen 9B matched 137. In same-speaker runs, v4 matched 14/19 lines. Independent AI editorial readings supplied the reference labels. End-to-end results on the earlier held-out set matched v3 at 422/448. The raw name-list diagnostic is a different task. Given the earlier held-out quotes and text-extracted lists, the ranker assigned 304/448 correctly, with the exact reference name present for 345. Character introductions, aliases, references outside the token window and long implicit turns can limit accuracy.

## Training and reproducibility

Fine-tuning started from deepset's English BERT-base-cased SQuAD 2.0 checkpoint at revision `d378e310c8000d824954c1e76c943a0581b49f0c`. The QA head scores both the listed candidate and its mentions in the surrounding passage. The model learns how much mention evidence to add. Unknown uses slot zero. Training included candidate shuffling and occasional removal of the true speaker, with cross-entropy over the available choices. [Upstream model and license](https://huggingface.co/deepset/bert-base-cased-squad2/tree/d378e310c8000d824954c1e76c943a0581b49f0c)

- PDNC used book-disjoint splits with 20 training, four validation and four test books. The expanded fit included 15,130 candidate-covered, single-speaker PDNC training rows. [Vishnubhotla, Hammond and Hirst, Project Dialogism Novel Corpus](https://github.com/Priya22/project-dialogism-novel-corpus/tree/e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4)
- LitBank contributed 1,402 annotated examples from 71 additional works. [LitBank](https://github.com/dbamman/litbank/tree/3e50db0ffc033d7ccbb94f4d88f6b99210328ed8)
- The author phase included 1,837 named RiQuA speaker relations from the merged annotations. [Papay and Padó, RiQuA](https://www.ims.uni-stuttgart.de/en/research/resources/corpora/riqua/)
- Seven privately supplied Guiltythree volumes provided chapter-disjoint material. Supervision included earlier saved editorial reviews, 198 additional AI editorial examples, 486 local Qwen 9B labels and weaker labels from explicit tags and action beats. Selected examples were sampled repeatedly. The original book text and quote-level reviews remain private.

The initial fit ran for three epochs, the expanded literary fit for one epoch and the author fit for three epochs. Training used BF16 mixed precision on an RTX 4070 Ti Super, AdamW, peak learning rate 0.00002, a 55-step warmup and a declining schedule. Selection favored the mean of named-speaker accuracy on the two validation samples. The first author epoch won. The three successful fits totaled 633.5 seconds and reached 2.84 GiB of allocated CUDA memory. An interrupted reporting pass added about 85 seconds.

The supplied files reproduce offline inference with the selected checkpoint. Exact retraining also requires the private chapter editions, split assignments, candidate-generation caches and editorial annotations. The frozen safetensors SHA-256 is `0696ae5979333d9565e030e6962ea4bbd6af84522f3e20b4ceba018e7828f498`. The source model is attributed in `NOTICE.txt`.

## Tensor contract

Inputs are int32. Core ML uses a fixed batch size of one. ONNX accepts a variable batch size. The outputs are 13 float logits per row. The standalone adapter applies softmax over occupied slots, including unknown.

| Input | Per-row shape | Contents |
|---|---|---|
| `input_ids` | 224 | Cased WordPiece IDs with zero padding |
| `token_type_ids` | 224 | Zero for candidate list and padding, one for passage |
| `slot_positions` | 13 | Slot zero points to CLS, unused slots contain −1 |
| `mention_mask` | 13 × 224 | One at the first token of each matching name in the passage |

The portable `pack` function implements candidate ordering, the six-token cap for each name, the independent quote and narration budgets, and mask construction. Pass the tokenizer delivered with these weights.
