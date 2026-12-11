"""Score proposed speakers using the published PyTorch or ONNX Phone v4 checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


LENGTH = 224
SLOTS = 13
INPUTS = ("input_ids", "token_type_ids", "slot_positions", "mention_mask")


def candidate_names(row):
    supplied = row["candidates"]
    if not isinstance(supplied, list) or not all(isinstance(s, str) for s in supplied):
        raise ValueError("candidates must be a list of strings")
    return list(dict.fromkeys(s.strip() for s in supplied if s.strip()))[:SLOTS - 1]


def pack(rows, tokenizer):
    """Reserve tokens independently for earlier narrative, the target and later narrative."""
    names = [candidate_names(row) for row in rows]
    texts = []
    for row, choices in zip(rows, names):
        texts.extend([row["context_before"][-1200:], row["quote"][:450],
                      row["context_after"][:800], *choices])
    parts = iter(item.ids for item in tokenizer.encode_batch(texts, add_special_tokens=False))
    ids = np.zeros((len(rows), LENGTH), dtype=np.int32)
    segments = np.zeros_like(ids)
    positions = np.full((len(rows), SLOTS), -1, dtype=np.int32)
    marks = np.zeros((len(rows), SLOTS, LENGTH), dtype=np.int32)
    for i, choices in enumerate(names):
        left, target, right = next(parts), next(parts), next(parts)
        sequence = [101]
        positions[i, 0] = 0
        pieces = []
        for j in range(1, len(choices) + 1):
            name = next(parts)[:6] or [100]
            pieces.append(name)
            positions[i, j] = len(sequence)
            sequence.extend([*name, 102])
        budget = LENGTH - len(sequence) - 3
        target = target[:min(40, budget // 3)]
        side = budget - len(target)
        nleft = min(len(left), max(int(side * .60), side - len(right)))
        context = (left[-nleft:] if nleft else []) + [102] + target + [102] + right[:side - nleft] + [102]
        start = len(sequence)
        sequence.extend(context)
        ids[i, :len(sequence)] = sequence
        segments[i, start:len(sequence)] = 1
        for j, name in enumerate(pieces, 1):
            for k, token in enumerate(context):
                if token == name[0] and context[k:k + len(name)] == name:
                    marks[i, j, start + k] = 1
    return dict(zip(INPUTS, (ids, segments, positions, marks))), names


def pytorch_scorer(folder, device):
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig, BertForQuestionAnswering

    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = BertConfig.from_pretrained(str(folder), local_files_only=True)
            self.qa = BertForQuestionAnswering(config)
            self.mention_scale = torch.nn.Parameter(torch.zeros(()))

        def forward(self, ids, segments, slots, spans):
            out = self.qa(input_ids=ids, attention_mask=ids.ne(0), token_type_ids=segments,
                          return_dict=False)
            token = (out[0] + out[1]) * .5
            listed = token.gather(1, slots.clamp_min(0))
            mentions = token[:, None, :].masked_fill(~spans, -10000.).amax(-1)
            evidence = torch.where(spans.any(-1), mentions, torch.zeros_like(mentions))
            return (listed + self.mention_scale * evidence).masked_fill(slots.lt(0), -10000.)

    model = Reader()
    model.load_state_dict(load_file(str(folder / "model.safetensors")))
    model.to(device).eval()

    @torch.inference_mode()
    def predict(inputs):
        ids, segments, positions, marks = (torch.from_numpy(inputs[key]).to(device) for key in INPUTS)
        return model(ids.long(), segments.long(), positions.long(), marks.bool()).cpu().numpy()

    return predict


def onnx_scorer(folder):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "speaker-reader-weight-int8.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return lambda inputs: session.run(["logits"], inputs)[0]


class SpeakerRanker:
    def __init__(self, resources, backend, device="cpu"):
        folder = Path(resources)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if backend == "pytorch":
            self.predict = pytorch_scorer(folder, device)
        elif backend == "onnx":
            self.predict = onnx_scorer(folder)
        else:
            raise ValueError(f"Unknown backend {backend!r}")

    def score(self, rows):
        results = []
        for start in range(0, len(rows), 8):
            inputs, names = pack(rows[start:start + 8], self.tokenizer)
            logits = self.predict(inputs)
            for raw_scores, choices in zip(logits, names):
                options = [None, *choices]
                scores = raw_scores[:len(options)].astype(np.float64)
                values = np.exp(scores - scores.max())
                probabilities = values / values.sum()
                top = int(np.argmax(probabilities))
                results.append(dict(speaker=options[top], confidence=float(probabilities[top]),
                                    candidates=[dict(name=n, probability=float(p))
                                                for n, p in zip(options, probabilities)]))
        return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend", choices=["pytorch", "onnx"])
    cli.add_argument("resources", type=Path)
    cli.add_argument("input", type=Path, help="UTF-8 JSON array of quote rows")
    cli.add_argument("--device", default="cpu", help="PyTorch device")
    args = cli.parse_args()
    rows = json.loads(args.input.read_bytes())
    print(json.dumps(SpeakerRanker(args.resources, args.backend, args.device).score(rows),
                     ensure_ascii=False, indent=2))
