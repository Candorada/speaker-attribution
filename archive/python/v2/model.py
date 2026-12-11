"""Candidate-aware MiniBERT with token-aligned mentions and explicit unknown."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import BertConfig, BertModel

from ranker import tokenizer_from
from v2.frontend import SIGNAL_NAMES


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "artifacts/v2/model"
CONTEXT = 256
SLOTS = 8
NAME = 12
EVIDENCE = 64


def input_arrays(rows, tokenizer):
    """Encode all candidates jointly. The frontend supplies Unicode character offsets."""
    texts = [q["context"] for q in rows]
    contexts = tokenizer(texts, max_length=CONTEXT, padding="max_length", truncation=True,
                         return_token_type_ids=False, return_attention_mask=False,
                         return_offsets_mapping=True, return_tensors="np")
    context_ids = contexts["input_ids"].astype(np.int32)
    span_mask = np.zeros((len(rows), SLOTS, CONTEXT), np.bool_)
    names = np.zeros((len(rows), SLOTS, NAME), np.int32)
    evidence = np.zeros((len(rows), SLOTS, EVIDENCE), np.int32)
    priors = np.zeros((len(rows), SLOTS, 3 + len(SIGNAL_NAMES)), np.float32)
    indices, name_text, evidence_text = [], [], []
    for i, row in enumerate(rows):
        if len(row["candidates"]) > SLOTS:
            raise ValueError(f"Too many candidates in row {i}")
        starts, ends = contexts["offset_mapping"][i].T
        is_word = ends > starts
        for j, candidate in enumerate(row["candidates"]):
            intervals = candidate["mentions"]
            for left, right in intervals:
                if not 0 <= left < right <= len(texts[i]):
                    raise ValueError("Invalid mention interval in context string")
                span_mask[i, j] |= is_word & (starts < right) & (ends > left)
            priors[i, j, 0] = 1 / (j + 1)
            priors[i, j, 1] = row["baseline_confidence"] if candidate["id"] == row["baseline_id"] else 0
            priors[i, j, 2] = min(len(intervals), 4) / 4
            priors[i, j, 3:] = candidate["signals"]
            indices.append((i, j))
            name_text.append(candidate["name"])
            evidence_text.append(candidate["features"])
    if indices:
        ix = tuple(zip(*indices))
        for output, strings, length in [(names, name_text, NAME), (evidence, evidence_text, EVIDENCE)]:
            output[ix] = tokenizer(strings, add_special_tokens=False, max_length=length,
                                   padding="max_length", truncation=True,
                                   return_token_type_ids=False, return_attention_mask=False,
                                   return_tensors="np")["input_ids"]
    return tuple(map(torch.from_numpy, (context_ids, names, evidence, span_mask, priors)))


class MentionRanker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.name_norm = nn.LayerNorm(h)
        self.evidence_norm = nn.LayerNorm(h)
        self.key = nn.Linear(h, h)
        self.query = nn.Linear(h * 3, h)
        self.signals = nn.Sequential(nn.Linear(3 + len(SIGNAL_NAMES), 64), nn.GELU(), nn.LayerNorm(64))
        self.candidate = nn.Sequential(nn.Linear(h * 5 + 64, h), nn.GELU(),
                                       nn.LayerNorm(h), nn.Dropout(.15))
        self.named = nn.Linear(h, 1)
        self.unknown = nn.Sequential(nn.Linear(h * 2, h // 2), nn.GELU(), nn.Dropout(.12),
                                     nn.Linear(h // 2, 1))
        self.scale = h ** -.5

    def word_mean(self, ids):
        present = ids.ne(0).unsqueeze(-1)
        words = self.encoder.embeddings.word_embeddings(ids)
        return (words * present).sum(-2) / present.sum(-2).clamp_min(1)

    def forward(self, context_ids, name_ids, evidence_ids, mention_mask, priors):
        valid = name_ids.ne(0).any(-1)
        tokens = context_ids.ne(0)
        # Mask surface forms for a minority of training rows, preserving candidate identity
        # through aligned spans. This makes cues about unseen names useful at inference.
        if self.training:
            anonymize = torch.rand(len(context_ids), 1, device=context_ids.device) < .30
            context_ids = context_ids.masked_fill(anonymize & mention_mask.any(1), 103)
        ctx = self.encoder(input_ids=context_ids, attention_mask=tokens, return_dict=False)[0]
        cls = ctx[:, :1].expand(-1, SLOTS, -1)
        names = self.name_norm(self.word_mean(name_ids))
        if self.training:
            names = names.masked_fill(anonymize.unsqueeze(-1), 0)
        evidence = self.evidence_norm(self.word_mean(evidence_ids))
        query = self.query(torch.cat([cls, names, evidence], -1))
        align = torch.matmul(query, self.key(ctx).transpose(1, 2)) * self.scale
        general_weights = align.masked_fill(~tokens.unsqueeze(1), -10000).softmax(-1)
        mention_weights = align.masked_fill(~mention_mask, -10000).softmax(-1) * mention_mask
        mention = torch.matmul(mention_weights, ctx)
        scene = torch.matmul(general_weights, ctx)
        features = self.candidate(torch.cat([cls, names, evidence, mention, scene, self.signals(priors)], -1))
        logits = self.named(features).squeeze(-1).masked_fill(~valid, -10000)
        best_evidence = features.masked_fill(~valid.unsqueeze(-1), -10000).max(1).values
        best_evidence = best_evidence.masked_fill(~valid.any(1, keepdim=True), 0)
        unknown = self.unknown(torch.cat([ctx[:, 0], best_evidence], -1))
        return torch.cat([unknown, logits], -1)


def from_pretrained(path):
    encoder, info = BertModel.from_pretrained(str(path), add_pooling_layer=False, local_files_only=True,
                                               attn_implementation="eager", output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Upstream encoder load is incomplete: {info}")
    return MentionRanker(encoder)


@lru_cache(maxsize=3)
def load_model(path, device):
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    encoder = BertConfig.from_dict(config["encoder"])
    encoder._attn_implementation = "eager"
    model = MentionRanker(BertModel(encoder, add_pooling_layer=False))
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    return model.eval().to(device), tokenizer_from(path)


@torch.inference_mode()
def score(rows, device="cuda", model_dir=EXPORT):
    """Return [P(unknown), P(candidate 0), ...] in each row's supplied order."""
    model, tokenizer = load_model(str(Path(model_dir).resolve()), str(device))
    result = []
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        arrays = input_arrays(chunk, tokenizer)
        probs = model(*(t.to(device) for t in arrays)).float().softmax(-1).cpu().tolist()
        result.extend(p[:len(r["candidates"]) + 1] for p, r in zip(probs, chunk))
    return result


def classify(row, probs, threshold):
    winner = max(range(len(probs)), key=probs.__getitem__)
    if winner and probs[winner] >= threshold:
        return row["candidates"][winner - 1]["id"], probs[winner]
    return None, probs[0]


def predict(rows, device="cuda", model_dir=EXPORT):
    decision = json.loads((Path(model_dir) / "decision.json").read_text(encoding="utf-8"))
    probs = score(rows, device=device, model_dir=model_dir)
    return [classify(row, p, decision["threshold"]) for row, p in zip(rows, probs)]
