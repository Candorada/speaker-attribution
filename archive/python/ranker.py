"""MiniBERT listwise ranker and offline chapter inference."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import BertConfig, BertModel, BertTokenizerFast


CONTEXT = 192
CANDIDATES = 8
NAME = 12
FEATURES = 56


def tokenizer_from(path):
    return BertTokenizerFast(vocab_file=str(Path(path) / "vocab.txt"), do_lower_case=True)


def input_arrays(rows, tokenizer):
    """Fixed shapes also define the single-quote inference contract on iOS."""
    count = len(rows)
    if not count:
        raise ValueError("input_arrays requires one or more quotes")

    def tokenize(values, length, special=False):
        tokens = tokenizer(values, max_length=length, padding="max_length", truncation=True,
                           add_special_tokens=special, return_attention_mask=False,
                           return_token_type_ids=False, return_tensors="np")
        return tokens["input_ids"].astype(np.int32)

    context = tokenize([row["context"] for row in rows], CONTEXT, special=True)
    names = np.zeros((count, CANDIDATES, NAME), np.int32)
    features = np.zeros((count, CANDIDATES, FEATURES), np.int32)
    priors = np.zeros((count, CANDIDATES, 2), np.float32)
    slots, labels, descriptions = [], [], []
    for i, row in enumerate(rows):
        if len(row["candidates"]) > CANDIDATES:
            raise ValueError("frontend and ranker candidate limits differ")
        for j, candidate in enumerate(row["candidates"]):
            if not candidate["name"].strip():
                raise ValueError("candidate display name is empty")
            slots.append((i, j))
            labels.append(candidate["name"])
            descriptions.append(candidate["features"])
            priors[i, j, 0] = 1.0 / (j + 1)
            if row["baseline_id"] == candidate["id"]:
                priors[i, j, 1] = row["baseline_confidence"]
    if slots:
        indices = tuple(zip(*slots))
        names[indices] = tokenize(labels, NAME)
        features[indices] = tokenize(descriptions, FEATURES)
    return tuple(map(torch.from_numpy, (context, names, features, priors)))


class SpeakerRanker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.name_norm = nn.LayerNorm(h)
        self.feature_norm = nn.LayerNorm(h)
        self.query = nn.Linear(2*h, h)
        self.key = nn.Linear(h, h)
        self.speaker = nn.Sequential(nn.Linear(4*h+2, h), nn.GELU(), nn.Dropout(.12), nn.Linear(h, 1))
        self.unknown = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(.12), nn.Linear(h // 2, 1))
        self.scale = 1 / math.sqrt(h)

    def pooled_words(self, ids):
        mask = ids.ne(0).unsqueeze(-1)
        vectors = self.encoder.embeddings.word_embeddings(ids)
        return (vectors * mask).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)

    def forward(self, context_ids, name_ids, feature_ids, priors):
        context_mask = context_ids.ne(0)
        contextual = self.encoder(input_ids=context_ids, attention_mask=context_mask, return_dict=False)[0]
        cls = contextual[:, 0]
        names = self.name_norm(self.pooled_words(name_ids))
        features = self.feature_norm(self.pooled_words(feature_ids))
        queries = self.query(torch.cat([names, features], dim=-1))
        alignment = torch.matmul(queries, self.key(contextual).transpose(1, 2)) * self.scale
        attention = alignment.masked_fill(~context_mask.unsqueeze(1), -10000.0).softmax(-1)
        evidence = torch.matmul(attention, contextual)
        candidates = torch.cat([cls.unsqueeze(1).expand_as(evidence), evidence, names, features, priors], dim=-1)
        scores = self.speaker(candidates).squeeze(-1).masked_fill(~name_ids.ne(0).any(dim=-1), -10000.0)
        return torch.cat([self.unknown(cls), scores], dim=-1)


def new_model(pretrained):
    config = BertConfig.from_json_file(str(Path(pretrained) / "config.json"))
    encoder, loading = BertModel.from_pretrained(
        str(pretrained), config=config, add_pooling_layer=False, local_files_only=True,
        attn_implementation="eager", output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete pretrained encoder load: {loading}")
    return SpeakerRanker(encoder)


@lru_cache(maxsize=2)
def load_model(model_dir, device):
    path = Path(model_dir)
    settings = json.loads((path / "config.json").read_text(encoding="utf-8"))
    configuration = BertConfig.from_dict(settings["encoder"])
    configuration._attn_implementation = "eager"
    model = SpeakerRanker(BertModel(configuration, add_pooling_layer=False))
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    model.eval().to(device)
    decision = json.loads((path / "decision.json").read_text(encoding="utf-8"))
    return model, tokenizer_from(path), decision["threshold"]


@torch.inference_mode()
def predict(quoted_rows, model_dir, device="cpu"):
    """Return one (possibly None ID, probability of returned class) per quote."""
    model, tokenizer, threshold = load_model(str(Path(model_dir).resolve()), str(device))
    result = []
    for offset in range(0, len(quoted_rows), 64):
        rows = quoted_rows[offset:offset+64]
        encoded = input_arrays(rows, tokenizer)
        probabilities = model(*(t.to(device) for t in encoded)).float().softmax(-1).cpu().numpy()
        for row, probs in zip(rows, probabilities):
            chosen = int(probs.argmax())
            score = float(probs[chosen])
            if chosen and score >= threshold:
                result.append((row["candidates"][chosen-1]["id"], score))
            else:
                result.append((None, float(probs[0])))
    return result
