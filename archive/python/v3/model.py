"""The v2 mention ranker extended with candidate-scene and target-frame signals."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from transformers import BertConfig, BertModel

from features import ROOT
from ranker import tokenizer_from
from v2 import model as v2
from v3.frontend import SIGNAL_NAMES

EXPORT = ROOT / "artifacts/v3/model"
UPSTREAM = ROOT / "artifacts/v2/model"


class PerspectiveRanker(v2.MentionRanker):
    def __init__(self, encoder):
        super().__init__(encoder)
        self.signals[0] = nn.Linear(3 + len(SIGNAL_NAMES), self.signals[0].out_features)


def initialize(path, *, upstream=False):
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    schema = v2.SIGNAL_NAMES if upstream else SIGNAL_NAMES
    if tuple(config["signal_names"]) != tuple(schema):
        raise ValueError(f"{path}: unexpected signal layout")
    encoder_config = BertConfig.from_dict(config["encoder"])
    encoder_config._attn_implementation = "eager"
    model = PerspectiveRanker(BertModel(encoder_config, add_pooling_layer=False))
    params = load_file(str(path / "model.safetensors"))
    if upstream:
        prior = params["signals.0.weight"]
        extended = torch.zeros_like(model.signals[0].weight)
        extended[:, :prior.shape[1]] = prior
        params["signals.0.weight"] = extended
    model.load_state_dict(params)
    return model


def input_arrays(rows, tokenizer):
    """Reuse the frozen tokenizer and candidate/span encoder, extending its last tensor."""
    original = len(v2.SIGNAL_NAMES)
    n_extra = len(SIGNAL_NAMES) - original
    extra = np.zeros((len(rows), v2.SLOTS, n_extra), dtype=np.float32)
    old_rows = []
    for i, row in enumerate(rows):
        candidates = []
        for j, c in enumerate(row["candidates"]):
            extra[i, j] = c["signals"][original:]
            candidates.append({**c, "signals": c["signals"][:original]})
        old_rows.append({**row, "candidates": candidates})
    *base, priors = v2.input_arrays(old_rows, tokenizer)
    return *base, torch.cat([priors, torch.from_numpy(extra)], -1)


@lru_cache(maxsize=3)
def load_model(path, device):
    return initialize(path).eval().to(device), tokenizer_from(path)
