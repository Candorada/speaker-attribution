"""Score raw frontend outputs in their supplied candidate order."""
from pathlib import Path

import torch

from v3.model import EXPORT, input_arrays, load_model


@torch.inference_mode()
def score(rows, device="cuda", model_dir=EXPORT):
    model, tokenizer = load_model(str(Path(model_dir).resolve()), str(device))
    result = []
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        arrays = input_arrays(batch, tokenizer)
        probs = model(*(t.to(device) for t in arrays)).float().softmax(-1).cpu().tolist()
        result.extend(p[:len(r["candidates"]) + 1] for p, r in zip(probs, batch))
    return result
