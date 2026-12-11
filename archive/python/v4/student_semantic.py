"""Use the existing frozen MiniBERT encoder for candidate-specific reading of prose."""
import re
import numpy as np
import torch
from v3.model import EXPORT,load_model
from v4.student_features import ROLE_PREFIX,norm

DIM=256
LENGTH=120
LIMIT=72


@torch.inference_mode()
def encode(text,rows,device):
    if not rows:return
    net,tok=load_model(str(EXPORT.resolve()),device)
    triples=[]
    raw=text.encode()
    for r in rows:
        u=r["unit"];s=u["spans"][0][0];e=u["spans"][-1][1]
        # Truncation budgets reserve space on both sides of the target. Normalize
        # only this model context; returned offsets always use the source bytes.
        l=" ".join(raw[max(0,s-1000):s].decode(errors="ignore").split()[-48:])
        h=" ".join(raw[e:e+900].decode(errors="ignore").split()[:36])
        target=" ".join(u["text"].split()[:25])
        r["sem"]=np.empty((len(r["names"]),DIM),np.float16)
        for i,name in enumerate(r["names"]):
            bare=ROLE_PREFIX.sub("",name) or name
            pattern=re.compile(r"\b"+re.escape(bare)+r"\b",re.I)
            # Keep source context and mark the position of this candidate. This
            # gives unseen names the same lexical representation as familiar ones.
            left=pattern.sub("[MASK]",l);right=pattern.sub("[MASK]",h);q=pattern.sub("[MASK]",target)
            triples.append((r,i,left+" [SEP] "+q+" [SEP] "+right))
    for a in range(0,len(triples),LIMIT):
        batch=triples[a:a+LIMIT]
        tensors=tok([x[2] for x in batch],max_length=LENGTH,truncation=True,padding=True,return_tensors="pt")
        input_ids=tensors["input_ids"].to(device)
        attention=tensors["attention_mask"].to(device)
        ctx=net.encoder(input_ids,attention_mask=attention,return_dict=False)[0]
        mask=input_ids.eq(tok.mask_token_id).unsqueeze(-1)
        pooled=(ctx*mask).sum(1)/mask.sum(1).clamp(min=1)
        pooled=torch.where(mask.any(1),pooled,ctx[:,0])
        pooled=pooled.float().cpu().numpy().astype(np.float16)
        for (r,i,_),v in zip(batch,pooled,strict=True):
            r["sem"][i]=v
