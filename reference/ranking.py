"""Combine native probabilities and batched contextual logits."""
import numpy as np
import torch


def apply_logits(prediction,updates,blend,cutoff,keep_above=1.01):
    raw=dict(prediction,quotes=prediction["quotes"].copy())
    for i,slots,model_logits in updates:
        q=raw["quotes"][i].copy()
        if q["status"]=="assigned" and q["confidence"]>=keep_above:continue
        if not len(slots): continue
        native=np.array([max(.00001,c["probability"]) for c in slots],np.float64)
        logits=model_logits[:len(slots)].astype(np.float64)*blend+(1-blend)*np.log(native)
        p=np.exp(logits-logits.max());p/=p.sum()
        k=int(np.argmax(p))
        owner=slots[k] if k and p[k]>=cutoff else None
        q.update(speaker_label=owner["name"] if owner else None,speaker_id=owner["id"] if owner else None,
                 status="assigned" if owner else "unknown",confidence=float(p[k]),unknown_probability=float(p[0]),
                 confidence_basis="contextual-reader",candidates=[dict(c,probability=float(v)) for c,v in zip(slots,p)])
        raw["quotes"][i]=q
    return raw


@torch.inference_mode()
def logits_for_groups(model,rows,device):
    if not rows:return []
    ids=np.stack([r[2] for r in rows]);num=np.stack([r[3] for r in rows])
    out=[]
    for k in range(0,len(ids),4):
        x=torch.from_numpy(ids[k:k+4]).to(device).reshape(-1,ids.shape[-1])
        f=torch.from_numpy(num[k:k+4]).to(device).reshape(-1,num.shape[-1])
        z=model(x,f).reshape(-1,ids.shape[1]).float().cpu().numpy()
        out.extend(z)
    return [(r[0],r[1],z) for r,z in zip(rows,out,strict=True)]
