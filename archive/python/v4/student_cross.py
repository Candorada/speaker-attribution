"""Supervised masked-candidate MiniBERT cross-encoder for the compact student."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from transformers import BertConfig,BertModel

from v3.model import EXPORT
from ranker import tokenizer_from
from v4.student_features import ROLE_PREFIX,SLOTS

LENGTH=144


class CrossReader(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=BertConfig.from_dict(json.loads((EXPORT/"config.json").read_bytes())["encoder"])
        cfg._attn_implementation="eager"
        self.encoder=BertModel(cfg,add_pooling_layer=False)
        self.head=nn.Sequential(nn.LayerNorm(2*cfg.hidden_size),nn.Linear(2*cfg.hidden_size,96),nn.GELU(),
                                nn.Dropout(.15),nn.Linear(96,4))

    def forward(self,input_ids):
        output=self.encoder(input_ids,attention_mask=input_ids.ne(0),return_dict=False)[0]
        marks=input_ids.eq(103).unsqueeze(-1)
        named=(output*marks).sum(1)/marks.sum(1).clamp(min=1)
        return self.head(torch.cat((output[:,0],named),-1))


def initialize():
    model=CrossReader()
    params=load_file(str(EXPORT/"model.safetensors"))
    model.encoder.load_state_dict({k.removeprefix("encoder."):v for k,v in params.items() if k.startswith("encoder.")})
    return model


@lru_cache(maxsize=3)
def runtime(model_dir,device):
    model=CrossReader()
    model.load_state_dict(load_file(str(Path(model_dir)/"cross.safetensors")))
    return model.eval().to(device)


@lru_cache(maxsize=1)
def tokenizer():
    return tokenizer_from(EXPORT)


def encode_pairs(text,rows):
    raw=text.encode()
    dest=np.zeros((len(rows),1+SLOTS,LENGTH),np.int32)
    samples=[];positions=[]
    tok=tokenizer()
    for i,r in enumerate(rows):
        u=r["unit"];s=u["spans"][0][0];e=u["spans"][-1][1]
        l=" ".join(raw[max(0,s-1100):s].decode(errors="ignore").split()[-43:])
        h=" ".join(raw[e:e+980].decode(errors="ignore").split()[:34])
        target=" ".join(u["text"].split()[:20])
        for j,name in enumerate([None,*r["names"]]):
            if name:
                pat=re.compile(r"\b"+re.escape(ROLE_PREFIX.sub("",name) or name)+r"\b",re.I)
                ll,hh,qq=(pat.sub("[MASK]",ss) for ss in (l,h,target))
                lead="participant"
            else:
                ll,hh,qq=l,h,target;lead="unknown participant"
            samples.append(lead+" [SEP] "+ll+" [SEP] "+u["style"]+" "+qq+" [SEP] "+hh)
            positions.append((i,j))
    for a in range(0,len(samples),160):
        enc=tok(samples[a:a+160],max_length=LENGTH,padding="max_length",truncation=True,return_tensors="np")["input_ids"]
        for pos,ids in zip(positions[a:a+160],enc):dest[pos]=ids
    return torch.from_numpy(dest)


def read_logits(model,ids,device,chunk=64):
    n,c,l=ids.shape
    flat=ids.reshape(-1,l)
    mask=flat.ne(0).any(-1)
    inputs=flat[mask]
    out=torch.full((n*c,4),-10000.,dtype=torch.float32,device=device)
    values=[]
    for a in range(0,len(inputs),chunk):
        block=inputs[a:a+chunk].to(device)
        values.append(model(block).float())
    if values:
        out[mask.to(device)]=torch.cat(values,0)
    return out.reshape(n,c,4)


def joint_probs(kind,sp,cross,weight):
    base=sp.log_softmax(-1).unsqueeze(-1)+kind.log_softmax(-1).unsqueeze(1)
    return (base+weight*cross).flatten(1).softmax(-1).reshape_as(base)


def predict_joint(rows,joint,cutoff):
    from v4.student import KINDS
    out=[]
    for r,probs in zip(rows,joint.cpu().tolist()):
        best,kind=max(((i,k) for i in range(len(r["names"])+1) for k in range(4)),key=lambda a:probs[a[0]][a[1]])
        if probs[best][kind]<cutoff:best=0
        out.append(dict(i=r["unit"]["i"],spans=r["unit"]["spans"],kind=KINDS[kind],speaker=r["names"][best-1] if best else None,
                        confidence=probs[best][kind],unknown_probability=sum(probs[0]),
                        kind_confidence=sum(p[kind] for p in probs),
                        candidates=[dict(name=n,probability=sum(p)) for n,p in zip(r["names"],probs[1:])]))
    return out
