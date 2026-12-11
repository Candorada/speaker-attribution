"""Compact joint utterance-kind/source ranker on top of frozen MiniBERT evidence."""
from collections import Counter
from functools import lru_cache
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from features import ROOT
from v4.extract import units
from v4.student_features import HASH_SIZE,KINDS,OFFSETS,ROLE_PREFIX,SLOTS,features,hash_token,norm
from v4.student_semantic import DIM,encode

EXPORT=ROOT / "artifacts/v4/student/model"
UN=36
CF=109


def title_key(name):
    cleaned=norm(name)
    return ROLE_PREFIX.sub("",cleaned) or cleaned


def train_priors(chapters):
    counts={k:Counter() for k in KINDS}
    for ch in chapters:
        for r in ch["refs"]:
            if r["speaker"]:
                counts[r["kind"]][title_key(r["speaker"])]+=1
    return {k:{sha256(name.encode("utf-8")).hexdigest():n for name,n in v.items()} for k,v in counts.items()}


def tensors(chapters,priors,device):
    rows=[r for c in chapters for r in c["rows"]]
    n=len(rows)
    un=np.zeros((n,UN),np.float32)
    words=np.zeros((n,4,24),np.int32)
    cf=np.zeros((n,SLOTS,CF+4),np.float32)
    names=np.zeros((n,SLOTS),np.int32)
    edges=np.zeros((n,SLOTS,len(OFFSETS)),np.int32)
    gaps=np.zeros((n,len(OFFSETS)),np.float32)
    sem=np.zeros((n,SLOTS,DIM),np.float32)
    totals=[sum(priors[k].values()) for k in KINDS]
    start=0
    for ch in chapters:
        block=ch["rows"]
        keys=[{title_key(name):j for j,name in enumerate(r["names"])} for r in block]
        for i,r in enumerate(block):
            pos=start+i
            un[pos]=r["un"]
            words[pos]=r["words"]
            if len(r["names"]):sem[pos,:len(r["names"])]=r["sem"]
            for j,name in enumerate(r["names"]):
                nk=title_key(name)
                names[pos,j]=hash_token(nk)
                learned=[math.log1p(priors[k].get(sha256(nk.encode("utf-8")).hexdigest(),0))/math.log1p(max(totals[t],1)) for t,k in enumerate(KINDS)]
                cf[pos,j]=[*r["cand"][j],*learned]
                for t,d in enumerate(OFFSETS):
                    ni=i+d
                    if 0<=ni<len(block):
                        gaps[pos,t]=1/(1+abs(block[ni]["p"]-r["p"])/3)
                        nj=keys[ni].get(nk)
                        if nj is not None:
                            edges[pos,j,t]=1+(start+ni)*SLOTS+nj
        start+=len(block)
    return tuple(torch.from_numpy(a).to(device) for a in (un,words,cf,names,edges,gaps,sem))


class TypedRanker(nn.Module):
    def __init__(self,width=72):
        super().__init__()
        self.bow=nn.Embedding(HASH_SIZE,16,padding_idx=0)
        self.name=nn.Embedding(HASH_SIZE,12,padding_idx=0)
        self.semantic=nn.Sequential(nn.LayerNorm(DIM),nn.Dropout(.23),nn.Linear(DIM,24),nn.GELU())
        self.frame=nn.Sequential(nn.Linear(UN+4*16,width),nn.LayerNorm(width),nn.GELU(),
                                 nn.Dropout(.13),nn.Linear(width,width),nn.GELU())
        self.kinds=nn.Linear(width,len(KINDS))
        self.person=nn.Sequential(nn.Linear(CF+4+12+width+4+24,width),nn.LayerNorm(width),nn.GELU(),
                                  nn.Dropout(.12),nn.Linear(width,width//2),nn.GELU())
        self.score=nn.Linear(width//2,1)
        self.unknown=nn.Sequential(nn.Linear(width+width//2,width//2),nn.GELU(),nn.Linear(width//2,1))
        self.turn=nn.Sequential(nn.Linear(width//2+2*len(OFFSETS),32),nn.GELU(),nn.Linear(32,1))

    def forward(self,un,words,cf,names,edges,gaps,sem):
        token=self.bow(words)
        token=token.sum(-2)/words.ne(0).sum(-1,keepdim=True).clamp(min=1)
        h=self.frame(torch.cat((un,token.flatten(1)),-1))
        kind=self.kinds(h)
        chips=self.name(names)
        if self.training:
            generalize=torch.rand_like(chips[:,:,:1])>.38
            chips=chips*generalize
            cf=torch.cat((cf[:,:,:-4],cf[:,:,-4:]*generalize),dim=-1)
        shared=torch.cat((h,kind.softmax(-1)),-1).unsqueeze(1).expand(-1,names.shape[1],-1)
        candidate=self.person(torch.cat((cf,chips,shared,self.semantic(sem)),-1))
        valid=names.ne(0)
        pooled=candidate.masked_fill(~valid.unsqueeze(-1),-10000.).max(1).values
        pooled=torch.where(valid.any(1,keepdim=True),pooled,torch.zeros_like(pooled))
        null=self.unknown(torch.cat((h,pooled),-1))
        initial=self.score(candidate).squeeze(-1).masked_fill(~valid,-10000.)
        base=torch.cat((null,initial),-1)
        prob=base.softmax(-1)[:,1:].flatten()
        scores=torch.cat((prob.new_zeros(1),prob))[edges.long()]
        gap=gaps.unsqueeze(1).expand_as(scores)
        adjustment=self.turn(torch.cat((candidate,scores*gap,gap),-1)).squeeze(-1)
        final=torch.cat((null,(initial+adjustment).masked_fill(~valid,-10000.)),-1)
        return kind,final,base


@lru_cache(maxsize=3)
def load_model(path,device):
    path=Path(path)
    cfg=json.loads((path/"config.json").read_bytes())
    model=TypedRanker(cfg["width"])
    model.load_state_dict(load_file(str(path/"model.safetensors")))
    return model.eval().to(device),cfg


def predictions(rows,kind_scores,source_scores,cutoff=0.0,temperatures=(1.,1.)):
    kind=(kind_scores/temperatures[0]).softmax(-1).cpu().tolist()
    speakers=(source_scores/temperatures[1]).softmax(-1).cpu().tolist()
    out=[]
    for r,ks,sp in zip(rows,kind,speakers,strict=True):
        k=max(range(len(ks)),key=ks.__getitem__)
        best=max(range(len(sp)),key=sp.__getitem__)
        if sp[best]*ks[k]<cutoff:
            best=0
        src=r["names"][best-1] if best else None
        out.append(dict(i=r["unit"]["i"],spans=r["unit"]["spans"],speaker=src,kind=KINDS[k],
                        confidence=ks[k]*sp[best], kind_confidence=ks[k], unknown_probability=sp[0],
                        candidates=[dict(name=name,probability=p) for name,p in zip(r["names"],sp[1:])]))
    return out


@torch.inference_mode()
def predict_chapter(text,book,state=None,model_dir=EXPORT,device="cpu",return_state=False):
    rows,new_state=features(text,book,units(text),state,device=device)
    encode(text,rows,device)
    model,config=load_model(str(Path(model_dir).resolve()),device)
    result=[]
    if rows:
        ks,sp,_=model(*tensors([dict(rows=rows)],config["priors"],device))
        if "cross" in config:
            from v4.student_cross import encode_pairs,joint_probs,predict_joint,read_logits,runtime
            reader=runtime(str(Path(model_dir).resolve()),device)
            cross=read_logits(reader,encode_pairs(text,rows),device)
            tk,ts=config["temperatures"]
            options=config["cross"]
            joint=joint_probs(ks/tk,sp/ts,cross,options["weight"])
            result=predict_joint(rows,joint,options["cutoff"])
        else:
            result=predictions(rows,ks,sp,config["cutoff"],config["temperatures"])
    return (result,new_state) if return_state else result
