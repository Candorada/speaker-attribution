"""Portable fixed-width MiniBERT text and evidence features for one eight-candidate group."""
from functools import lru_cache
import math
import re
import numpy as np

LENGTH, SLOTS, NUMERIC = 144,8,8
BASIC=re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
TITLES=set("the mr mrs miss dr sir lady lord master captain professor saint prince princess awakened ascended".split())


class Pieces:
    def __init__(self,path):
        self.vocab={s:i for i,s in enumerate(path.read_text(encoding="utf-8").splitlines())}

    @lru_cache(maxsize=16384)
    def word(self,s):
        if s in self.vocab: return (self.vocab[s],)
        if len(s)>100: return (100,)
        out=[]; a=0
        while a<len(s):
            for b in range(len(s),a,-1):
                piece=("" if not a else "##")+s[a:b]
                if piece in self.vocab:
                    out.append(self.vocab[piece]); a=b; break
            else: return (100,)
        return tuple(out)

    def encode(self,tokens,name):
        out=[]; i=0
        while i<len(tokens):
            if name and tokens[i:i+len(name)]==name:
                out.append(103);i+=len(name)
            else:
                out.extend(self.word(tokens[i]));i+=1
        return out

    def marked_pieces(self,tokens,name):
        ids=[];i=0
        while i<len(tokens):
            if name and tokens[i:i+len(name)]==name:
                for t in name:ids.extend(w+32768 for w in self.word(t))
                i+=len(name)
            else:
                ids.extend(self.word(tokens[i]));i+=1
        return ids

    def marked_forms(self,tokens,forms):
        ids=[];i=0
        while i<len(tokens):
            hit=next((f for f in forms if tokens[i]==f[0] and tuple(tokens[i:i+len(f)])==f),None)
            if hit:
                for t in hit:ids.extend(w+32768 for w in self.word(t))
                i+=len(hit)
            else:
                ids.extend(self.word(tokens[i]));i+=1
        return ids


def basic(s):
    return [t.lower() if t.isascii() else t for t in BASIC.findall(s)]


def groups(doc, prediction, pieces, layout="masked"):
    raw=doc["text"].encode("utf-8")
    quotes=prediction["quotes"]
    if layout=="qa-grounded":
        from reference.retrieval import GroundedEvidence
        evidence=GroundedEvidence(raw,prediction,basic)
    speech=[i for i,q in enumerate(quotes) if q["kind"]=="speech"]
    probs={i:{c["name"]:c["probability"] for c in quotes[i]["candidates"]} for i in speech}
    for pos,i in enumerate(speech):
        q=quotes[i]; spans=q["spans"]; a,b=spans[0][0],spans[-1][1]
        if q["confidence_basis"]=="explicit-tag": continue
        # A detached dialogue fragment with one named actor gets the dedicated native action parser.
        if len(quotes)==1: continue
        ranked=sorted((c for c in q["candidates"] if c["name"]),key=lambda c:-c["probability"])
        slots=[next(c for c in q["candidates"] if not c["name"]),*ranked[:SLOTS-1]]
        left=basic(raw[max(0,a-1500):a].decode(errors="ignore"))
        right=basic(raw[b:b+1100].decode(errors="ignore"))
        utterance=basic(" ".join(raw[s:e].decode() for s,e in spans))
        ids=np.zeros((SLOTS,LENGTH),np.int32)
        features=np.zeros((SLOTS,NUMERIC),np.float32)
        for j,c in enumerate(slots):
            name=c["name"]; tokens=basic(name or "")
            while len(tokens)>1 and tokens[0] in TITLES:tokens=tokens[1:]
            prefix=["participant"] if name else ["unknown","participant"]
            if layout=="named" and name:
                # The actual candidate label gives descriptors such as prison guard
                # semantic content even when narration uses a different surface.
                prefix.extend(basic(name))
            budget=53 if layout=="named" else 62
            seq=[101,*pieces.encode(prefix,[])[:10],102,*pieces.encode(left,tokens)[-budget:],102,
                 *pieces.word("double"),*pieces.encode(utterance,tokens)[:22],102,
                 *pieces.encode(right,tokens)[:50],102]
            if layout in ("qa","qa-grounded"):
                quote=pieces.encode(utterance,[])
                question=pieces.encode(["who","said","these","words","?"],[])
                passage=[*pieces.marked_pieces(left,tokens)[-51:],*pieces.word('"'),*quote[:10],
                         *pieces.word('"'),*pieces.marked_pieces(right,tokens)[:43]]
                if layout=="qa-grounded":
                    forms,context=evidence.get(name,tokens,a,b)
                    passage=[*pieces.marked_forms(left,forms)[-42:],*pieces.word('"'),*quote[:8],
                             *pieces.word('"'),*pieces.marked_forms(right,forms)[:32],102,
                             *pieces.marked_forms(context,forms)[:24]]
                appendix=pieces.encode(basic(name or ""),[])[:8]
                if not any(w>=32768 for w in passage):
                    appendix=[w+32768 for w in appendix]
                cap=14 if layout=="qa-grounded" else 16
                seq=[101 if name else 101+32768,*question,*quote[:cap],102,*passage,102,*appendix,102]
            assert len(seq)<=LENGTH
            ids[j,:len(seq)]=seq
            probability=c["probability"]
            features[j]=[math.log(max(.00001,probability)),probability,float(not name),
                         float(name is not None and name==q["speaker_label"]),
                         *(probs[speech[pos+d]].get(name,0.) if 0<=pos+d<len(speech) else 0.
                           for d in (-1,1,-2,2))]
        yield i,slots,ids,features
