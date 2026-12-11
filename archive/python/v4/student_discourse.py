"""Resolve paragraph subjects and retain weak, text-only antecedent evidence."""
from collections import Counter, defaultdict
import re

from frontend import VERB
from v4.student_features import ACTION,ROLE_PREFIX,norm

VERBAL=re.compile(r"\b(?:"+VERB+r"|uttered|hissed|warned|rasped|breathed|reassured|called out|spat|interjected|ordered|announced|voiced|began speaking|addressed)\b",re.I)
ROLE=re.compile(r"\b(?:the|a|an) ((?:(?:blind|female|male|young|other|beautiful|charming|strange|tall|familiar|armed|red.haired|pale|elderly|blond|noble) )?(?:woman|man|girl|boy|prince|princess|soldier|captain|instructor|professor|teacher|coach|guard|sentinel|archer|huntress|officer|knight|lady|master|saint|doctor|healer|crowd))\b",re.I)
PRONOUN=re.compile(r"\b(he|she|his|her|him)\b",re.I)
INTRO=re.compile(r"\b(?:I am|I'm|my name is|call me)\s+(?:(?:[A-Z][\w'-]+)\s+){0,2}",re.I)


def root(name):
    return ROLE_PREFIX.sub("",norm(name)) or norm(name)


def gender(word):
    return 1 if word.lower() in ("he","his","him","man","boy","male") else -1


class Narrative:
    def __init__(self,text,starts,stops,offsets,units,mentions):
        byte_to_char={x:i for i,x in enumerate(offsets)}
        masked=list(text)
        for u in units:
            for a,b in u["spans"]:
                lo,hi=byte_to_char[a],byte_to_char[b]
                masked[lo:hi]=" "*(hi-lo)
        narrative="".join(masked)
        # A visible name followed by a possessive pronoun or a contiguous subject
        # pronoun supports agreement. Conflicting evidence stays a soft feature.
        nloc=defaultdict(list)
        for name,ends in mentions.items():
            for end in ends:
                pos=end-len(name)
                if 0<=pos<end and narrative[pos:end].strip():
                    nloc[root(name)].append((pos,end))
        ordered=sorted((pos,end,name) for name, ls in nloc.items() for pos,end in set(ls))
        self.sex=Counter();self.role=defaultdict(Counter)
        for i,(pos,end,name) in enumerate(ordered):
            limit=min(end+90,ordered[i+1][0] if i+1<len(ordered) else len(text))
            tail=narrative[end:limit]
            for pp in re.finditer(r"\b(his|her)\b",tail,re.I):
                self.sex[name]+=gender(pp.group())*.5
            follow=re.search(r"[.!?]\s+(He|She)\b",tail)
            if follow:self.sex[name]+=gender(follow.group(1))
            for rr in ROLE.finditer(tail):
                if re.match(r"^\W*(?:was |is |, )?(?:a|an|the) ",tail[:rr.end()],re.I):
                    self.role[rr.group(1).lower()][name]+=2
        self.subject=[];self.last_name=[];self.tag=[];self.pron=[];self.desc=[];self.narr=[]
        self.resolved=[]; self.weights=[]
        recency=Counter()
        cursor=0
        for a,b in zip(starts,stops):
            s=narrative[a:b]
            self.narr.append(s)
            while cursor<len(ordered) and ordered[cursor][0]<a:cursor+=1
            j=cursor
            while j<len(ordered) and ordered[j][0]<b:j+=1
            occ=ordered[cursor:j];cursor=j
            verbs=list(VERBAL.finditer(s)); vb=verbs[-1].start() if verbs else len(s)
            direct=[]
            for pos,end,n in occ:
                local=pos-a
                # Subject evidence is strongest before the reporting verb. Names
                # after a preposition are commonly addressees or objects.
                prior=s[max(0,local-30):local].lower()
                if re.search(r"\b(?:to|at|with|for|from|of|behind|beside|toward|watched|saw|heard)\s+$",prior):continue
                if local<=vb and (ACTION.match(s[end-a:]) or VERBAL.match(s[end-a:].lstrip()) or 
                                   s[end-a:end-a+2] in ("'s","’s") or
                                   (s[:local].strip().lower() in ("","…","...","then,","meanwhile,"))):
                    direct.append((local,n))
            direct_name=direct[-1][1] if direct else None
            rp=re.search(r"(?:^|[.!?…])\s*(?:Then,?\s*)?(He|She|His|Her)\b",s,re.I)
            role=ROLE.search(s[:min(len(s),vb+1)])
            word=role.group(1).lower() if role else ""
            sex=gender(rp.group(1)) if rp else (1 if re.search(r"\b(man|boy|male)\b",word) else -1 if re.search(r"\b(woman|girl|female|huntress)\b",word) else 0)
            weights={n:v*(.08 if sex and self.sex[n]*sex<-.4 else 1.) for n,v in recency.items()}
            if word and self.role.get(word):
                for n,value in self.role[word].items():weights[n]=weights.get(n,0.)+min(2.,value/2.)
            chosen=direct_name
            if not chosen and (rp or role) and weights:
                chosen=max(weights,key=weights.get)
                if weights[chosen]<.18:chosen=None
            if chosen and direct_name and role and len(occ)==1 and (',' in s or ' was ' in s):
                self.role[word][chosen]+=.5
            self.subject.append(direct_name);self.last_name.append(occ[-1][2] if occ else None)
            self.tag.append(bool(verbs));self.pron.append(sex);self.desc.append(word)
            self.resolved.append(chosen)
            self.weights.append(weights)
            for n in list(recency):
                recency[n]*=.74 if s.strip(' "“”\'‘’\n') else .93
                if recency[n]<.04:del recency[n]
            for _,_,n in occ:recency[n]=min(2.,recency[n]+.15)
            if direct_name:recency[direct_name]=min(3.,recency[direct_name]+1.6)
            elif chosen:recency[chosen]=min(2.5,recency[chosen]+.25)
        self.n=len(starts)

    def signals(self,name,p,target):
        n=root(name)
        f=[]
        for j in (p-2,p-1,p,p+1):
            if not 0<=j<self.n:
                f.extend([0.]*8);continue
            f.extend([self.subject[j]==n,self.resolved[j]==n,self.last_name[j]==n,
                self.tag[j] and self.resolved[j]==n, self.tag[j] and self.subject[j]==n,
                min(self.weights[j].get(n,0.)/2.,1.),
                max(-1.,min(1.,self.sex[n]*self.pron[j])),
                min(1.,self.role[self.desc[j]].get(n,0.)) if self.desc[j] else 0.])
        first=INTRO.search(target)
        f.append(bool(first and n in norm(target[first.start():first.end()+30])))
        return f
