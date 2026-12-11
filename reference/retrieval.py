"""Ground candidate evidence in a chapter's narrative; every returned word comes from this chapter."""
import re

FAMILIES = (
    "guard guards sentinel sentinels sentry sentries jailer gaoler warden watchman",
    "crowd crowds spectators audience onlookers mob",
    "announcer announcers commentator commentators",
    "spokesperson spokespeople spokesman spokeswoman",
    "officer officers",
    "paramedic paramedics",
    "reporter reporters journalist journalists",
    "prisoner prisoners captive captives",
    "soldier soldiers warrior warriors",
)
ROLE={w:tuple(group.split()) for group in FAMILIES for w in group.split()}
EVIDENCE=set("said asked replied answered spoke called shouted yelled whispered murmured cried laughed smiled nodded turned stepped walked paused looked stared".split())


class GroundedEvidence:
    def __init__(self,raw,prediction,basic):
        ranges=sorted((a,b) for q in prediction["quotes"] for a,b in q["spans"])
        self.paragraphs=[]
        at=0
        for line in re.finditer(rb"[^\r\n]+",raw):
            a,b=line.span();p=a;native=[]
            while at<len(ranges) and ranges[at][1]<=a:at+=1
            k=at
            while k<len(ranges) and ranges[k][0]<b:
                l,r=ranges[k];native.extend(basic(raw[p:max(p,l)].decode(errors="ignore")))
                p=max(p,min(r,b));k+=1
            native.extend(basic(raw[p:b].decode(errors="ignore")))
            if native:self.paragraphs.append((a,b,native))
        self.aliases={p["name"]:p.get("aliases",[]) for p in prediction["cast"]}
        self.basic=basic
        self.cache={}

    def options(self,name,searched):
        if not name:return [],[]
        if name in self.cache:return self.cache[name]
        forms=[tuple(searched),*(tuple(self.basic(a)) for a in self.aliases.get(name,[]))]
        strong={f for f in forms if f}
        if len(searched)>1 and searched[-1] in ROLE:
            forms.extend((w,) for w in ROLE[searched[-1]])
        ordered=sorted({f for f in forms if f},key=lambda f:(-len(f),f))
        hits=[]
        for a,b,tokens in self.paragraphs:
            for i,t in enumerate(tokens):
                matched=next((f for f in ordered if f[0]==t and tuple(tokens[i:i+len(f)])==f),None)
                if matched:
                    k=i+len(matched)
                    grammatical=any(x in EVIDENCE for x in tokens[max(i-2,0):k+3])
                    hits.append((a,b,matched in strong,grammatical,tokens[max(0,i-8):k+11]))
        self.cache[name]=(ordered,hits)
        return ordered,hits

    def get(self,name,searched,a,b):
        forms,hits=self.options(name,searched)
        best=None; best_key=None
        for l,r,canonical,grounded,words in hits:
            gap=max(a-r,l-b,0)
            if gap<230:continue
            # Prefer a name in a reporting or action clause at comparable distance.
            score=gap / ((1.5 if canonical else 1.)*(1.6 if grounded else 1.))
            key=(score,l)
            if best_key is None or key<best_key:best_key,best=key,words
        return forms,best or []
