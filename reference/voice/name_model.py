"""Optional offline first-name voice hint; score is a spelling model output."""
from functools import lru_cache
import json
import math
from pathlib import Path
import unicodedata as ud

ASSET = Path(__file__).resolve().parents[2] / "Packages/BookVoiceHints/Sources/BookVoiceHints/Resources/name-voice-hints.json"


def normalize(value):
    value = ud.normalize("NFC", ud.normalize("NFC", value).lower()).strip()
    value = value.translate(str.maketrans({"’": "'", "‐": "-", "‑": "-"}))
    if len(value)>40 or sum(ch.isalpha() for ch in value)<2:
        return ""
    if any(not (ud.category(ch)[0] in "LM" or ch in "'-") for ch in value):
        return ""
    return value


def grams(name):
    text = "^"+name+"$"
    return sorted({text[i:i+n] for n in range(1,5) for i in range(len(text)-n+1)})


class NameVoiceModel:
    def __init__(self, path=ASSET):
        self._load(json.loads(Path(path).read_bytes()))

    @classmethod
    def from_dict(cls, data):
        instance=cls.__new__(cls)
        instance._load(data)
        return instance

    def _load(self,data):
        if data["format"]!="name-voice-hint/v1":
            raise ValueError("Unexpected name voice hint format")
        self.data=data
        self.scripts={entry["name"]:entry["ranges"] for entry in data["scripts"]}

    @lru_cache(maxsize=4096)
    def _script(self,ch):
        point=ord(ch)
        return next((s for s,ranges in self.scripts.items() if any(a<=point<=b for a,b in ranges)),None)

    def _spelling(self,name):
        letters=[ch for ch in name if ch.isalpha()]
        if len(letters)<3:
            return None,None
        scripts={self._script(ch) for ch in letters}
        if len(scripts)!=1:
            return None,None
        writing=scripts.pop()
        if writing not in self.data["thresholds"]:
            return None,None
        weights=self.data["weights"]
        supported=sum(name[i:i+2] in weights for i in range(len(name)-1) if name[i].isalpha() and name[i+1].isalpha())
        if supported<2:
            return None,None
        value=self.data["intercept"]+sum(weights.get(g,0.) for g in grams(name))
        return writing,1/(1+math.exp(-max(-60,min(60,value))))

    def predict(self,surface):
        name=normalize(surface)
        for field,source in (("nicknames","nickname"),("seen","known-name")):
            if name in self.data[field]:
                return {"voice":self.data[field][name],"source":source,"score":None}
        script,score=self._spelling(name)
        if score is None:
            return {"voice":"neutral","source":"unknown","score":None}
        low,high=self.data["thresholds"][script]
        voice="male" if score<=low else "female" if score>=high else "neutral"
        return {"voice":voice,"source":"spelling","score":score}
