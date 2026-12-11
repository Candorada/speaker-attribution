"""Score contextual speaker candidates with the released MiniLM encoder."""
import torch
from torch import nn
from transformers import BertConfig, BertModel


class SpeakerReader(nn.Module):
    def __init__(self, encoder_config):
        super().__init__()
        config=BertConfig.from_dict(encoder_config)
        config._attn_implementation="eager"
        self.encoder=BertModel(config,add_pooling_layer=False)
        self.use_qa=bool(encoder_config.get("phone_qa",False))
        h=config.hidden_size
        if self.use_qa:self.qa=nn.Linear(h,2)
        self.head=nn.Sequential(nn.LayerNorm(2*h),nn.Linear(2*h,96),nn.GELU(),
                                nn.Dropout(.15),nn.Linear(96,4))
        self.evidence=nn.Sequential(nn.Linear(12,40),nn.GELU(),nn.Dropout(.1),nn.Linear(40,1))
        nn.init.zeros_(self.evidence[-1].weight);nn.init.zeros_(self.evidence[-1].bias)

    def forward(self,input_ids,numeric):
        valid=input_ids.ne(0)
        if self.use_qa:
            marked_words=input_ids.ge(32768)
            real_ids=torch.where(marked_words,input_ids-32768,input_ids)
            closed=real_ids.eq(102).to(torch.int32)
            types=(closed.cumsum(1)-closed).clamp(max=1)
            encoded=self.encoder(real_ids,attention_mask=valid,token_type_ids=types,return_dict=False)[0]
            mask=marked_words.unsqueeze(-1).to(encoded.dtype)
        else:
            encoded=self.encoder(input_ids,attention_mask=valid,return_dict=False)[0]
            mask=input_ids.eq(103).unsqueeze(-1).to(encoded.dtype)
        marked=(encoded*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1.)
        base=self.head(torch.cat((encoded[:,0],marked),dim=-1))
        delta=self.evidence(torch.cat((base,numeric),dim=-1)).squeeze(-1)
        scores=numeric[:,0]*.45+base[:,0]*.55+delta
        if self.use_qa:
            # Start and end are independently supervised by the public QA initializer.
            span=self.qa(encoded).masked_fill(~marked_words.unsqueeze(-1),-100.)
            scores=scores+span.amax(1).mean(-1)*.52
        return scores.unsqueeze(-1)
