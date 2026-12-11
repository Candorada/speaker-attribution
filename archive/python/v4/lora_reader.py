"""Fit and run a quantized Qwen3 4B reader with a locally trained attention adapter."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import time

import torch
import torch.nn.functional as F
from peft import get_peft_model, LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from v4.extract import units
from v4.study import DATA, ROOT, jsonl

BASE = Path(os.environ.get("ATTRIBUTION_QWEN_BASE", str(Path(__file__).resolve().parents[1] / "artifacts/pretrained/Qwen3-4B-Instruct-2507")))
OUT = ROOT / "artifacts/v4/lora"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
KINDS = ("speech","thought","system","mention")
SYSTEM = """Read this passage as a literary editor. For each numbered marker identify its source in the scene. The viewpoint character owns private thoughts. Follow reporting clauses, addressed names, shifts of attention, and the preceding exchange. Classify aloud dialogue as speech, inner words as thought, and messages or displayed status fields as system. A quoted label or term in narration is a mention. Use the character's name as supported by the text, a distinct role for an identifiable unnamed source, or ? if the individual cannot be distinguished. Output exactly one line per marker in order, in the form number|kind|name. For mention use ?. Do not explain."""


def load_source(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]


def batches(units_):
    current=[]
    for u in units_:
        if current and (len(current)>=8 or u["spans"][-1][1]-current[0]["spans"][0][0]>3500):
            yield current
            current=[]
        current.append(u)
    if current:
        yield current


def passage(raw,group):
    lo,hi=group[0]["spans"][0][0],group[-1]["spans"][-1][1]
    margin=max(550,(4600-(hi-lo))//2)
    left=max(0,lo-margin); right=min(len(raw),hi+margin)
    while left<lo and raw[left]&0xc0==0x80:left+=1
    while right<len(raw) and raw[right]&0xc0==0x80:right+=1
    pieces=[]; pos=left
    for i,u in enumerate(group,1):
        for a,b in u["spans"]:
            pieces.extend([raw[pos:a].decode(),f"<{i}>",raw[a:b].decode(),f"</{i}>"])
            pos=b
    pieces.append(raw[pos:right].decode())
    return "".join(pieces)


def examples(rows):
    out=[]
    for doc in rows:
        refs={str(r["spans"]):r for r in doc.get("refs",[])}
        raw=doc["text"].encode()
        for batch in batches(units(doc["text"])):
            answers=[]
            for i,u in enumerate(batch,1):
                ref=refs.get(str(u["spans"]),{})
                answers.append(f"{i}|{ref.get('kind','mention')}|{ref.get('speaker') or '?'}")
            out.append((passage(raw,batch),"\n".join(answers),batch,doc["chapter"]))
    return out


def prompt(tok,prose):
    return tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=prose)],
                                  tokenize=True,add_generation_prompt=True)


def model_and_tokenizer():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,torch_dtype=torch.bfloat16,
          quantization_config=quant,device_map={"":"cuda:0"},attn_implementation="sdpa")
    return model,tok


def save(path,data):
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")


def train(args):
    OUT.mkdir(parents=True,exist_ok=True)
    path=DATA/"train.jsonl"
    signature=dict(base=str(BASE),revision=REVISION,training_sha256=sha256(path.read_bytes()).hexdigest(),
        extractor_sha256=sha256((ROOT/"v4/extract.py").read_bytes()).hexdigest(),epochs=args.epochs,
        seed=9126,rank=8,layers=10,lr=7e-5)
    torch.manual_seed(signature["seed"])
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    base,tok=model_and_tokenizer()
    base.config.use_cache=False
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj"],
        layers_to_transform=list(range(base.config.num_hidden_layers-10,base.config.num_hidden_layers)),
        bias="none",task_type="CAUSAL_LM")
    fit=get_peft_model(base,cfg)
    fit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=[p for p in fit.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=signature["lr"],weight_decay=.01)
    records=[]
    for prose,answer,_,_ in examples(load_source(path)):
        pre=prompt(tok,prose)
        target=tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]
        records.append((pre,target))
    statepath=OUT/"resume.pt"
    history=[]
    epoch0=0; step0=0
    if args.resume:
        state=torch.load(statepath,map_location="cpu",weights_only=True)
        if state["signature"]!=signature:raise ValueError("Incompatible checkpoint")
        for name,p in fit.named_parameters():
            if p.requires_grad:p.data.copy_(state["trainable"][name])
        opt.load_state_dict(state["optimizer"])
        epoch0,step0=state["epoch"],state["next"]
        history=state["history"]
        torch.cuda.set_rng_state(state["cuda_rng"])
        torch.set_rng_state(state["cpu_rng"])
    elif statepath.exists():
        raise FileExistsError("Use --resume for the existing run.")
    def checkpoint(e,j):
        tmp=statepath.with_suffix(".tmp")
        torch.save(dict(signature=signature,trainable={k:v.detach().cpu() for k,v in fit.named_parameters() if v.requires_grad},
            optimizer=opt.state_dict(),epoch=e,next=j,history=history,cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state()),tmp);tmp.replace(statepath)
    for epoch in range(epoch0,args.epochs):
        order=list(range(len(records)));random.Random(signature["seed"]+epoch).shuffle(order)
        fit.train()
        for j in range(step0,len(order)):
            pre,target=records[order[j]]
            ids=torch.tensor([pre+target],device="cuda")
            idx=torch.arange(len(pre)-1,len(pre)+len(target)-1,device="cuda")
            output=fit(input_ids=ids,use_cache=False,logits_to_keep=idx).logits[0].float()
            loss=F.cross_entropy(output,ids[0,len(pre):])
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step();opt.zero_grad(set_to_none=True)
            history.append(float(loss.detach()))
            if (j+1)%25==0 or j==0:
                print(f"epoch={epoch+1} {j+1}/{len(order)} loss={sum(history[-25:])/len(history[-25:]):.3f} time={time.monotonic()-start:.1f}s",flush=True)
                checkpoint(epoch,j+1)
        adapter=OUT/f"epoch-{epoch+1}"
        fit.save_pretrained(adapter,safe_serialization=True)
        tok.save_pretrained(adapter)
        step0=0
        checkpoint(epoch+1,0)
    save(OUT/"training.json",dict(**signature,examples=len(records),updates=len(history),
        trainable_parameters=sum(p.numel() for p in params),seconds_this_invocation=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        bnb_format="NF4 double quantized, bfloat16 compute",last_loss=history[-1]))


def parse_response(answer):
    results={}
    for line in answer.splitlines():
        match=re.fullmatch(r"\s*(\d+)\s*\|\s*(speech|thought|system|mention)\s*\|\s*([^|]*)\s*",line,re.I)
        if match:
            i=int(match[1]);name=match[3].strip()
            if name.casefold() in ("","?","unknown","null","none","unidentified"):name=None
            results[i]=(match[2].lower(),name)
    return results


@torch.inference_mode()
def predict_group(model,tok,prose,group):
    ids=torch.tensor([prompt(tok,prose)],device="cuda")
    out=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,
        max_new_tokens=24*len(group)+16,pad_token_id=tok.eos_token_id,use_cache=True,
        return_dict_in_generate=True,output_scores=True)
    tokens=out.sequences[0,ids.shape[1]:]
    body=tok.decode(tokens,skip_special_tokens=True)
    generated=parse_response(body)
    confidence=[]
    logs=[]
    for token,step_scores in zip(tokens.tolist(),out.scores):
        if token==tok.eos_token_id:break
        logs.append(float(step_scores[0].float().log_softmax(-1)[token]))
        if "\n" in tok.decode([token]):
            confidence.append(math.exp(sum(logs)/len(logs)));logs=[]
    if logs:confidence.append(math.exp(sum(logs)/len(logs)))
    rows=[]
    for i,u in enumerate(group,1):
        if i not in generated:
            if len(group)>1:
                return None
            kind,name="speech",None
        else:
            kind,name=generated[i]
        if kind!="mention":
            rows.append(dict(spans=u["spans"],speaker=name,kind=kind,
                confidence=confidence[i-1] if i<=len(confidence) and i in generated else 0.))
    return rows


def infer(args):
    torch.cuda.reset_peak_memory_stats()
    initiated=time.monotonic()
    base,tok=model_and_tokenizer()
    model=PeftModel.from_pretrained(base,args.adapter).eval() if args.adapter else base.eval()
    docs=load_source(args.source)
    started=time.monotonic(); results=[]
    for d in docs:
        rows=[];raw=d["text"].encode()
        for g in batches(units(d["text"])):
            predicted=predict_group(model,tok,passage(raw,g),g)
            if predicted is None:
                predicted=[r for u in g for r in predict_group(model,tok,passage(raw,[u]),[u])]
            rows.extend(predicted)
        results.append(dict(chapter=d["chapter"],source_sha256=d["source_sha256"],rows=rows))
        print(f"Chapter {d['chapter']} | {len(rows)} groups | {time.monotonic()-started:.1f}s cumulative",flush=True)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    jsonl(args.output,results)
    weights=Path(args.adapter)/"adapter_model.safetensors" if args.adapter else None
    save(args.output.with_suffix(".receipt.json"),dict(seconds=time.monotonic()-started,
         seconds_including_load=time.monotonic()-initiated,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         peak_reserved_bytes=torch.cuda.max_memory_reserved(),model="Qwen3-4B-Instruct-2507 with local LoRA",
         weights_sha256=sha256(weights.read_bytes()).hexdigest() if weights else None,
         adapter=str(args.adapter),base_revision=REVISION,source_sha256=sha256(Path(args.source).read_bytes()).hexdigest(),
         confidence_kind="uncalibrated geometric mean of generated line token probabilities"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    fit=sub.add_parser("train")
    fit.add_argument("--epochs",type=int,default=2)
    fit.add_argument("--resume",action="store_true")
    predict=sub.add_parser("infer")
    predict.add_argument("source",type=Path);predict.add_argument("output",type=Path)
    predict.add_argument("--adapter",type=Path)
    args=cli.parse_args()
    train(args) if args.action=="train" else infer(args)
