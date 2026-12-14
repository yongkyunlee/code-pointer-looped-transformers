"""Archive the complete per-tokenizer input and target IDs, including the untested donors."""
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path
import json
import platform
import subprocess
import sys
from gates import PAIRS,PROMPTS,save
from prepare import BASE,PINS,cachefile,vocab

def environment():
    lib=Path(sys.prefix)/"lib/python3.12/site-packages"
    paths={n:cachefile(PINS[n],"raven_modeling_minimal.py") for n in ("llama4","llama32","huginn")}
    paths.update(ouro=cachefile(PINS["ouro"],"modeling_ouro.py"),regular=lib/"transformers/models/llama/modeling_llama.py",
                 parcae=lib/"parcae_lm/models/parcae/parcae.py",parcae_injection=lib/"parcae_lm/modules/injection.py")
    sysctls=("hw.model","hw.memsize","hw.logicalcpu","machdep.cpu.brand_string","iogpu.wired_limit_mb")
    return dict(m0_ready=(Path(sys.prefix)/"READY").read_text().splitlines(),python=platform.python_version(),
                hardware={k:subprocess.check_output(["sysctl","-n",k],text=True).strip() for k in sysctls},
                packages={d.metadata["Name"]:d.version for d in distributions() if d.metadata["Name"]},
                model_code_sha256={k:sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})

def main():
    (BASE/"raw/environment.json").write_text(json.dumps(environment(),sort_keys=True,indent=2)+"\n")
    for name in PINS:
        tok=vocab(name)
        def encode(s):return tok.encode(s,add_special_tokens=False).ids
        def item(s,a):
            ids=encode(s)
            after=encode(s+a)
            assert after[:-1]==ids
            return dict(ids=ids,gold=after[-1])
        pairs={}
        for p in PAIRS:
            parts={k:item(p[k],p["new_answer" if k=="new" else "old_answer"]) for k in ("old","new","control")}
            a,b,c=[parts[k]["ids"] for k in ("old","new","control")]
            assert len(a)==len(b)==len(c) and sum(x!=y for x,y in zip(a,b))==1 and a!=c
            assert parts["old"]["gold"]!=parts["new"]["gold"] and parts["control"]["gold"]==parts["old"]["gold"]
            pairs[p["id"]]=parts
        bank={p["id"]:item(p["text"],p["answer"]) for p in PROMPTS}
        save(BASE/"raw"/name/"tokens.json",dict(pairs=pairs,prompts=bank))
if __name__=="__main__":main()
