"""Reconstruct WikiText articles before shuffling, then freeze exactly 50,000 token IDs."""
from hashlib import sha256
from pathlib import Path
import json
import random
import re
from generate import ROOT, SEED, tokenizer

REVISION="b08601e04326c79dfdd32d625aee71d232d685c3"
def main(name="regular"):
    import pyarrow
    import pyarrow.parquet as pq
    home=Path.home()/".cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots"/REVISION/"wikitext-103-raw-v1"
    paths=sorted(home.glob("train-*.parquet"))
    assert len(paths)==2
    articles=[]
    for file in paths:
        for batch in pq.ParquetFile(file).iter_batches(columns=['text']):
            for line in batch.column(0).to_pylist():
                if re.fullmatch(r"= [^=].*? =",line.strip()):
                    articles.append([])
                if line.strip():
                    assert articles
                    articles[-1].append(line.rstrip())
    order=list(range(len(articles)))
    random.Random(SEED).shuffle(order)
    tok=tokenizer(name)
    selected=[]
    remaining=50_000
    for i in order:
        doc="\n".join(articles[i])
        ids=tok.encode(doc,add_special_tokens=False).ids[:remaining]
        selected.append(dict(index=i,title=articles[i][0].strip(),text_sha256=sha256(doc.encode()).hexdigest(),ids=ids))
        remaining-=len(ids)
        if not remaining:
            break
    assert remaining==0
    data=dict(model=name,seed=SEED,revision=REVISION,pyarrow=pyarrow.__version__,total_documents=len(articles),
              shards={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},documents=selected)
    out=ROOT/'raw'/('corpus-'+name+'.json')
    out.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(len(selected),len(articles),sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    import sys
    main(*sys.argv[1:])
