"""Summarize and verify the complete intervention grid without loading a checkpoint."""
from collections import defaultdict
from itertools import product
import json
import math
def tracing(path,expected):
    records=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(records)==len(expected) and {r['id'] for r in records}==set(expected)
    bins=defaultdict(list)
    grid=set(product(range(16),['residual','mlp','attention'],['subject','last']))
    for record in records:
        assert len(record['sites'])==len(grid) and {tuple(s[:3]) for s in record['sites']}==grid
        for layer,kind,pos,clean,corrupt,restored in record['sites']:
            assert all(math.isfinite(v) and 0<=v<=1 for v in (clean,corrupt,restored))
            bins[layer,kind,pos].append((clean,corrupt,restored))
    sites=[]
    for (layer,kind,pos),values in sorted(bins.items()):
        clean,corrupt,restored=[sum(col)/len(values) for col in zip(*values)]
        den=clean-corrupt
        sites.append(dict(layer=layer+1,kind=kind,position=pos,clean=clean,corrupt=corrupt,restored=restored,recovered=(restored-corrupt)/den if den>0 else None))
    candidates=[s for s in sites if s['kind']=='mlp' and s['position']=='subject' and s['recovered'] is not None]
    return dict(facts=len(expected),sites=sites,strongest=max(candidates,key=lambda s:s['recovered'])['layer'] if candidates else None,
                weakest=min(candidates,key=lambda s:s['recovered'])['layer'] if candidates else None)
