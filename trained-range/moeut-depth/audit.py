"""Recalculate the depth sweep from its downloaded raw ZIP. Run without -O."""
import argparse
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from build import HERE, K1, M5, OURO, sources

sys.path.append(str(K1))
sys.path.append(str(OURO))
from prompts import PROMPTS, classify
from spec import BLOCKS, MODELS, TOL, WINDOW, digest, write_json

DEPTHS = [9, 13.5, 18, 36]
BOUNDARIES = sorted({*range(1, 37), 13.5})
MODELNAMES = ("244M", "1040M")


def read(z, path):
    return json.loads(z.read(path))


def audit_loss(rows):
    assert len(rows) == BLOCKS
    for row in rows:
        assert 0 <= row["bad"] <= WINDOW
        assert (row["nll_sum"] is None) == bool(row["bad"])
        if row["bad"] == 0:
            assert math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0
    bad = sum(r["bad"] for r in rows)
    nll = None if bad else math.fsum(r["nll_sum"] for r in rows) / (BLOCKS * WINDOW)
    return dict(nll=nll, perplexity=math.exp(nll) if nll is not None else None,
                targets=BLOCKS * WINDOW, nonfinite_targets=bad)


def gate(z, path, name, hashes):
    rows = read(z, path + "parity.json")
    width, visits, published, _ = MODELS[name]
    assert len(rows) == len(hashes) == 25
    for i, (r, ref) in enumerate(zip(rows, hashes)):
        assert r == dict(start=4*i, native=ref, hooked=ref, calls=4*width*visits,
                         dtype="torch.float16", shape=[4, 40, 8000])
    val = read(z, path + "native-validation.json")
    loss = audit_loss(val)
    assert abs(loss["nll"] - read(z, path + "gate-ok.json")["nll"]) < 1e-12
    assert abs(loss["nll"] - math.log(published)) <= TOL
    checks = read(z, path + "exit-checks.json")
    assert set(checks) == {str(d) for d in DEPTHS}
    assert all(r["separate"] == r["shared"] for r in checks.values())
    assert checks["9"]["shared"] == hashes[0]
    return dict(parity_batches=len(rows), matched_logits=len(rows)*4*40*8000,
                calls_per_batch=4*width*visits, published_ppl=published, **loss), val


def answers(z, path, depth, tok):
    rows = read(z, path + f"answers-{depth}.json")
    assert [r["id"] for r in rows] == list(PROMPTS)
    for r in rows:
        k, stop, tail = r["id"], r["stop"], r["tokens"]
        assert r["depth"] == depth and 0 <= len(tail) <= 8
        assert stop in ("limit", "newline", "eos", "nonfinite")
        assert (stop != "limit" or len(tail) == 8) and (stop != "nonfinite" or len(tail) < 8)
        assert all(0 <= t < 8000 for t in tail)
        if tok is not None:
            assert r["input_ids"] == tok.encode(PROMPTS[k]["text"])
            assert (tok.eos_id() in tail) == (stop == "eos")
            if stop == "eos":
                assert tail[-1] == tok.eos_id()
            full = tok.decode(tail[:-1] if stop == "eos" else tail)
            assert ("\n" in full) == (stop == "newline")
            assert full.partition("\n")[0] == r["text"]
        assert r["label"] == ("nonfinite" if stop == "nonfinite" else classify(k, r["text"])[0])
    labels = {r["id"]: r["label"] for r in rows}
    return dict(labels=labels, counts=dict(Counter(labels.values())))


def growth(z, path, bank, tok):
    probe, = read(z, path + "zero-nudge.json")
    assert probe["id"] == "control" and probe["distances"] == [0.0]*len(BOUNDARIES)
    rows = read(z, path + "growth.json")
    assert len(rows) == len(bank) == 100
    for i, (r, p) in enumerate(zip(rows, bank)):
        assert (r["id"], r["seed"]) == (p["id"], 51000+i)
        if tok is not None:
            assert r["input_ids"] == tok.encode(p["text"])
        assert r["dtype"] in ("torch.float32", "torch.float16")
        assert len(r["distances"]) == len(BOUNDARIES)
        assert r["norm"] > 0 and abs(r["distances"][0]/r["norm"] - .001) <= 1e-5
        assert all(v is None or (math.isfinite(v) and v >= 0) for v in r["distances"])
    dist = np.array([r["distances"] for r in rows], dtype=np.float64)
    ratios = dist / dist[:, :1]
    samples = np.random.default_rng(51017).integers(0, len(rows), (2000, len(rows)))
    curve = []
    for d, col in zip(BOUNDARIES, ratios.T):
        valid = np.isfinite(col)
        g = low = high = None
        if valid.all():
            with np.errstate(divide="ignore"):
                logs = np.log(col)
                g = float(np.exp(logs.mean()))
                low, high = np.quantile(np.exp(logs[samples].mean(1)), [.025, .975]).tolist()
        curve.append(dict(visit=d, geometric_mean=g, lower=low, upper=high,
                          undefined=int((~valid).sum())))
    return curve


def accumulate(a, b):
    """Sum integer intersection histograms, including a bin for invalid pairs."""
    k = a.shape[-1]
    valid = (a[..., 0] >= 0) & (b[..., 0] >= 0)
    shared = (a[..., :, None] == b[..., None, :]).any(-1).sum(-1)
    return np.bincount(np.where(valid, shared, k+1).ravel(), minlength=k+2)


def curve(hist):
    result = []
    for h in hist:
        k = len(h)-2
        count = int(h.sum())
        bad = int(h[-1])
        shared = np.arange(k+1)
        valid = count > 0 and not bad
        result.append(dict(count=count, invalid=bad,
                           jaccard=float(np.dot(h[:-1], shared/(2*k-shared))/count) if valid else None,
                           equal=float(h[k]/count) if valid else None))
    return result


def routes(z, path, name, prompts, k1):
    width, _, _, _ = MODELS[name]
    heads, mlp_k, mlp_experts, att_experts = (4,16,387,10) if width == 2 else (6,24,565,12)
    hist = {}
    coords = [(p,r) for r in range(36) for p in range(width)]
    for start in range(0,100,4):
        with np.load(io.BytesIO(z.read(path + f"routes-{start:03d}.npz"))) as a:
            assert np.array_equal(a["visits"], coords)
            assert a["docs"].tolist() == [r["doc"] for r in prompts[start:start+4]]
            for site in ("mlp","v","o"):
                ids = a[site]
                k, n = (mlp_k, mlp_experts) if site == "mlp" else (2, att_experts)
                shape = (36*width,4,40) + (() if site == "mlp" else (heads,)) + (k,)
                assert ids.shape == shape and ids.dtype == np.int16
                invalid = ids[...,0] == -1
                assert (ids[invalid] == -1).all() and ((ids >= -1) & (ids < n)).all()
                assert (np.diff(np.sort(ids[~invalid],axis=-1),axis=-1)>0).all()
                for p in range(width):
                    key = f"{site}-{p+1}"
                    h = hist.setdefault(key, np.zeros((2,36,k+2), dtype=np.int64))
                    visits = ids[p::width]
                    for r, current in enumerate(visits):
                        if r:
                            h[0,r] += accumulate(current, visits[r-1])
                        h[1,r] += accumulate(current, visits[8])
    curves = {k:dict(previous=curve(h[0]), native=curve(h[1])) for k,h in hist.items()}
    original = k1["r1"]["clean"]["observed_jaccard"]
    np.testing.assert_allclose([r["jaccard"] for r in curves["mlp-1"]["native"][:9]],
                               original, rtol=0, atol=1e-12)
    for key, pair in curves.items():
        total = 4000 * (1 if key.startswith("mlp") else heads)
        assert pair["previous"][0]["count"] == 0 and pair["native"][8]["jaccard"] == 1
        assert all(r["count"] == total for r in pair["previous"][1:]+pair["native"])
    return curves


def audit(archive, tok=None):
    assert __debug__, "Run the evidence checks without python -O"
    with ZipFile(archive) as z:
        run = read(z, "raw/run.json")
        assert run["status"] == "complete" and run["cards"] == ["Tesla T4"]*2
        for name, body in sources().items():
            assert z.read("source/"+name) == body
            assert hashlib.sha256(body).hexdigest() == run["source_sha256"][name]
        for name, expected in json.loads((K1/"data-sha256.json").read_text()).items():
            assert hashlib.sha256(z.read("raw/data/"+name)).hexdigest() == expected
        prompts = [json.loads(l) for l in z.read("raw/data/prompts.jsonl").splitlines()]
        bank = [json.loads(l) for l in (M5/"prompts.jsonl").read_text().splitlines()]
        pins = json.loads((HERE/"k1-logit-hashes.json").read_text())
        prior = json.loads((K1/"summary.json").read_text())["models"]
        gates = [read(z,f"raw/{name}/gate-ok.json")["timestamp"] for name in MODELNAMES]
        output = {}
        for name in MODELNAMES:
            path = f"raw/{name}/"
            tm = {p: read(z,path+p+"-time.json") for p in ("gate","main")}
            assert all(t["gpu"] == "Tesla T4" and int(t["card"]) == MODELNAMES.index(name)
                       and run["start"] <= t["start"] <= t["end"] <= run["end"] for t in tm.values())
            assert tm["main"]["start"] >= max(gates)
            native, orig = gate(z,path,name,pins[name])
            panel = read(z,path+"validation.json")
            assert panel["9"] == orig and set(panel) == {str(d) for d in DEPTHS}
            overlaps = routes(z,path,name,prompts,prior[name])
            gains = growth(z,path,bank,tok)
            depths = {}
            earliest_break = earliest_loss = None
            for d in DEPTHS:
                loss = audit_loss(panel[str(d)])
                answers_at_d = answers(z,path,d,tok)
                if d == 9:
                    correct = [k for k,v in answers_at_d["labels"].items() if v == "correct"]
                retained = sum(answers_at_d["labels"][k] == "correct" for k in correct)
                unknown = sum(answers_at_d["labels"][k] == "nonfinite" for k in correct)
                if d > 9 and earliest_break is None and correct and retained+unknown <= len(correct)/2:
                    earliest_break = d
                if loss["nll"] is not None and loss["nll"] >= native["nll"]+1 and earliest_loss is None:
                    earliest_loss = d
                width = MODELS[name][0]
                calls = int(d*width)
                endpoints = [(calls+width-1-p)//width for p in range(width)]
                depths[str(d)] = dict(layer_calls=calls, last_visit_by_layer=endpoints, **loss,
                    **answers_at_d, native_correct=len(correct), retained=retained, retention_unknown=unknown)
            late = [r for pair in overlaps.values() for r in pair["previous"][18:]]
            fixed = False if any(r["equal"] is not None and r["equal"] < 1 for r in late) else (
                None if any(r["equal"] is None for r in late) else True)
            losses = [depths[str(d)]["nll"] for d in DEPTHS[1:]]
            plateau = None if None in losses else max(losses)-min(losses) <= 0.1
            output[name] = dict(gate=native, depths=depths, growth=gains, routes=overlaps,
                sampled_cloze_break=earliest_break, first_one_nat_increase=earliest_loss,
                fixed_expert_sets=fixed, post_native_plateau=plateau, phases=tm)
        hrs=(run["end"]-run["start"])/3600
        return dict(status="audited", archive_sha256=digest(archive), tokenizer_replayed=tok is not None,
                    cards=run["cards"], measured_notebook_hours=hrs, measured_device_hours=2*hrs,
                    models=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--tokenizer",type=Path,help="K1 SentencePiece model for replaying token IDs and decoded text")
    args=parser.parse_args()
    tok=None
    if args.tokenizer:
        from sentencepiece import SentencePieceProcessor
        from spec import TOKEN_SHA, verified
        tok=SentencePieceProcessor(model_file=str(verified(args.tokenizer,TOKEN_SHA)))
    write_json(args.out,audit(args.archive,tok))
