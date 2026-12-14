# E2-E4 moeut-router-signals: exit signals, expert cache, domains. Kaggle GPU T4 x2, Internet on.
import glob, hashlib, json, os, subprocess, sys, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
T = Path('/kaggle/temp'); T.mkdir(exist_ok=True)
W = Path(tempfile.mkdtemp(dir=T, prefix='e2-'))
OUT = Path('/kaggle/working')
WORKER = r'''
import glob, gzip, hashlib, itertools, json, subprocess, sys, sysconfig, time, traceback
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np, torch, torch.nn.functional as F

HF_REPO, HF_REV = "robertcsordas/moeut_training_checkpoints", "552584d4db191b9dfe2f9200f822e178e3cac2ed"
TRAIN_REV = "521093a88007524b7ec9112be78769eb0d7c465f"
C4_REV, C4_FILE = "1ddc917116b730e1859edef32896ec5c16be51d0", "en/c4-validation.00000-of-00008.json.gz"
C4_SHA = "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f"
TOKEN_FILE = "cache/C4/C4-en-8000/tokenizer.model.model"
TOKEN_SHA = "a2facea64c6a97a9b37c152d37f6caa5581d5b463ed25ec0a75daf5c9dc889ba"
MODELS = {"244M": (2, "8c1b5e09dadec63c03e26eeed36966dc088c94f4d2807b10b8c7aa0fca835638", (2768.965779993898, 2633.1490562426643)),
          "1040M": (4, "22f6c61865a6dfee3ff65675dedb62d195ad385a9bc18dafb9d453cb80a968ad", (2562.541737317302, 2365.103389313341))}
WINDOW, EXIT_WINDOWS, NATIVE, SEED = 1024, 32, 9, 1729
DOMAINS = ("prose", "code", "json", "math")
FRACTIONS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(cache, gsm8k):
    import sentencepiece as spm
    from huggingface_hub import hf_hub_download
    root = cache / "moeut_training_code"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1",
                    "https://github.com/RobertCsordas/moeut_training_code.git", TRAIN_REV], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "-q", "--detach", TRAIN_REV], check=True)
    tok_path = hf_hub_download(HF_REPO, TOKEN_FILE, revision=HF_REV, cache_dir=cache / "hf")
    assert digest(tok_path) == TOKEN_SHA
    (cache / "tokenizer.model").symlink_to(tok_path)
    shard = hf_hub_download("allenai/c4", C4_FILE, repo_type="dataset", revision=C4_REV, cache_dir=cache / "hf")
    assert digest(shard) == C4_SHA
    tok = spm.SentencePieceProcessor(model_file=str(cache / "tokenizer.model"))
    stream, n = [], EXIT_WINDOWS * WINDOW + 1
    prose, long_docs = [], []
    with gzip.open(shard, "rt", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            text = json.loads(line)["text"]
            if not text:
                continue
            if len(stream) < n:
                stream.extend(tok.encode(text + "<STORY_SEP>"))
            if line_id < 3000:
                continue
            ids = tok.encode(text)
            if len(ids) >= 1024 and len(long_docs) < 4:
                long_docs.append(dict(doc=line_id, text=text, ids=ids[:1024]))
            elif len(ids) >= 256 and len(prose) < 32:
                prose.append(ids[:256])
            if len(long_docs) == 4 and len(prose) == 32:
                break
    np.save(cache / "stream.npy", np.asarray(stream[:n], dtype="<u2"))
    (cache / "e3_docs.json").write_text(json.dumps(long_docs))

    def first_tokens(paths):
        rows = []
        for p in paths:
            try:
                ids = tok.encode(Path(p).read_text(encoding="utf-8"))
            except (UnicodeDecodeError, OSError):
                continue
            if len(ids) >= 256:
                rows.append((p, ids[:256]))
            if len(rows) == 32:
                break
        return rows

    stdlib = sysconfig.get_paths()["stdlib"]
    code = first_tokens(sorted(glob.glob(stdlib + "/*.py")))
    jsons = first_tokens(sorted(glob.glob("/usr/local/lib/python3*/dist-packages/**/*.json", recursive=True)))
    questions = [json.loads(l)["question"] for l in Path(gsm8k).read_text().splitlines()]
    joined = tok.encode("\n\n".join(questions))
    math = [joined[i * 256:(i + 1) * 256] for i in range(32)]
    domains = dict(prose=prose, code=[r[1] for r in code], json=[r[1] for r in jsons], math=math)
    assert all(len(v) == 32 and all(len(s) == 256 for s in v) for v in domains.values()), {k: len(v) for k, v in domains.items()}
    (cache / "domains.json").write_text(json.dumps(dict(seqs=domains, code_files=[r[0] for r in code],
                                                        json_files=[r[0] for r in jsons])))
    for name, spec in MODELS.items():
        path = hf_hub_download(HF_REPO, "checkpoints/C4_" + name + ".ckpt", revision=HF_REV, cache_dir=cache / "hf")
        assert digest(path) == spec[1], name
        (cache / f"C4_{name}.ckpt").symlink_to(path)


def restore(name, cache):
    import sentencepiece as spm
    sys.path.insert(0, str(cache / "moeut_training_code"))
    import main as upstream
    from framework.helpers import ArgumentParser
    from tasks.transformer_lm_mixin import TransformerLMMixin
    tok = spm.SentencePieceProcessor(model_file=str(cache / "tokenizer.model"))
    state = torch.load(cache / f"C4_{name}.ckpt", map_location="cpu", weights_only=False)
    with patch.object(sys, "argv", ["moeut-restore"]):
        parser = ArgumentParser()
        upstream.register_args(parser)
        args = parser.from_dict(state["run_invariants"]["args"])
    builder = TransformerLMMixin()
    builder.train_set = SimpleNamespace(vocabulary=tok)
    builder.helper = SimpleNamespace(args=args, log=lambda *a: None)
    model = builder.create_model()
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).eval()
    assert list(model.unique_layers) * NATIVE == list(model.layers)
    return model.cuda(), MODELS[name][0]


def capture(model, width, x, y=None):
    """Native 9-pass forward. Per MLP call: IDs and router stats. Per pass: head readout."""
    B, Tn = x.shape
    calls, heads = [], []

    def bt(t):
        # Route tensors are batch-first in K1's traces; accept time-first or flattened layouts too.
        if tuple(t.shape[:2]) == (B, Tn):
            return t
        if tuple(t.shape[:2]) == (Tn, B):
            return t.transpose(0, 1)
        return t.reshape(B, Tn, *t.shape[1:])

    def topk(activated, k, native):
        weights, ids = native(activated, k)
        a = bt(activated.float())
        top = a.topk(k + 1, dim=-1).values
        p = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
        calls.append(dict(ids=bt(ids).cpu(), n=a.shape[-1], w=bt(weights.float()).mean(-1).cpu(),
                          margin=(top[..., k - 1] - top[..., k]).cpu(),
                          ent=(-(p * (p + 1e-12).log()).sum(-1)).cpu()))
        return weights, ids

    def take(module, args, state):
        if y is None or (len(calls)) % width:
            return
        z = model.gen_output(state, None).transpose(0, 1).float()
        lp = z.log_softmax(-1)
        heads.append(dict(maxprob=lp.max(-1).values.exp().cpu(), top=z.argmax(-1).cpu(),
                          nll=(-lp.gather(-1, y[..., None])[..., 0]).cpu()))

    with ExitStack() as stack:
        for block in model.unique_layers:
            stack.enter_context(patch.object(block.pkm, "topk", lambda a, k, native=block.pkm.topk: topk(a, k, native)))
            stack.callback(block.register_forward_hook(take).remove)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            scores, _ = model(x.T.contiguous(), None, None)
    assert len(calls) == NATIVE * width and (y is None or len(heads) == NATIVE)
    return calls, heads, scores.transpose(0, 1)


def multihot(ids, n):
    h = torch.zeros(*ids.shape[:-1], n, dtype=torch.bool)
    h.scatter_(-1, ids.long(), True)
    return h


def exit_curves(S, nll, top):
    """S: dict of signal -> [N, 9] with larger meaning exit. Returns mean passes, NLL and agreement per threshold."""
    N = nll.shape[0]
    final = top[:, -1]
    out = {}
    for name, s in S.items():
        rows = []
        for q in range(2, 100, 2):
            tau = float(np.percentile(s, q))
            mask = s >= tau
            mask[:, -1] = True
            e = mask.argmax(1)
            rows.append([q, round(float(e.mean() + 1), 4), round(float(nll[np.arange(N), e].mean()), 5),
                         round(float((top[np.arange(N), e] == final).mean()), 5)])
        out[name] = rows
    out["fixed"] = [[p + 1, p + 1, round(float(nll[:, p].mean()), 5), round(float((top[:, p] == final).mean()), 5)]
                    for p in range(NATIVE)]
    changed = top != final[:, None]
    settle = np.where(changed.any(1), NATIVE - np.argmax(changed[:, ::-1], 1), 0)
    out["oracle"] = [[0, round(float(settle.mean() + 1), 4), round(float(nll[np.arange(N), settle].mean()), 5), 1.0]]
    return out


def lru(requests_per_token, capacity):
    cache, hits, total = OrderedDict(), 0, 0
    for token in requests_per_token:
        for key in token:
            total += 1
            if key in cache:
                hits += 1
                cache.move_to_end(key)
            else:
                cache[key] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
    return hits / total


@torch.no_grad()
def run(name, cache, out_path):
    from sklearn.linear_model import LogisticRegression
    torch.manual_seed(SEED)
    model, width = restore(name, cache)
    result = dict(model=name, width=width)
    t0 = time.time()
    # E2: exit signals on 32 validation windows.
    stream = np.load(cache / "stream.npy")
    sig = {k: [] for k in ("maxprob", "top", "nll", "weight", "margin", "neg_entropy", "overlap")}
    for i in range(0, EXIT_WINDOWS, 2):
        chunk = np.stack([stream[j * WINDOW:(j + 1) * WINDOW + 1] for j in (i, i + 1)])
        z = torch.as_tensor(chunk.astype(np.int64), device="cuda")
        calls, heads, scores = capture(model, width, z[:, :-1], z[:, 1:])
        if i == 0:
            ref = F.cross_entropy(scores.float().transpose(1, 2), z[:, 1:], reduction="none").double().sum(1).cpu().numpy()
            result["gate_first_windows"] = ref.tolist()
            assert np.allclose(ref, MODELS[name][2], rtol=1e-9, atol=0), (ref, MODELS[name][2])
        n = calls[0]["n"]
        for key, field in (("maxprob", "maxprob"), ("top", "top"), ("nll", "nll")):
            sig[key].append(torch.stack([h[field] for h in heads], -1).reshape(-1, NATIVE).numpy())
        per_pass = lambda f: torch.stack([torch.stack([calls[p * width + l][f] for l in range(width)]).mean(0)
                                          for p in range(NATIVE)], -1).reshape(-1, NATIVE).numpy()
        sig["weight"].append(per_pass("w"))
        sig["margin"].append(per_pass("margin"))
        sig["neg_entropy"].append(-per_pass("ent"))
        ov = []
        for p in range(NATIVE):
            if p == 0:
                ov.append(torch.zeros(2, WINDOW))
                continue
            vals = []
            for l in range(width):
                a, b = multihot(calls[p * width + l]["ids"], n), multihot(calls[(p - 1) * width + l]["ids"], n)
                vals.append((a & b).sum(-1) / (a | b).sum(-1))
            ov.append(torch.stack(vals).float().mean(0))
        sig["overlap"].append(torch.stack(ov, -1).reshape(-1, NATIVE).numpy())
    sig = {k: np.concatenate(v) for k, v in sig.items()}
    result["e2"] = exit_curves({k: sig[k] for k in ("maxprob", "weight", "margin", "neg_entropy", "overlap")},
                               sig["nll"], sig["top"])
    result["e2_tokens"] = int(sig["nll"].shape[0])
    print(name, "E2 done", round(time.time() - t0), flush=True)
    # E3: decode-order expert requests on 4 long documents.
    docs = json.loads((cache / "e3_docs.json").read_text())
    x = torch.tensor([d["ids"] for d in docs], device="cuda")
    calls, _, _ = capture(model, width, x)
    n = calls[0]["n"]
    stored = width * n
    tokens = []
    distinct = []
    for d in range(len(docs)):
        for t in range(1024):
            keys = [(c % width, int(e)) for c in range(len(calls)) for e in calls[c]["ids"][d, t]]
            tokens.append(keys)
            distinct.append(len(set(keys)))
    result["e3"] = dict(stored=stored, experts_per_call=int(calls[0]["ids"].shape[-1]), calls_per_token=len(calls),
                        distinct_per_token=float(np.mean(distinct)),
                        hit=[[f, round(lru(tokens, max(1, int(f * stored))), 5)] for f in FRACTIONS],
                        docs=[d["doc"] for d in docs])
    print(name, "E3 done", round(time.time() - t0), flush=True)
    # E4: domain and pass from expert sets.
    dom = json.loads((cache / "domains.json").read_text())["seqs"]
    feats = {p: [] for p in range(NATIVE)}
    labels, seq_index = [], []
    for di, d in enumerate(DOMAINS):
        for s in range(0, 32, 8):
            x = torch.tensor(dom[d][s:s + 8], device="cuda")
            calls, _, _ = capture(model, width, x)
            for p in range(NATIVE):
                feats[p].append(torch.cat([multihot(calls[p * width + l]["ids"], n) for l in range(width)], -1)
                                .reshape(-1, width * n).numpy())
            labels.extend([di] * (8 * 256))
            seq_index.extend(np.repeat(np.arange(s, s + 8), 256).tolist())
    labels, seq_index = np.array(labels), np.array(seq_index)
    feats = {p: np.concatenate(v).astype(np.float32) for p, v in feats.items()}
    train, test = seq_index < 24, seq_index >= 24
    domain_acc = []
    for p in range(NATIVE):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(feats[p][train], labels[train])
        domain_acc.append(round(float(clf.score(feats[p][test], labels[test])), 4))
    rng = np.random.default_rng(SEED)
    tr = rng.choice(np.flatnonzero(train), 4096, replace=False)
    te = rng.choice(np.flatnonzero(test), 2048, replace=False)
    Xtr = np.concatenate([feats[p][tr] for p in range(NATIVE)])
    ytr = np.repeat(np.arange(NATIVE), len(tr))
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    pass_acc = [round(float(clf.score(feats[p][te], np.full(len(te), p))), 4) for p in range(NATIVE)]
    counts = np.stack([np.stack([feats[p][labels == di, :n].mean(0) for di in range(4)]) for p in range(NATIVE)])
    share = counts / counts.sum(1, keepdims=True).clip(1e-12)
    result["e4"] = dict(domain_acc=domain_acc, pass_acc=pass_acc, chance_domain=0.25, chance_pass=round(1 / NATIVE, 4),
                        layer0_pref=share.argmax(1).tolist(), layer0_share=np.round(share.max(1), 3).tolist(),
                        layer0_use=np.round(counts.mean(1), 4).tolist())
    result["seconds"] = time.time() - t0
    result["gpu"] = torch.cuda.get_device_name()
    Path(out_path).write_text(json.dumps(result))
    print(name, "done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), sys.argv[3])
    else:
        try:
            run(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
        except Exception:
            traceback.print_exc()
            raise
'''
(W / 'worker.py').write_text(WORKER)
t0 = time.time()
# GSM8K test questions for the math domain, read with the Kaggle image's pandas.
import pandas as pd
from huggingface_hub import hf_hub_download, HfApi
gsm = hf_hub_download('openai/gsm8k', 'main/test-00000-of-00001.parquet', repo_type='dataset', cache_dir=str(W / 'hf'))
(W / 'gsm8k.jsonl').write_text(''.join(json.dumps(dict(question=q)) + '\n' for q in pd.read_parquet(gsm)['question']))
env = dict(os.environ, UV_CACHE_DIR=str(W / 'wheels'), UV_PYTHON_INSTALL_DIR=str(W / 'py'), UV_LINK_MODE='hardlink',
           HF_HUB_DISABLE_XET='1', PYTHONHASHSEED='1729', OMP_NUM_THREADS='2', WANDB_MODE='disabled')
env.pop('PYTHONPATH', None)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(W / 'tool'), 'uv==0.8.22'], check=True, env=env)
uv = str(W / 'tool/bin/uv')
subprocess.run([uv, 'venv', '-q', '--python', '3.11', str(W / 'env')], check=True, env=env)
py = str(W / 'env/bin/python')
subprocess.run([uv, 'pip', 'install', '-q', '--python', py, 'torch==2.3.1', 'triton==2.3.1', 'numpy==1.26.4',
                'scipy==1.13.1', 'scikit-learn==1.5.2', 'wandb==0.18.7', 'sentencepiece==0.2.1',
                'huggingface-hub==0.36.0', 'matplotlib==3.9.2', 'psutil==6.1.0', 'tqdm==4.67.1',
                'requests==2.32.4', 'packaging==24.2'], check=True, env=env)
cache = W / 'cache'; cache.mkdir()
subprocess.run([py, '-u', str(W / 'worker.py'), 'prepare', str(cache), str(W / 'gsm8k.jsonl')], check=True, env=env)
print('setup', round(time.time() - t0), 's', flush=True)
jobs = {}
for card, name in enumerate(('244M', '1040M')):
    log = open(W / f'{name}.log', 'w')
    jobs[name] = (subprocess.Popen([py, '-u', str(W / 'worker.py'), 'run', name, str(cache), str(OUT / f'e2-{name}.json')],
                                   env=dict(env, CUDA_VISIBLE_DEVICES=str(card)), stdout=log, stderr=subprocess.STDOUT), log)
while any(p.poll() is None for p, _ in jobs.values()):
    time.sleep(60)
    for name in jobs:
        lines = (W / f'{name}.log').read_text().splitlines()
        print(name, lines[-1] if lines else '', flush=True)
for name, (p, log) in jobs.items():
    log.close()
    print('====', name, 'exit', p.returncode, flush=True)
    print('\n'.join((W / f'{name}.log').read_text().splitlines()[-15:]), flush=True)

# E3 regular MoEs: the same 4 documents, router top-k from the Hugging Face forward pass, same LRU simulation.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
docs = json.loads((cache / 'e3_docs.json').read_text())


def lru(requests_per_token, capacity):
    lru_cache, hits, total = OrderedDict(), 0, 0
    for token in requests_per_token:
        for key in token:
            total += 1
            if key in lru_cache:
                hits += 1
                lru_cache.move_to_end(key)
            else:
                lru_cache[key] = None
                if len(lru_cache) > capacity:
                    lru_cache.popitem(last=False)
    return hits / total


regular = {}
for repo in ('ibm-granite/granite-3.1-1b-a400m-base', 'allenai/OLMoE-1B-7B-0924'):
    try:
        sha = HfApi().model_info(repo).sha
        tok = AutoTokenizer.from_pretrained(repo, revision=sha)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=sha, torch_dtype=torch.float16, device_map='auto')
        model.eval()
        cfg = model.config
        k, n, layers = cfg.num_experts_per_tok, getattr(cfg, 'num_local_experts', None) or cfg.num_experts, cfg.num_hidden_layers
        tokens, distinct = [], []
        for d in docs:
            ids = tok(d['text'], return_tensors='pt').input_ids[:, :1024].to(model.device)
            with torch.no_grad():
                out = model(ids, output_router_logits=True)
            sel = [r.float().topk(k, dim=-1).indices.cpu() for r in out.router_logits]
            assert len(sel) == layers and sel[0].shape[0] == ids.shape[1], (len(sel), sel[0].shape)
            for t in range(ids.shape[1]):
                keys = [(l, int(e)) for l in range(layers) for e in sel[l][t]]
                tokens.append(keys)
                distinct.append(len(set(keys)))
        stored = layers * n
        regular[repo] = dict(sha=sha, stored=stored, experts_per_call=k, calls_per_token=layers,
                             distinct_per_token=float(np.mean(distinct)), tokens=len(tokens),
                             hit=[[f, round(lru(tokens, max(1, int(f * stored))), 5)] for f in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8)])
        print(repo, regular[repo], flush=True)
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        traceback.print_exc()
        regular[repo] = dict(error=repr(e))
(OUT / 'e3-regular.json').write_text(json.dumps(regular))
print('E2_DONE', round(time.time() - t0), 's', flush=True)
for name in ('244M', '1040M'):
    f = OUT / f'e2-{name}.json'
    if f.exists():
        r = json.loads(f.read_text())
        print(name, 'E3', json.dumps(r['e3']), 'E4 domain', r['e4']['domain_acc'], 'pass', r['e4']['pass_acc'], flush=True)
