# E1 moeut-route-clamp: MoEUT routing rules past the trained depth. Kaggle GPU T4 x2, Internet on.
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
T = Path('/kaggle/temp'); T.mkdir(exist_ok=True)
W = Path(tempfile.mkdtemp(dir=T, prefix='e1-'))
WORKER = r'''
import gzip, hashlib, itertools, json, random, subprocess, sys, time, traceback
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
# width, checkpoint SHA-256, archived native NLL of windows 0 and 1, archived 128-window sums at 9 and 18 passes
MODELS = {
    "244M": (2, "8c1b5e09dadec63c03e26eeed36966dc088c94f4d2807b10b8c7aa0fca835638",
             (2768.965779993898, 2633.1490562426643), (332884.04515451624, 412958.76284289226)),
    "1040M": (4, "22f6c61865a6dfee3ff65675dedb62d195ad385a9bc18dafb9d453cb80a968ad",
              (2562.541737317302, 2365.103389313341), (307811.4105197686, 400192.6084692492)),
}
WINDOW, WINDOWS, NATIVE, DEPTH, SEED = 1024, 128, 9, 36, 1729
RULES = ("free", "hold9", "cycle5-9", "replay1-9", "random")
DRAWS = random.Random(SEED).choices(range(NATIVE), k=DEPTH - NATIVE)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(cache):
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
    stream, n = [], WINDOWS * WINDOW + 1
    with gzip.open(shard, "rt", encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            if text:
                stream.extend(tok.encode(text + "<STORY_SEP>"))
            if len(stream) >= n:
                break
    np.save(cache / "stream.npy", np.asarray(stream[:n], dtype="<u2"))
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
    width = MODELS[name][0]
    assert list(model.unique_layers) * NATIVE == list(model.layers)
    return model.cuda(), width


def logits(model, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        scores, _ = model(x.T.contiguous(), None, None)
    return scores.transpose(0, 1)


class Router:
    """Passes 1-9 run natively. Each later pass borrows every token's expert IDs from a source pass."""

    def __init__(self, rule, width):
        self.rule, self.width, self.saved, self.entered, self.borrowed = rule, width, {}, 0, 0

    def apply(self, physical, site, ids, gate):
        r = (self.entered - 1) // self.width
        if self.rule == "free":
            return None
        if r < NATIVE:
            self.saved[physical, site, r] = ids
            return None
        k = r - NATIVE
        src = {"hold9": NATIVE - 1, "cycle5-9": 4 + k % 5, "replay1-9": k % NATIVE, "random": DRAWS[k]}[self.rule]
        new = self.saved[physical, site, src]
        assert new.shape == ids.shape
        self.borrowed += 1
        return new, gate(new)

    def install(self, model, stack):
        from layers.cvmm import cvmm_prepare_sel2
        for physical, block in enumerate(model.unique_layers):
            mlp, att = block.pkm, block.self_attn

            def enter(module, args):
                self.entered += 1

            def topk(activated, k, physical=physical, native=mlp.topk):
                weights, ids = native(activated, k)
                res = self.apply(physical, "mlp", ids, lambda i: activated.gather(-1, i))
                return (weights, ids) if res is None else (res[1], res[0])

            def get_sel(t, w, name, physical=physical, att=att, native=att.get_sel):
                original = native(t, w, name)
                scores, weights, ids, _ = original
                res = self.apply(physical, name, ids, lambda i: scores.gather(-1, i).sigmoid())
                if res is None:
                    return original
                ids, weights = res
                offsets = torch.arange(att.get_n_copies(name), device=ids.device) * att.n_experts[name]
                packed = cvmm_prepare_sel2((ids + offsets[:, None]).flatten(-2), weights)
                return type(original)(scores, weights, ids, packed)

            stack.callback(block.register_forward_pre_hook(enter).remove)
            stack.enter_context(patch.object(mlp, "topk", topk))
            stack.enter_context(patch.object(att, "get_sel", get_sel))


def scored(model, width, x, y, rule):
    """One forward to DEPTH passes, reading the native head after every pass."""
    out = np.zeros((DEPTH, len(x), 3))
    done = [0]
    first9 = []

    def take(module, args, state):
        done[0] += 1
        if done[0] % width:
            return
        p = done[0] // width
        z = model.gen_output(state, None).transpose(0, 1)
        if p == NATIVE:
            first9.append(z.detach().clone())
        nll = F.cross_entropy(z.float().transpose(1, 2), y, reduction="none")
        ok = torch.isfinite(z).all(-1) & torch.isfinite(nll)
        out[p - 1, :, 0] = torch.where(ok, nll, 0).double().sum(1).cpu().numpy()
        out[p - 1, :, 1] = (~ok).sum(1).cpu().numpy()
        out[p - 1, :, 2] = ((z.argmax(-1) == y) & ok).sum(1).cpu().numpy()

    router = Router(rule, width)
    native_layers = model.layers
    try:
        model.layers = list(itertools.islice(itertools.cycle(model.unique_layers), DEPTH * width))
        with ExitStack() as stack:
            for layer in model.unique_layers:
                stack.callback(layer.register_forward_hook(take).remove)
            router.install(model, stack)
            logits(model, x)
    finally:
        model.layers = native_layers
    assert done[0] == DEPTH * width and router.entered == DEPTH * width
    assert router.borrowed == (0 if rule == "free" else (DEPTH - NATIVE) * width * 3), (rule, router.borrowed)
    return out, first9[0]


@torch.no_grad()
def run(name, cache, out_path):
    torch.manual_seed(SEED)
    model, width = restore(name, cache)
    stream = np.load(cache / "stream.npy")
    first, totals = MODELS[name][2], MODELS[name][3]
    res = {rule: np.zeros((DEPTH, WINDOWS, 3)) for rule in RULES}
    gate = {}
    t0 = time.time()
    for i in range(0, WINDOWS, 2):
        chunk = np.stack([stream[j * WINDOW:(j + 1) * WINDOW + 1] for j in (i, i + 1)])
        z = torch.as_tensor(chunk.astype(np.int64), device="cuda")
        x, y = z[:, :-1], z[:, 1:]
        for rule in RULES:
            out, z9 = scored(model, width, x, y, rule)
            res[rule][:, i:i + 2] = out
            if i == 0 and rule == "free":
                native = logits(model, x)
                gate["readout_equals_native"] = bool(torch.equal(native.contiguous().view(torch.uint8), z9.contiguous().view(torch.uint8)))
                gate["first_windows"] = out[NATIVE - 1, :, 0].tolist()
                assert gate["readout_equals_native"], "pass-9 readout differs from native forward"
                assert np.allclose(out[NATIVE - 1, :, 0], first, rtol=1e-9, atol=0), (out[NATIVE - 1, :, 0], first)
        if i % 16 == 0:
            print(name, "windows", i + 2, "of", WINDOWS, round(time.time() - t0), "s", flush=True)
    for rule in RULES[1:]:
        gate[f"{rule}_prefix_equal"] = bool(np.array_equal(res[rule][:NATIVE], res["free"][:NATIVE]))
    free = res["free"]
    gate["sum9"] = float(free[NATIVE - 1, :, 0].sum())
    gate["sum18"] = float(free[17, :, 0].sum())
    gate["archived"] = totals
    gate["match9"] = bool(free[NATIVE - 1, :, 1].sum() == 0 and abs(gate["sum9"] - totals[0]) < 1e-6 * totals[0])
    gate["match18"] = bool(free[17, :, 1].sum() == 0 and abs(gate["sum18"] - totals[1]) < 1e-6 * totals[1])
    Path(out_path).write_text(json.dumps(dict(model=name, rules=RULES, draws=DRAWS, gate=gate,
                                              seconds=time.time() - t0, gpu=torch.cuda.get_device_name(),
                                              res={r: v.tolist() for r, v in res.items()})))
    print(name, "done", json.dumps(gate), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        try:
            run(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
        except Exception:
            traceback.print_exc()
            raise
'''
(W / 'worker.py').write_text(WORKER)
env = dict(os.environ, UV_CACHE_DIR=str(W / 'wheels'), UV_PYTHON_INSTALL_DIR=str(W / 'py'), UV_LINK_MODE='hardlink',
           HF_HUB_DISABLE_XET='1', PYTHONHASHSEED='1729', OMP_NUM_THREADS='2', WANDB_MODE='disabled')
env.pop('PYTHONPATH', None)
t0 = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(W / 'tool'), 'uv==0.8.22'], check=True, env=env)
uv = str(W / 'tool/bin/uv')
subprocess.run([uv, 'venv', '-q', '--python', '3.11', str(W / 'env')], check=True, env=env)
py = str(W / 'env/bin/python')
subprocess.run([uv, 'pip', 'install', '-q', '--python', py, 'torch==2.3.1', 'triton==2.3.1', 'numpy==1.26.4',
                'scipy==1.13.1', 'scikit-learn==1.5.2', 'wandb==0.18.7', 'sentencepiece==0.2.1',
                'huggingface-hub==0.36.0', 'matplotlib==3.9.2', 'psutil==6.1.0', 'tqdm==4.67.1',
                'requests==2.32.4', 'packaging==24.2'], check=True, env=env)
cache = W / 'cache'; cache.mkdir()
subprocess.run([py, '-u', str(W / 'worker.py'), 'prepare', str(cache)], check=True, env=env)
print('setup', round(time.time() - t0), 's', flush=True)
jobs = {}
for card, name in enumerate(('244M', '1040M')):
    log = open(W / f'{name}.log', 'w')
    jobs[name] = (subprocess.Popen([py, '-u', str(W / 'worker.py'), 'run', name, str(cache), str(W / f'{name}.json')],
                                   env=dict(env, CUDA_VISIBLE_DEVICES=str(card)), stdout=log, stderr=subprocess.STDOUT), log)
while any(p.poll() is None for p, _ in jobs.values()):
    time.sleep(120)
    for name in jobs:
        lines = (W / f'{name}.log').read_text().splitlines()
        print(name, lines[-1] if lines else '', flush=True)
for name, (p, log) in jobs.items():
    log.close()
    print('====', name, 'exit', p.returncode, flush=True)
    print('\n'.join((W / f'{name}.log').read_text().splitlines()[-15:]), flush=True)

# Summary: mean NLL per finite target, nonfinite targets and top-1 per pass; window-bootstrap differences from free.
summary = {}
for name in ('244M', '1040M'):
    if not (W / f'{name}.json').exists():
        continue
    d = json.loads((W / f'{name}.json').read_text())
    res = {r: np.array(v) for r, v in d['res'].items()}
    rng = np.random.default_rng(1729)
    picks = rng.integers(0, 128, size=(2000, 128))
    s = dict(gate=d['gate'], seconds=round(d['seconds']), curves={}, diff={})
    for r, a in res.items():
        finite = 1024 * 128 - a[:, :, 1].sum(1)
        s['curves'][r] = dict(loss=np.round(a[:, :, 0].sum(1) / np.maximum(finite, 1), 4).tolist(),
                              bad=a[:, :, 1].sum(1).astype(int).tolist(),
                              top1=np.round(a[:, :, 2].sum(1) / (1024 * 128), 4).tolist())
        if r != 'free':
            s['diff'][r] = {}
            for p in (9, 13, 18, 27, 36):
                if a[p - 1, :, 1].sum() or res['free'][p - 1, :, 1].sum():
                    s['diff'][r][p] = None
                    continue
                dw = (a[p - 1, :, 0] - res['free'][p - 1, :, 0]) / 1024
                boot = dw[picks].mean(1)
                s['diff'][r][p] = [round(float(dw.mean()), 4), round(float(np.quantile(boot, .025)), 4),
                                   round(float(np.quantile(boot, .975)), 4)]
    summary[name] = s
Path('/kaggle/working/e1-summary.json').write_text(json.dumps(summary))
for name in ('244M', '1040M'):
    if (W / f'{name}.json').exists():
        subprocess.run(['cp', str(W / f'{name}.json'), f'/kaggle/working/e1-{name}.json'])
print('E1_SUMMARY_BEGIN')
print(json.dumps(summary, separators=(',', ':')))
print('E1_SUMMARY_END', flush=True)
