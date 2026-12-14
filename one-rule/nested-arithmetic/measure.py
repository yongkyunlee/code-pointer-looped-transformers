"""Fixed root tests and per-loop linear readout on digit-relabeled node positions."""
import json
import time

import numpy as np
import torch

from model import Net, batch, fit_probe, predict
from task import DISPLAY, SEEDS, datasets, record
from run import RAW, rss, save, sha


def batches(texts, size=32):
    order = sorted(range(len(texts)), key=lambda i:len(texts[i].split()))
    for j in range(0,len(order),size):
        ix = order[j:j+size]
        yield ix, batch([texts[i] for i in ix])


def roots(model, texts):
    exits = 12 if model.kind == "looped" else 1
    pred = np.zeros((len(texts), exits), dtype="uint8")
    for ix, (ids, end, _) in batches(texts):
        outputs = model.logits(ids, end, 12)
        pred[ix] = torch.stack(outputs,1).argmax(-1).numpy()
    return pred


def node_batches(model, texts):
    offsets = np.cumsum([0]+[len(record(t)[1]) for t in texts])
    for ix, (ids, _, _) in batches(texts):
        rows, positions, target, storage = [], [], [], []
        for b, i in enumerate(ix):
            for j, (pos, label, _) in enumerate(record(texts[i])[1]):
                rows.append(b)
                positions.append(pos)
                target.append(label)
                storage.append(offsets[i] + j)
        rows, positions = torch.tensor(rows), torch.tensor(positions)
        x = torch.stack([state[rows,positions] for state in model.states(ids,12)],dim=1)
        yield storage, x, torch.tensor(target)


def probes(model, texts):
    xs, ys = [], []
    for _, x, y in node_batches(model, texts):
        xs.append(x)
        ys.append(y)
    x, y = torch.cat(xs), torch.cat(ys)
    return [fit_probe(x[:,k],y) for k in range(12)]


def probe_predictions(model, classifiers, texts):
    total = sum(len(record(t)[1]) for t in texts)
    scores = np.zeros((total,12),dtype="uint8")
    for places, x, _ in node_batches(model,texts):
        scores[places] = torch.stack([predict(probe, x[:,k]) for k,probe in enumerate(classifiers)],1).numpy()
    return scores


@torch.no_grad()
def measure():
    started = time.monotonic()
    data = datasets()
    path = RAW/"expressions.json"
    save(path,data)
    texts = [t for template in data["templates"] for t in template["expressions"]]
    samples = texts + data["display"]["expressions"] + [DISPLAY]
    for seed in SEEDS:
        for kind in ("looped","regular"):
            directory = RAW/str(seed)/kind
            receipt = directory/"measurement.json"
            if receipt.exists():
                check = json.loads(receipt.read_text())
                assert check["expression_sha256"] == sha(path)
                assert check["prediction_sha256"] == sha(directory/"predictions.npz")
                continue
            begin = time.monotonic()
            fit = json.loads((directory/"fit.json").read_text())
            assert sha(directory/"weights.pt") == fit["weight_sha256"]
            checkpoint = torch.load(directory/"weights.pt", map_location="cpu",weights_only=True)
            model = Net(kind)
            model.load_state_dict(checkpoint["state"])
            model.eval()
            raw = {"roots":roots(model, data["test"])}
            files = {}
            if kind == "looped":
                classifiers = probes(model, data["probe_fit"])
                torch.save(classifiers,directory/"probes.pt")
                files["probe_sha256"] = sha(directory/"probes.pt")
                raw["nodes"] = probe_predictions(model,classifiers,samples)
            np.savez_compressed(directory/"predictions.npz", **raw)
            save(receipt, dict(files, seed=seed, kind=kind, elapsed_seconds=time.monotonic()-begin,
                               peak_process_rss_bytes=rss(), expression_sha256=sha(path),
                               prediction_sha256=sha(directory/"predictions.npz")))
            print("measured", seed, kind, round(time.monotonic()-begin,1), flush=True)
    save(RAW/"evaluation.json",dict(expression_sha256=sha(path),
                                    elapsed_seconds=time.monotonic()-started,peak_process_rss_bytes=rss()))

