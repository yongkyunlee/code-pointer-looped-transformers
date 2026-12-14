"""Recompute the maze training film from the downloaded masks and gradient products.

Usage: python audit.py maze-film-results.zip evidence/
Requires NumPy. The fitted models are never loaded.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import pickletools
import subprocess
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = list(range(1729, 1745))
UPDATES = list(range(0, 3601, 300))
KINDS = ("tied", "untied")
REPEAT = ["repeat_12", "repeat_16", "repeat_32"]
TIED = [f"tied_{loop:02}" for loop in range(1, 17)]
DISTANCE_BINS = (0, 5, 9, 17, 33)
BOOT = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_npz(archive, member):
    with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as payload:
        return dict(payload)


def load_json(archive, member):
    return json.loads(archive.read(member))


def unpack(packed, n, size):
    length = size * size
    require(packed.dtype == np.uint8 and packed.shape == (n, (length + 7) // 8),
            "invalid packed mask size or dtype")
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    require(not bits[:, length:].any(), "nonzero packed padding")
    return bits[:, :length].reshape(n, size, size).astype(bool)


def verify_boards(boards, n, size):
    grid, path, distance = (boards[k] for k in ("grid", "path", "distance"))
    require(all(a.shape == (n, size, size) for a in (grid, path, distance)), "fixture shape")
    for board, truth, saved in zip(grid, path, distance):
        valid = np.isin(board, range(4)).all() and (board == 2).sum() == (board == 3).sum() == 1
        require(valid and not (board[[0, -1]].any() or board[:, [0, -1]].any()), "invalid maze")
        start = tuple(np.argwhere(board == 2)[0])
        goal = tuple(np.argwhere(board == 3)[0])
        queue = deque([start])
        parents = {start: None}
        dist = np.full(board.shape, -1, dtype=int)
        dist[start] = 0
        while queue:
            y, x = queue.popleft()
            for pos in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if board[pos] and pos not in parents:
                    parents[pos] = (y, x)
                    dist[pos] = dist[y, x] + 1
                    queue.append(pos)
        require(goal in parents and np.array_equal(dist, saved), "BFS distances do not match")
        expected = np.zeros_like(board, dtype=bool)
        pos = goal
        while pos is not None:
            expected[pos] = True
            pos = parents[pos]
        require(np.array_equal(expected, truth), "shortest path mismatch")


def scores(pred, truth):
    axes = (1, 2)
    tp = (pred & truth).sum(axis=axes)
    fp = (pred & ~truth).sum(axis=axes)
    fn = (~pred & truth).sum(axis=axes)
    return {"f1": 2*tp/(2*tp+fp+fn), "exact": ((fp+fn) == 0).astype(float),
            "missed": fn, "off_path": fp}


def gradients(records, seed, step):
    matrices = []
    residuals = []
    for batch in range(4):
        rows = [r for r in records if r["batch"] == batch]
        expected = {(i, j) for i in range(1, 5) for j in range(i, 5)}
        require(len(rows) == 10 and {(r["loop_i"], r["loop_j"]) for r in rows} == expected,
                "incomplete gradient matrix")
        matrix = np.zeros((4, 4))
        for r in rows:
            require((r["kind"],r["seed"],r["update"]) == ("tied",seed,step), "wrong gradient fit")
            i, j = r["loop_i"]-1, r["loop_j"]-1
            matrix[i,j] = matrix[j,i] = r["dot"]
        tied = rows[0]["tied_norm_sq"]
        residual = rows[0]["residual_norm_sq"]
        require(all(r["tied_norm_sq"] == tied and r["residual_norm_sq"] == residual for r in rows),
                "inconsistent norms")
        require(tied > 0 and residual >= 0, "invalid shared gradient norms")
        error = math.sqrt(residual / tied)
        require(error <= 1e-4 and abs(matrix.sum()/tied - 1) <= 2.1e-4, "gradient identity")
        norms = np.sqrt(np.diag(matrix))
        require(np.all(np.isfinite(norms) & (norms > 0)), "undefined loop cosine")
        matrices.append((matrix / np.outer(norms,norms), norms / norms.sum()))
        residuals.append(error)
    require(len(records) == 40, "extra gradient rows")
    return {"cosines": np.mean([v[0] for v in matrices], axis=0).tolist(),
            "norm_shares": np.mean([v[1] for v in matrices], axis=0).tolist(),
            "max_relative_residual": max(residuals)}


def probes(records, seed, step, boards):
    grid, truth = boards["grid"], boards["path"]
    n = len(grid)
    ordered = sorted(records, key=lambda r: (r["layer"],r["board"]))
    require(len(ordered) == 8*n, "incomplete probe rows")
    output, masks = {}, {}
    for layer in range(1,9):
        rows = ordered[(layer-1)*n : layer*n]
        for b,r in enumerate(rows):
            require((r["kind"],r["seed"],r["update"],r["layer"],r["board"])
                    == ("untied",seed,step,layer,b), "unpaired probe rows")
        packed = np.array([np.frombuffer(bytes.fromhex(r["mask_hex"]), dtype="u1") for r in rows])
        pred = unpack(packed,n,17)
        floor = grid == 1
        require(not (pred & ~floor).any(), "probe mask includes walls or endpoints")
        counts = np.array([(m & floor).sum(axis=(1,2)) for m in
                           (pred & truth,pred & ~truth,~pred & truth,~pred & ~truth)]).T
        require(np.array_equal(counts, [[r[k] for k in ("tp","fp","fn","tn")] for r in rows]),
                "probe confusion counts do not reproduce")
        tp,fp,fn,tn = counts.sum(axis=0)
        output[layer] = {"balanced_accuracy": float((tp/(tp+fn)+tn/(tn+fp))/2),
                         "floor_f1": float(2*tp/(2*tp+fp+fn))}
        masks[layer] = pred
    return output,masks


def first_marks(hist, unseen, arm, channel, checkpoint, pred, truth, distance):
    if checkpoint == 0:
        unseen[arm] = truth.copy()
    if channel not in hist:
        hist[channel] = np.zeros((len(DISTANCE_BINS),len(UPDATES)+1),dtype=int)
    remaining = unseen[arm]
    first = pred & remaining
    remaining &= ~first
    hist[channel][:,checkpoint] += np.bincount(
        np.digitize(distance[first],DISTANCE_BINS)-1,minlength=len(DISTANCE_BINS))
    if checkpoint == len(UPDATES)-1:
        hist[channel][:,-1] += np.bincount(
            np.digitize(distance[remaining],DISTANCE_BINS)-1,minlength=len(DISTANCE_BINS))


def read_shared(archive):
    run = load_json(archive, "run.json")
    require(run["seeds"] == SEEDS and run["updates"] == UPDATES, "seed or update schedule")
    sha = run["source_commit"]
    require(len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), "invalid code pin")
    require(run["experiment_a_commit"] == "7decdbc685f366453c4ad3665472a4d3ae08d4b9",
            "wrong Experiment A source revision")
    original = {"data.py", "train.py"}
    require(set(run["source"]) == original | {"runner.py","diagnostics.py","PREREGISTRATION.md"},
            "missing or unexpected executed source")
    for name, expected in run["source"].items():
        archived = archive.read("source/"+name)
        require(digest(archived) == expected, f"source hash for {name}")
        ref, folder = ((run["experiment_a_commit"],"maze") if name in original else (sha,"maze-film"))
        path = f"experiments/loop-transformer/{folder}/{name}"
        committed = subprocess.check_output(["git","show",f"{ref}:{path}"],cwd=HERE)
        require(archived == committed, f"source differs from {ref}:{path}")
    for name, expected in run["fixtures"].items():
        require(digest(archive.read("fixtures/"+name)) == expected, f"fixture hash for {name}")
    required = {"test17": (128,17), "select17": (64,17), "test9": (128,9)}
    boards = {}
    for split, (n,size) in required.items():
        boards[split] = read_npz(archive, f"fixtures/{split}.npz")
        verify_boards(boards[split],n,size)
        boards[split]["path"] = boards[split]["path"].astype(bool)
    test_hashes = {digest(board.tobytes()) for board in boards["test17"]["grid"]}
    select_hashes = {digest(board.tobytes()) for board in boards["select17"]["grid"]}
    require(len(test_hashes) == 128 and len(select_hashes) == 64 and not test_hashes & select_hashes,
            "test/selection contain repeated maze grids")
    return run, boards


def read_fit(archive, seed, kind, run):
    directory = f"fits/{seed}/{kind}/"
    fit = load_json(archive, directory+"fit.json")
    require((fit["seed"],fit["kind"],fit["source_commit"]) == (seed,kind,run["source_commit"]),
            "wrong fit metadata")
    require({int(s) for s in fit["checkpoints"]} == set(UPDATES), "checkpoint schedule")
    for step in UPDATES:
        member = directory + f"{step:04d}.pt"
        payload = archive.read(member)
        require(digest(payload) == fit["checkpoints"][str(step)], f"digest {member}")
        # Inspect metadata without importing torch or executing checkpoint pickle.
        with ZipFile(io.BytesIO(payload)) as checkpoint:
            names = [s for s in checkpoint.namelist() if s.endswith("/data.pkl")]
            require(len(names) == 1, f"missing PyTorch metadata for {member}")
            strings = [arg for op,arg,_ in pickletools.genops(checkpoint.read(names[0]))
                       if op.name in ("BINUNICODE","SHORT_BINUNICODE","UNICODE")]
            require(["source_commit",run["source_commit"]] == strings[-2:],
                    f"embedded source commit {member}")
    return directory, fit


def collect(archive, run, boards):
    # Raw board metrics remain paired by (seed, board ID). Distance histograms
    # count each true path cell once, including cells already marked at update 0.
    metric = {}
    probe_data, grad_data, hist, tiles, metadata = {}, {}, {}, {}, {}
    states = {}
    grad_batches = {}
    for si,seed in enumerate(SEEDS):
        for kind in KINDS:
            directory, fit = read_fit(archive,seed,kind,run)
            metadata[seed,kind] = fit
            fresh = {}
            for ui,step in enumerate(UPDATES):
                stem = directory + f"{step:04d}-"
                splits = ["test9", "test17"]
                if kind == "tied":
                    splits.append("select17")
                for split in splits:
                    truth = boards[split]["path"]
                    n, size, _ = truth.shape
                    masks = read_npz(archive,stem+split+".npz")
                    expected = (["native_08"] if size == 9 else
                                ["tied_04","tied_16"] if split == "select17" else
                                TIED if kind == "tied" else ["native_08"]+REPEAT)
                    require(set(masks) == set(expected), f"wrong masks at {stem}{split}")
                    for arm, packed in masks.items():
                        pred = unpack(packed,n,size)
                        channel = f"{kind}/{split}/{arm}"
                        for key, values in scores(pred,truth).items():
                            group = channel + "/" + key
                            if group not in metric:
                                metric[group] = np.empty((len(SEEDS),len(UPDATES),n))
                            metric[group][si,ui] = values
                        if split != "test17":
                            continue
                        if ui == 0 and arm == ("tied_04" if kind == "tied" else "native_08"):
                            h = digest(packed.tobytes())
                            if kind == "tied":
                                states[seed] = h
                            else:
                                require(h == states[seed],"paired initialization produced different masks")
                        first_marks(hist,fresh,arm,channel,ui,pred,truth,boards["test17"]["distance"])
                        if ui == len(UPDATES)-1:
                            if arm in ("tied_16","repeat_32"):
                                tiles.setdefault(seed,{})[kind] = packed[0].tobytes().hex()
                if kind == "untied":
                    scores_by_layer, masks_by_layer = probes(
                        load_json(archive,stem+"probes.json"),seed,step,boards["test17"])
                    probe_data.setdefault(seed,{})[step] = scores_by_layer
                    b = boards["test17"]
                    for layer,pred in masks_by_layer.items():
                        key = f"probe_{layer:02d}"
                        first_marks(hist,fresh,key,f"untied/test17/{key}",ui,pred,
                                    b["path"] & (b["grid"] == 1),b["distance"])
                elif seed in SEEDS[:3]:
                    records = load_json(archive,stem+"gradients.json")
                    for r in records:
                        batch, h = r["batch"],r["batch_sha256"]
                        require(grad_batches.setdefault(batch,h) == h, "gradient diagnostic boards changed")
                    grad_data.setdefault(seed,{})[step] = gradients(records,seed,step)
        left,right = (metadata[seed,k] for k in KINDS)
        for field in ("initial_pair_hash","stream_hash","label_stream_hash","image_prefixes","label_prefixes"):
            require(left[field] == right[field], f"unpaired {field} for seed {seed}")
        for prefix,final in (("image_prefixes","stream_hash"),("label_prefixes","label_stream_hash")):
            require(set(left[prefix]) == {str(s) for s in UPDATES}, "missing stream prefix")
            require(left[prefix]["3600"] == left[final], "stream hash mismatch")
    for field in ("initial_pair_hash","stream_hash","label_stream_hash"):
        require(len({metadata[s,"tied"][field] for s in SEEDS}) == len(SEEDS), f"non-independent {field}")
    require(len(set(grad_batches.values())) == 4, "reused gradient batches")
    for channel, counts in hist.items():
        b = boards["test17"]
        truth = b["path"] & (b["grid"] == 1) if "/probe_" in channel else b["path"]
        totals = np.bincount(np.digitize(b["distance"][truth],DISTANCE_BINS)-1,minlength=len(DISTANCE_BINS))
        require(np.array_equal(counts.sum(axis=1),len(SEEDS)*totals), f"first-mark totals for {channel}")
    return metric, probe_data, grad_data, hist, tiles, metadata


def intervals(samples, seed_weights, board_weights):
    # Identical multinomial weights are used for all methods/checkpoints so the
    # bootstrap preserves both ways of pairing. Board CIs condition on one fit.
    per_seed_resamples = samples @ board_weights.T
    crossed = (seed_weights * per_seed_resamples.T).sum(axis=1)
    quantiles = np.quantile(per_seed_resamples,[.025,.975],axis=1).T
    seed_means = samples.mean(axis=1)
    return {"mean": float(samples.mean()),"ci": np.quantile(crossed,[.025,.975]).tolist(),
            "seed_sign_counts": {"positive": int((seed_means > 0).sum()),
                                 "zero": int((seed_means == 0).sum()),
                                 "negative": int((seed_means < 0).sum())},
            "seeds": {s: {"mean":float(seed_means[i]),"ci":quantiles[i].tolist()}
                      for i,s in enumerate(SEEDS)}}


def summarize(metric):
    development = metric["tied/select17/tied_16/f1"].mean(axis=(0,2))
    ti = 1 + int(np.argmax(development[1:-1]))
    rng = np.random.default_rng(772)
    ns, nb = len(SEEDS),128
    sw = rng.multinomial(ns,np.full(ns,1/ns),size=BOOT)/ns
    bw = rng.multinomial(nb,np.full(nb,1/nb),size=BOOT)/nb
    out = {}
    for score in ("f1","exact"):
        four = metric[f"tied/test17/tied_04/{score}"]
        five_final = metric[f"tied/test17/tied_05/{score}"][:,-1]
        sixteen = metric[f"tied/test17/tied_16/{score}"]
        regular = metric[f"untied/test17/native_08/{score}"]
        repeat = metric[f"untied/test17/repeat_32/{score}"]
        values = {
            "loop16_selected_minus_final": sixteen[:,ti]-sixteen[:,-1],
            "loop16_minus_4_selected": sixteen[:,ti]-four[:,ti],
            "loop16_minus_4_final": sixteen[:,-1]-four[:,-1],
            "depth_gap_selected_minus_final": (sixteen[:,ti]-four[:,ti])-(sixteen[:,-1]-four[:,-1]),
            "regular32_minus_8_selected": repeat[:,ti]-regular[:,ti],
            "regular32_minus_8_final": repeat[:,-1]-regular[:,-1],
            "exploratory_loop5_minus_4_final": five_final-four[:,-1],
            "exploratory_loop5_final": five_final,
        }
        for lab, arr in (("loop4",four),("loop16",sixteen),("regular8",regular),("regular32",repeat)):
            values[lab+"_selected"] = arr[:,ti]
            values[lab+"_final"] = arr[:,-1]
        for k in KINDS:
            values[k+"_test9_native_final"] = metric[f"{k}/test9/native_08/{score}"][:,-1]
        out[score] = {label: intervals(arr,sw,bw) for label,arr in values.items()}
    gap = metric["tied/test17/tied_16/f1"] - metric["tied/test17/tied_04/f1"]
    learned = {step: {"native_9_exact": float(exact), "loop16_minus_4_test17_f1": float(gap[:,i].mean())}
               for i,(step,exact) in enumerate(zip(UPDATES,metric["tied/test9/native_08/exact"].mean(axis=(0,2))))
               if exact >= .75}
    return UPDATES[ti],development.tolist(),out,learned


def leave_one_seed_out(metric):
    development = metric["tied/select17/tied_16/f1"].mean(axis=2)
    test = metric["tied/test17/tied_16/f1"]
    by_seed = {}
    frequencies = {}
    for index,seed in enumerate(SEEDS):
        others = np.arange(len(SEEDS)) != index
        scores = development[others,1:-1].mean(axis=0)
        selected = 1 + int(np.argmax(scores))
        step = UPDATES[selected]
        difference = float((test[index,selected] - test[index,-1]).mean())
        by_seed[seed] = {"selected_update":step,"loop16_selected_minus_final_f1":difference}
        frequencies[step] = frequencies.get(step,0) + 1
    return {"seeds":by_seed,"selected_update_frequencies":frequencies,
            "mean_loop16_selected_minus_final_f1":float(np.mean([
                values["loop16_selected_minus_final_f1"] for values in by_seed.values()]))}


def final_cell_errors(metric):
    errors = {}
    for arm in ("tied_04", "tied_16"):
        errors[arm] = {}
        for score in ("missed", "off_path"):
            by_seed = metric[f"tied/test17/{arm}/{score}"][:, -1, :].mean(axis=1)
            errors[arm][score] = {"cells_per_board": float(by_seed.mean()),
                                  "by_seed": {s: float(val) for s, val in zip(SEEDS, by_seed)}}
    return errors


def depth_summary(metric):
    fields = {}
    for key,boards in metric.items():
        kind,split,arm,score = key.split("/")
        if split != "test17" or score != "f1":
            continue
        by_seed = boards.mean(axis=2)
        fields[f"{kind}/{arm}"] = {
            step: {"mean": float(scores.mean()), "sample_sd": float(scores.std(ddof=1)),
                   "min": float(scores.min()), "max": float(scores.max())}
            for step,scores in zip(UPDATES,by_seed.T)}
    best = {}
    for step in UPDATES:
        scores = [fields[f"tied/{arm}"][step]["mean"] for arm in TIED]
        peak = max(scores)
        best[step] = {"mean_f1": peak, "loops": [i for i,mean in enumerate(scores,1) if mean == peak]}
    return fields,best


def diagnostic_means(grad_data, probe_data):
    upper = np.triu_indices(4,k=1)
    gradient,probe = {},{}
    for step in UPDATES:
        entries = [timeline[step] for timeline in grad_data.values()]
        for entry in entries:
            entry["mean_off_diagonal_cosine"] = float(np.asarray(entry["cosines"])[upper].mean())
        gradient[step] = {
            "mean_off_diagonal_cosine": float(np.mean([e["mean_off_diagonal_cosine"] for e in entries])),
            "pair_cosines": np.mean([e["cosines"] for e in entries],axis=0).tolist(),
            "norm_shares": np.mean([e["norm_shares"] for e in entries],axis=0).tolist()}
        probe[step] = {}
        for layer in range(1,9):
            entries = [timeline[step][layer] for timeline in probe_data.values()]
            probe[step][layer] = {field: float(np.mean([e[field] for e in entries]))
                                  for field in ("balanced_accuracy","floor_f1")}
    return gradient,probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    with ZipFile(a.archive) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "duplicate archive entries")
        run, boards = read_shared(archive)
        metric, probe_data, grad_data, hist, tiles, metadata = collect(archive,run,boards)
    selected, dev, summaries, learned = summarize(metric)
    depth, best = depth_summary(metric)
    gradient_mean, probe_mean = diagnostic_means(grad_data,probe_data)
    report = dict(
        seed_ids=SEEDS, updates=UPDATES, archive_sha256=digest(a.archive.read_bytes()),
        source_commit=run["source_commit"], selected_update=selected, selection_f1=dev,
        intervals=summaries, learned_checkpoints=learned, bootstrap_replicates=BOOT, bootstrap_rng=772,
        # Each list is [seed][checkpoint], equal weight for each board.
        means={key:arr.mean(axis=2).tolist() for key,arr in metric.items()},
        test17_f1_across_seeds=depth, best_tested_tied_loops=best,
        final_test17_cell_errors=final_cell_errors(metric),
        supplementary_leave_one_seed_out=leave_one_seed_out(metric),
        gradient_mean_across_seeds=gradient_mean, probe_mean_across_seeds=probe_mean,
        probe=probe_data,gradient=grad_data,distance_lowers=DISTANCE_BINS,
        first_mark_counts={k:v.tolist() for k,v in hist.items()},
        board_zero={"grid":boards["test17"]["grid"][0].tolist(),
                    "path":boards["test17"]["path"][0].astype(int).tolist(),"masks":tiles},
        params={k:metadata[SEEDS[0],k]["params"] for k in KINDS},
        skipped_updates={s:{k:metadata[s,k]["log"][-1]["skipped_so_far"] for k in KINDS} for s in SEEDS},
        elapsed_seconds=run["elapsed_seconds"], hardware=run["hardware"])
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"audit.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    with (a.output/"per-seed-intervals.csv").open("w",newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["metric","condition_or_contrast","seed","selected_update","estimate","ci_025","ci_975"])
        for score,conditions in summaries.items():
            for name,condition in conditions.items():
                for seed,vals in condition["seeds"].items():
                    writer.writerow([score,name,seed,selected,vals["mean"],*vals["ci"]])
    print(f"Verified {len(SEEDS)} paired seeds across {len(UPDATES)} checkpoints. "
          f"Selected update {selected}. Results saved in {a.output}.")


if __name__ == "__main__":
    main()
