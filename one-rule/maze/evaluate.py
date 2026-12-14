"""Held-out exact paths, cross-depth readers, interventions and figures for the maze lab."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from data import make_island, make_maze, make_wall_drop


def as_grid(examples, device):
    import torch
    return torch.as_tensor(np.stack([e.grid for e in examples]), device=device).long()


def scores(answer, truth):
    tp = (answer & truth).sum()
    return {"exact": int(np.array_equal(answer, truth)),
            "f1": float(2 * tp / max(1, answer.sum() + truth.sum())),
            "missed": int((~answer & truth).sum()), "extra": int((answer & ~truth).sum())}


def write_json(path, obj):
    # Jobs in separate output directories can finish in any order.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def selected_frames(model, grid, depths, repeat_mid=False):
    """Return requested states. Insert extra copies of layer 5 before layer 6."""
    x = h = model.embed(grid)
    if repeat_mid:
        extra = max(depths) - model.depth
        physical = [*range(5), *([4] * extra), *range(5, model.depth)]
    else:
        physical = range(max(depths))
    for i, block in enumerate(physical):
        h = model.step(h, x, i, block_index=block) if repeat_mid else model.step(h, x, i)
        if i + 1 in depths:
            yield i + 1, h


def fwd_eval(model, args, rows, sample):
    for size in args.sizes:
        # Depths in executed blocks. The trained tied condition has four two-block loops.
        extended = max(16, 2 * (size - 1))
        depths = sorted({model.depth, extended}) if model.kind == "tied" else [model.depth]
        batch_size = max(1, min(32, 12000 // size ** 2))
        for offset in range(0, args.count, batch_size):
            ids = list(range(offset, min(offset + batch_size, args.count)))
            examples = [make_maze(size, args.split, i) for i in ids]
            grid = as_grid(examples, args.device)
            def collect(frames, label):
                for depth, state in frames:
                    pred = (model.read(state) >= 0).cpu().numpy()
                    for i, e, p in zip(ids, examples, pred):
                        rows.append(dict(index=i, size=size, blocks=depth, arm=label,
                                         distance=int(e.distance[e.goal]), **scores(p, e.path)))
                        if i == 0:
                            sample.append(dict(size=size, blocks=depth, arm=label,
                                               grid=e.grid.tolist(), path=e.path.astype(int).tolist(),
                                               predicted=p.astype(int).tolist()))
            collect(selected_frames(model, grid, depths), model.kind)
            if model.kind == "untied":
                collect(selected_frames(model, grid, [extended], repeat_mid=True), "repeat-layer-5")
        print(f"evaluated {model.kind}: {args.count} mazes of size {size}", flush=True)


def probe_data(model, device, split, n):
    depths = list(range(2, 9, 2)) if model.kind == "tied" else list(range(1, 9))
    # Use 17x17 for probe diagnostics so both BFS classes exist at all eight block calls.
    examples = [make_maze(17, split, i) for i in range(n)]
    grid = as_grid(examples, device)
    ordinary = np.stack([e.grid == 1 for e in examples])
    dist = np.stack([e.distance for e in examples])
    path = np.stack([e.path for e in examples])
    states = []
    for _, h in selected_frames(model, grid, depths):
        states.append(h.cpu().float().numpy())
    return depths, states, ordinary, dist, path


def features(h):
    return np.concatenate([h, np.ones((*h.shape[:-1], 1), np.float32)], axis=-1)


def ridge(x, y, weight):
    # Leave the intercept unpenalized. Match the scale of the normal equations across depths.
    x = features(x).astype(np.float64)
    w = weight / max(weight.sum(), 1e-8)
    gram = x.T @ (x * w[:, None])
    gram.flat[::gram.shape[0]+1] += 1e-4
    gram[-1, -1] -= 1e-4
    return np.linalg.solve(gram, x.T @ (y * w))


def fit_binary(x, y):
    p = np.mean(y)
    if not 0 < p < 1:
        raise ValueError("Probe fitting needs both classes")
    return ridge(x, y, np.where(y, 0.5 / p, 0.5 / (1 - p)))


def balanced_acc(score, y):
    if y.all() or not y.any():
        return None
    return float(((score[y] >= 0.5).mean() + (score[~y] < 0.5).mean()) / 2)


def probes(model, args):
    fit = probe_data(model, args.device, "probe-fit", 24)
    depths, hs, normal, ds, ps = probe_data(model, args.device, "probe-" + args.split, 24)
    _, fit_h, fit_normal, fit_d, fit_p = fit
    output = {"depths": depths, "frontier_transfer": [], "within_four_transfer": [], "refit_path_balanced_acc": [],
              "refit_distance_mae": [], "frame_index": 0, "frame_grid": [], "frontier_frames": []}
    readers = {}
    for depth, fit_state in zip(depths, fit_h):
        train = fit_state[fit_normal]
        d = fit_d[fit_normal]
        frontier = fit_binary(train, (d >= 0) & (d <= depth))
        fixed = fit_binary(train, (d >= 0) & (d <= 4))
        readers[depth] = frontier
        probe = fit_binary(train, fit_p[fit_normal])
        distance = ridge(train[d >= 0], d[d >= 0], np.ones((d >= 0).sum()))
        row, fixed_row = [], []
        for j, test_state in zip(depths, hs):
            design = features(test_state[normal])
            truth = (ds[normal] >= 0) & (ds[normal] <= j)
            row.append(balanced_acc(design @ frontier, truth))
            fixed_row.append(balanced_acc(design @ fixed, (ds[normal] >= 0) & (ds[normal] <= 4)))
            if j == depth:
                output["refit_path_balanced_acc"].append(balanced_acc(design @ probe, ps[normal]))
                reachable = ds[normal] >= 0
                output["refit_distance_mae"].append(float(np.abs((design @ distance)[reachable] - ds[normal][reachable]).mean()))
                output["frontier_frames"].append((features(test_state[0]) @ frontier >= .5).astype(int).tolist())
        output["frontier_transfer"].append(row)
        output["within_four_transfer"].append(fixed_row)
    output["frame_grid"] = make_maze(17, "probe-" + args.split, 0).grid.tolist()
    return readers, output


def mechanisms(model, args):
    readers, result = probes(model, args)
    device = args.device
    ids = range(16)
    pairs = [make_wall_drop(17, "wall-" + args.split, i) for i in ids]
    e0, e1, sites = zip(*pairs)
    xa = model.embed(as_grid(e0, device))
    xb = model.embed(as_grid(e1, device))
    # Drop the wall immediately before the sixth loop for tied. For untied compare at
    # a shared in-range depth before block 5. Test the tied model at that depth too.
    rows = []
    for inject_after in ([4, 10] if model.kind == "tied" else [4]):
        clean = switched = patch = xa
        fresh = xb
        until = inject_after + (6 if model.kind == "tied" else 4)
        for i in range(until):
            if i == inject_after:
                patch = clean.clone()
                for k, (y, x) in enumerate(sites):
                    patch[k, y, x] = fresh[k, y, x]
            clean = model.step(clean, xa, i)
            switched = model.step(switched, xa if i < inject_after else xb, i)
            fresh = model.step(fresh, xb, i)
            patch = model.step(patch, xa, i)
            if i < inject_after:
                continue
            p, switched_p, fresh_p = [(model.read(h) >= 0).cpu().numpy() for h in (clean, switched, fresh)]
            delta = (patch - clean).norm(dim=-1).cpu().numpy()
            for k, (y, x) in enumerate(sites):
                changed = np.argwhere(delta[k] > 1e-5)
                max_r = int(np.abs(changed - [y, x]).sum(axis=1).max()) if len(changed) else 0
                rows.append(dict(index=k, inject_after=inject_after, blocks=i+1,
                                 old_truth_exact=scores(p[k], e0[k].path)["exact"],
                                 stale_to_new=scores(p[k], e1[k].path)["f1"],
                                 switched_to_new=scores(switched_p[k], e1[k].path)["f1"],
                                 fresh_to_new=scores(fresh_p[k], e1[k].path)["f1"],
                                 influence_radius=max_r, influence_cells=len(changed)))
    result["wall_drop_and_state_patch"] = rows

    # Feed the same start-marked input to each block in isolation. Remove its start
    # marker in a sham run. The comparison isolates dependence on this one marker.
    examples = [make_maze(17, "single-marker-" + args.split, i) for i in ids]
    grid = as_grid(examples, device)
    sham = grid.masked_fill(grid == 2, 1)
    seeded, blank = model.embed(grid), model.embed(sham)
    one_steps = []
    for depth in ([2] if model.kind == "tied" else range(1, 9)):
        positive, negative = seeded, blank
        for i in (range(2) if model.kind == "tied" else [depth-1]):
            positive = model.step(positive, seeded, i)
            negative = model.step(negative, blank, i)
        p, q = [features(s.cpu().float().numpy()) @ readers[depth] for s in (positive, negative)]
        for k, e in enumerate(examples):
            yy, xx = np.indices(e.grid.shape)
            near = (np.abs(yy-e.start[0]) + np.abs(xx-e.start[1])) == 1
            delta = p[k] - q[k]
            one_steps.append(dict(index=k, depth=depth, open_neighbor=float(delta[near & (e.grid != 0)].mean()),
                                  wall_neighbor=float(delta[near & (e.grid == 0)].mean()) if (near & (e.grid == 0)).any() else None))
    result["single_marker_response"] = one_steps

    # A binary reachability probe is fit on ordinary maze floor cells only. Treat
    # its output at the island goal as a fixed zero-shot connectivity classifier.
    islands = [make_island(17, "islands-" + args.split, i) for i in range(64)]
    depth_set = [8, 16, 32] if model.kind == "tied" else [8]
    islands_out = []
    for depth, h in selected_frames(model, as_grid(islands, device), depth_set):
        values = features(h.cpu().float().numpy()) @ readers[8]
        for i, e in enumerate(islands):
            d = int(e.distance[e.goal])
            islands_out.append(dict(index=i, blocks=depth, neck=int(e.neck_length),
                                    truth=int(d >= 0), distance=d, prediction=int(values[i][e.goal] >= 0.5)))
    result["islands"] = islands_out

    grid = as_grid(examples, device)
    x = last = h = model.embed(grid)
    converge = []
    for i in range(32 if model.kind == "tied" else 8):
        h = model.step(h, x, i)
        if (i+1) % 2 == 0:
            # Two-block displacement is comparable for the tied and untied runs.
            drift = (h-last).flatten(1).norm(dim=1) / last.flatten(1).norm(dim=1).clamp_min(1e-8)
            final = (model.read(h) >= 0).cpu().numpy()
            for k, e in enumerate(examples):
                converge.append(dict(index=k, blocks=i+1, distance=int(e.distance[e.goal]),
                                     relative_change=float(drift[k]), exact=scores(final[k], e.path)["exact"]))
            last = h
    result["state_change"] = converge
    return result


def group_scores(rows):
    keys = lambda row: (row["size"], row["arm"], row["blocks"])
    result = []
    for (size, arm, blocks), subset in groupby(sorted(rows, key=keys), keys):
        values = list(subset)
        result.append(dict(size=size, arm=arm, blocks=blocks, n=len(values),
                           exact=float(np.mean([r["exact"] for r in values])),
                           f1=float(np.mean([r["f1"] for r in values]))))
    return result


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from matplotlib.patches import Patch

    root = Path(root)
    files = sorted(root.rglob("metrics.json"))
    if not files:
        raise ValueError(f"No completed maze metrics under {root}")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    jobs = [(p.parent, json.loads(p.read_text())) for p in files]
    # Report pilot separately if a confirmatory run exists.
    splits = sorted({m["split"] for _, m in jobs})
    for split in splits:
        split_jobs = [(p, m) for p, m in jobs if m["split"] == split]
        used = set()
        raw = []
        for p, m in split_jobs:
            key = (m["checkpoint_sha256"], tuple(r["size"] for r in m["scores"]), m["count"])
            if key in used:
                continue
            used.add(key)
            raw.extend(dict(job=str(p.relative_to(root)), checkpoint=m["checkpoint_sha256"], **row)
                       for row in json.loads((p / "rows.json").read_text()))
        # Larger gated sizes may be run in a separate directory using the same checkpoint.
        raw = list({(r["checkpoint"], r["size"], r["arm"], r["blocks"], r["index"]): r for r in raw}.values())
        with (out / f"{split}-per-maze.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=raw[0].keys())
            w.writeheader()
            w.writerows(raw)

        arms = defaultdict(list)
        for row in raw:
            label = row["arm"]
            if label == "tied":
                label += " · four loops" if row["blocks"] == 8 else " · extra loops"
            arms[(label, row["size"])].append(row)
        summaries = []
        for (arm, size), subset in sorted(arms.items()):
            # Identical held-out boards across seed pairs. Resample boards after
            # averaging the fits, so a board counts once in the interval.
            by_board = defaultdict(list)
            for row in subset:
                by_board[row["index"]].append([row["exact"], row["f1"]])
            board = np.array([np.mean(vals, axis=0) for vals in by_board.values()])
            rng = np.random.default_rng(23071)
            means = board[rng.integers(len(board), size=(2000, len(board)))].mean(axis=1)
            summaries.append(dict(arm=arm, size=size, boards=len(board),
                                  checkpoints=len({r["checkpoint"] for r in subset}),
                                  exact=float(board[:, 0].mean()), f1=float(board[:, 1].mean()),
                                  interval=np.quantile(means, [.025,.975], axis=0).T.tolist()))
        write_json(out / f"{split}-summary.json", summaries)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        labels = sorted({s["arm"] for s in summaries})
        sizes = sorted({s["size"] for s in summaries})
        for k, label in enumerate(labels):
            series = [s for s in summaries if s["arm"] == label]
            x = np.array([sizes.index(s["size"]) for s in series]) + (k - (len(labels)-1)/2)*.045
            for j, metric in enumerate(("exact", "f1")):
                y = np.array([s[metric] for s in series])
                ci = np.array([s["interval"][j] for s in series])
                axes[j].errorbar(x, y, yerr=np.maximum(0, np.vstack([y-ci[:,0],ci[:,1]-y])), marker="o", ms=4,
                                 lw=1.3, capsize=2, label=label)
        for ax, name in zip(axes, ["All path cells correct", "Path F1"]):
            ax.set(ylim=(-.04,1.04), xticks=range(len(sizes)), xticklabels=[f"{s}×{s}" for s in sizes],
                   xlabel="Maze size", title=name)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
        axes[1].legend(fontsize=8, loc="best")
        fig.suptitle(f"Held-out shortest paths · {split}", fontweight="bold")
        fig.savefig(out / f"{split}-accuracy.png", dpi=190)
        plt.close(fig)

        # The first directory (lexicographic order), example zero. Keep tied native,
        # tied extrapolation and untied native on the identical board.
        panels = {}
        for p, m in split_jobs:
            for s in json.loads((p / "example-zero.json").read_text()):
                panels.setdefault((s["size"], s["arm"], s["blocks"]), s)
        for size in sizes:
            keys = [(size, "tied", 8), (size, "tied", max(16,2*(size-1))), (size, "untied", 8)]
            examples = [panels[k] for k in keys if k in panels]
            if not examples:
                continue
            col = ["#24354a", "#f3f2ed", "#1b998b", "#efb04e", "#e56d69", "#295ac2"]
            fig, axs = plt.subplots(1,len(examples)+1,figsize=(3*(len(examples)+1),3.8))
            for j, (ax, s) in enumerate(zip(axs,[examples[0]]+examples)):
                grid = np.array(s["grid"])
                truth = np.array(s["path"],bool)
                pred = truth.copy() if j == 0 else np.array(s["predicted"],bool)
                color = (grid > 0).astype(int)
                color[truth & pred] = 2
                color[truth & ~pred] = 3
                color[~truth & pred] = 4
                ax.imshow(color, cmap=colors.ListedColormap(col),vmin=0,vmax=5,interpolation="nearest")
                for marker, token in [("o",2),("*",3)]:
                    y,x = np.argwhere(grid==token)[0]
                    ax.scatter(x,y,s=max(8,180/size),c="white",marker=marker,edgecolor="#273547",linewidth=.6)
                ax.set_title("Shortest path" if j==0 else f'{s["arm"]} · {s["blocks"]} blocks')
                ax.axis("off")
            fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(col[2:5],["Correct path","Missed path","Extra cell"])],
                       loc="lower center", ncol=3, frameon=False)
            fig.suptitle(f"{size}×{size} maze · {split} example 0",fontweight="bold")
            fig.tight_layout(rect=(0,.09,1,.93))
            fig.savefig(out/f"{split}-{size}-paths.png",dpi=190)
            plt.close(fig)

        # Separate panels because the untied model exposes every layer, the tied
        # model every two-block loop. Ordinary floor cells exclude endpoints/walls.
        with_probes = [(p,m) for p,m in split_jobs if (p/"mechanisms.json").exists()]
        shown = {}
        for p,m in with_probes:
            shown.setdefault(m["kind"], (p,m))
        if shown:
            fig, axes = plt.subplots(1,len(shown),figsize=(4.6*len(shown),4.2),layout="constrained",squeeze=False)
            for ax, (kind,(p,_)) in zip(axes[0],shown.items()):
                r=json.loads((p/"mechanisms.json").read_text())
                v = np.array(r["frontier_transfer"],float)
                img=ax.imshow(v,cmap="viridis",vmin=0,vmax=1)
                ticks=range(len(v))
                ax.set(xticks=ticks,yticks=ticks,xticklabels=r["depths"],yticklabels=r["depths"],
                       xlabel="Test depth (blocks)",ylabel="Fit depth (blocks)",title=kind)
            fig.colorbar(img,ax=axes.ravel().tolist(),label="Balanced accuracy",shrink=.8)
            fig.suptitle("Reading the BFS frontier across depth",fontweight="bold")
            fig.savefig(out/f"{split}-frontier-transfer.png",dpi=190)
            plt.close(fig)


            fig, axes = plt.subplots(len(shown),4,figsize=(9.4,2.5*len(shown)+.8),squeeze=False)
            for row, (kind,(p,_)) in enumerate(shown.items()):
                r = json.loads((p/"mechanisms.json").read_text())
                grid = np.asarray(r["frame_grid"])
                for ax, d in zip(axes[row],[2,4,6,8]):
                    idx = r["depths"].index(d)
                    mask = np.asarray(r["frontier_frames"][idx],bool) & (grid==1)
                    display = (grid>0).astype(int)
                    display[mask] = 2
                    display[grid==2] = 3
                    display[grid==3] = 4
                    ax.imshow(display,vmin=0,vmax=4,interpolation="nearest",
                              cmap=colors.ListedColormap(["#24354a","#f3f2ed","#1b998b","#efb04e","#dd6864"]))
                    ax.set_title(f"{kind} · {d} blocks",fontsize=10)
                    ax.axis("off")
            fig.suptitle("Cells decoded as within reach · held-out probe maze 0",fontweight="bold")
            fig.legend(handles=[Patch(color=c,label=l) for c,l in [("#1b998b","Decoded reachable"),
                       ("#efb04e","Start"),("#dd6864","Exit")]],loc="lower center",ncol=3,frameon=False)
            fig.tight_layout(rect=(0,.07,1,.94))
            fig.savefig(out/f"{split}-frontier-frames.png",dpi=190)
            plt.close(fig)

            # Use the same checkpoints as the transfer matrices and publish all
            # seed-level raw measurements. Plot means over fixed intervention pairs.
            fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
            for kind, (p, _) in shown.items():
                r = json.loads((p / "mechanisms.json").read_text())
                markers = r["single_marker_response"]
                depths = sorted({v["depth"] for v in markers})
                vals = [np.mean([v["open_neighbor"] for v in markers if v["depth"] == d]) for d in depths]
                axes[0,0].plot(depths,vals,"o-",label=kind)
                wall = r["wall_drop_and_state_patch"]
                for start in sorted({v["inject_after"] for v in wall}):
                    layers = sorted({v["blocks"] for v in wall if v["inject_after"] == start})
                    vals = []
                    for d in layers:
                        change = [v["switched_to_new"]-v["stale_to_new"] for v in wall
                                  if v["inject_after"] == start and v["blocks"] == d]
                        vals.append(np.mean(change))
                    axes[0,1].plot(layers,vals,"o-",label=f"{kind}, after block {start}")
                islands = r["islands"]
                depths = sorted({v["blocks"] for v in islands})
                vals = [np.mean([v["truth"]==v["prediction"] for v in islands if v["blocks"]==d]) for d in depths]
                axes[1,0].plot(depths,vals,"o-",label=kind)
                drift = r["state_change"]
                depths = sorted({v["blocks"] for v in drift})
                vals = [np.mean([v["relative_change"] for v in drift if v["blocks"]==d]) for d in depths]
                axes[1,1].plot(depths,vals,"o-",label=kind)
            panels = [(axes[0,0],"One isolated update","Physical block (tied uses both)","Start-marker effect on neighbor score"),
                      (axes[0,1],"A wall closes on the original path","Executed blocks","New-path F1 gain over stale input"),
                      (axes[1,0],"Island connectivity transfer","Executed blocks","Accuracy on balanced pairs"),
                      (axes[1,1],"Hidden-state change","Executed blocks","Relative two-block displacement")]
            for ax,title,xlabel,ylabel in panels:
                ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
                ax.grid(axis="y",alpha=.2)
                ax.legend(fontsize=7)
            axes[0,1].axhline(0,color="grey",lw=.7)
            axes[1,0].set_ylim(-.02,1.02)
            axes[1,0].axhline(.5,color="grey",lw=.7,ls="--")
            fig.savefig(out/f"{split}-interventions.png",dpi=190)
            plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[9,17])
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mechanisms",action="store_true")
    args=parser.parse_args()
    if args.report:
        report(args.report)
        return
    if not args.checkpoint or not args.out or args.count <= 0:
        parser.error("Evaluation needs --checkpoint, --out and a positive --count.")
    args.out.mkdir(parents=True,exist_ok=True)
    import torch
    from train import load_model
    model=load_model(args.checkpoint,args.device)
    with torch.inference_mode():
        rows, samples = [], []
        fwd_eval(model,args,rows,samples)
        write_json(args.out/"rows.json",rows)
        write_json(args.out/"example-zero.json",samples)
        if args.mechanisms:
            if model.kind not in ("tied","untied"):
                raise ValueError("Mechanism probes require the standard tied or untied checkpoint")
            write_json(args.out/"mechanisms.json",mechanisms(model,args))
        write_json(args.out/"metrics.json",dict(kind=model.kind,split=args.split,count=args.count,
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),scores=group_scores(rows)))


if __name__ == "__main__":
    main()
