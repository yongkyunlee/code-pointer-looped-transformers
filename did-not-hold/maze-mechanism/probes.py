"""Frozen-checkpoint M2 transfer and isolated M3 block tests. Run only on Kaggle."""
import numpy as np
import torch

from data import FLOOR, START, WALL, make_maze

DEPTH = 8
SIZE = 17
N_FIT = 48
N_TEST = 64


def fixtures(split, count):
    mazes = [make_maze(SIZE, "mechanism-probe-" + split + "-v1", i) for i in range(count)]
    return np.stack([m.grid for m in mazes]), np.stack([m.distance for m in mazes])


def ridge(state, labels, groups, masses):
    """Weighted ridge regression with an unpenalized intercept."""
    x = state.astype(np.float64)
    x = np.column_stack((x, np.ones(len(x))))
    weights = np.zeros(len(x))
    for group, mass in zip(groups, masses):
        if not group.any():
            raise ValueError("Probe training class is empty")
        weights[group] = mass / group.sum()
    gram = x.T @ (x * weights[:, None])
    gram.flat[::gram.shape[0] + 1] += 1e-4
    gram[-1, -1] -= 1e-4
    return np.linalg.solve(gram, x.T @ (weights * labels))


def decode(state, weight):
    return state @ weight[:-1] + weight[-1]


def levels(net, grids):
    """Return the eight ordinary-depth states with native residual injection."""
    device = next(net.parameters()).device
    batches = [[] for _ in range(DEPTH)]
    for start in range(0, len(grids), 8):
        g = torch.as_tensor(grids[start:start + 8], device=device)
        x = h = net.embed(g)
        for i in range(DEPTH):
            h = net.step(h, x, i)
            batches[i].append(h.float().cpu().numpy())
    return [np.concatenate(xs) for xs in batches]


def m2(net, fit, test, fit_distance):
    fit_states = levels(net, fit)
    test_states = levels(net, test)
    floors = fit == FLOOR
    # [target, reader type, fit depth, test depth, board, packed row-major cell bits]
    preds = np.empty((2, 2, DEPTH, DEPTH, len(test), (SIZE**2 + 7)//8), np.uint8)
    for i, state in enumerate(fit_states):
        train_x = state[floors]
        for target, radius in enumerate((i + 1, 4)):
            labels = (fit_distance >= 0) & (fit_distance <= radius)
            shuffled = labels.copy()
            # Reset the RNG so the permutation within each board is the same across
            # radii, architectures and seeds. Preserve the per-board class counts.
            rng = np.random.default_rng(314159)
            for board, mask in enumerate(floors):
                shuffled[board, mask] = rng.permutation(labels[board, mask])
            for control, y in enumerate((labels[floors], shuffled[floors])):
                reader = ridge(train_x, y, (y, ~y), (.5, .5))
                for j, h in enumerate(test_states):
                    prediction = (decode(h, reader) >= .5).reshape(len(test), -1)
                    preds[target, control, i, j] = np.packbits(prediction, axis=-1)
    return preds


def neighbor_groups(grids):
    near = np.zeros_like(grids, dtype=bool)
    marker = grids == START
    near[:, 1:] |= marker[:, :-1]
    near[:, :-1] |= marker[:, 1:]
    near[:, :, 1:] |= marker[:, :, :-1]
    near[:, :, :-1] |= marker[:, :, 1:]
    wall = (grids == WALL) & near
    wall[:, (0, -1), :] = False
    wall[:, :, (0, -1)] = False
    return near & (grids == FLOOR), wall, ~near & (grids == FLOOR)


def isolated(net, grids, index):
    device = next(net.parameters()).device
    states = []
    for start in range(0, len(grids), 8):
        x = net.embed(torch.as_tensor(grids[start:start + 8], device=device))
        # Identical input for every block. Suppress reinjection in this reset
        # intervention so the layer index cannot double the input to later blocks.
        h = net.step(x, torch.zeros_like(x), index)
        states.append(h.float().cpu().numpy())
    return np.concatenate(states)


def m3(net, fit, test, physical):
    groups = neighbor_groups(fit)
    mask = np.logical_or.reduce(groups)
    groups = [g[mask] for g in groups]
    sham = np.where(test == START, FLOOR, test)
    # [reader (first-block or refit), isolated physical block, marker/sham, board, y, x]
    scores = np.empty((2, physical, 2, *test.shape), np.float32)
    for i in range(physical):
        state = isolated(net, fit, i)
        reader = ridge(state[mask], groups[0], groups, (.5, .25, .25))
        if i == 0:
            first_reader = reader
        for variant, grids in enumerate((test, sham)):
            h = isolated(net, grids, i)
            for k, w in enumerate((first_reader, reader)):
                scores[k, i, variant] = decode(h, w)
    return scores


@torch.inference_mode()
def run(model, random_model, seed, kind, out):
    fit, fit_distance = fixtures("fit", N_FIT)
    test, test_distance = fixtures("test", N_TEST)
    physical = len(model.blocks)
    matrices, one_step = [], []
    for net in (model, random_model):
        net.eval()
        matrices.append(m2(net, fit, test, fit_distance))
        one_step.append(m3(net, fit, test, physical))
    np.savez_compressed(out / "probes.npz", seed=seed, kind=kind, grid=test,
                        distance=test_distance, m2=np.stack(matrices), m3=np.stack(one_step))
