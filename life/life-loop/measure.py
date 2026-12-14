"""Kaggle evaluation. Keep individual boards and exits so a CPU audit can rescore them."""
from pathlib import Path

import numpy as np
import torch


SIDE = 16
TEST_SEED = 481516
CALIBRATION_SEED = 481517
RIDGE = 1e-3


def soup(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((64, SIDE, SIDE)) < 0.30).astype(np.uint8)


def patterns():
    boards = np.zeros((3, SIDE, SIDE), dtype=np.uint8)
    for row, col in ((4, 5), (5, 6), (6, 4), (6, 5), (6, 6)):
        boards[0, row, col] = 1
    boards[1, 7, 6:9] = 1
    boards[2, 7:9, 7:9] = 1
    return boards


def neighborhoods():
    boards = np.zeros((512, SIDE, SIDE), dtype=np.uint8)
    ids = np.arange(512)
    for bit in range(9):
        row, col = divmod(bit, 3)
        boards[:, 7 + row, 7 + col] = (ids >> bit) & 1
    return boards


def generation_one(boards):
    count = np.zeros_like(boards)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                count += np.roll(boards, (dy, dx), axis=(1, 2))
    return (count == 3) | ((boards != 0) & (count == 2))


def autocast(fp16):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16)


def first_features(model, inputs):
    with autocast(True):
        state = model.start(inputs, 8)
        return model.features(model.advance(state, 1))


def fit_reader(model, calibration, device):
    # Estimate an intercept separately, so ridge only penalizes feature weights.
    batched = torch.from_numpy(calibration).to(device=device, dtype=torch.float32)
    features = torch.cat([first_features(model, b) for b in batched.split(16)])
    x = features.flatten(0, -2).double()
    y = torch.from_numpy(generation_one(calibration)).to(device).flatten().double() * 2 - 1
    x_mean, y_mean = x.mean(0), y.mean()
    x = x - x_mean
    gram = x.T @ x
    gram.diagonal().add_(RIDGE * len(x))
    coef = torch.linalg.solve(gram, x.T @ (y - y_mean))
    intercept = y_mean - x_mean @ coef
    return torch.cat((coef, intercept[None])).float()


def packed(signs):
    """Leading axes are exits and/or boards; last two axes are row and column."""
    data = signs.to("cpu", dtype=torch.uint8).numpy()
    return np.packbits(data.reshape(*data.shape[:-2], -1), axis=-1)


def rollout(model, boards, steps, request_t, device, reader=None, fp16=True):
    inputs = torch.as_tensor(boards, device=device, dtype=torch.float32)
    with autocast(fp16):
        state = model.start(inputs, request_t)
    native, transfer = [], []
    for step in range(1, steps + 1):
        with autocast(fp16):
            state = model.advance(state, step)
            native.append(model.read(state).float())
            if reader is not None:
                features = model.features(state).float()
        if reader is not None:
            # The ridge reader itself uses FP32 even for FP16 network execution.
            transfer.append(features @ reader[:-1] + reader[-1])
    native = torch.stack(native)
    transfer = torch.stack(transfer) if reader is not None else None
    if not native.isfinite().all() or (transfer is not None and not transfer.isfinite().all()):
        raise FloatingPointError(f"Nonfinite readout at requested generation {request_t}")
    return native, transfer


def trajectories(model, inputs, steps, device, reader):
    native, probe = [], []
    for boards in np.array_split(inputs, max(1, len(inputs) // 16)):
        raw, transferred = rollout(model, boards, steps, 8, device, reader)
        native.append(packed(raw >= 0))
        probe.append(packed(transferred >= 0))
    return np.concatenate(native, axis=1), np.concatenate(probe, axis=1)


@torch.inference_mode()
def evaluate(model, seed, arm, job_dir):
    """Evaluate the reloaded model in the worker's current CUDA device context."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Measurement requires the Kaggle GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    regular = arm.startswith("regular_")
    out = {"soup_input": soup(TEST_SEED), "probe_input": soup(CALIBRATION_SEED),
           "pattern_input": patterns()}
    reader = fit_reader(model, out["probe_input"], device)
    out["probe_weights"] = reader.cpu().numpy()
    for panel, steps in (("soup", 8 if regular else 32), ("pattern", 8 if regular else 256)):
        native, probe = trajectories(model, out[f"{panel}_input"], steps, device, reader)
        out[f"{panel}_native"] = native
        out[f"{panel}_probe"] = probe

    # The ref trajectory tests long-run arithmetic sensitivity on all held-out patterns.
    fp32_patterns, _ = rollout(model, out["pattern_input"], 8 if regular else 256,
                                8, device, fp16=False)
    out["pattern_fp32"] = packed(fp32_patterns >= 0)
    for fp16 in (False, True):
        logits, _ = rollout(model, out["soup_input"][:4], 8, 8, device, fp16=fp16)
        out["fp16_logits" if fp16 else "fp32_logits"] = logits[[0, 7]].cpu().numpy()

    reference_boards = torch.as_tensor(out["soup_input"][:4], device=device, dtype=torch.float32)
    with autocast(True):
        direct = model(reference_boards, 8).float().cpu().numpy()
    out["direct_fp16_logits"] = direct
    if not np.array_equal(direct, out["fp16_logits"][-1]):
        raise ValueError("Stepwise readout does not reproduce the native forward pass at T=8")

    # Layer one and the regular model's full T=1 forward answer distinct questions.
    center_native, center_probe, center_endpoint = [], [], []
    for boards in np.array_split(neighborhoods(), 32):
        native, probe = rollout(model, boards, 1, 8, device, reader)
        center_native.append((native[0, :, 8, 8] >= 0).byte().cpu().numpy())
        center_probe.append((probe[0, :, 8, 8] >= 0).byte().cpu().numpy())
        if regular:
            final, _ = rollout(model, boards, 8, 1, device)
            center_endpoint.append((final[-1, :, 8, 8] >= 0).byte().cpu().numpy())
    out["rule_native"] = np.concatenate(center_native)
    out["rule_probe"] = np.concatenate(center_probe)
    if regular:
        out["rule_endpoint"] = np.concatenate(center_endpoint)
        endpoints = []
        for t in range(1, 9):
            parts = []
            for boards in np.array_split(out["soup_input"], 4):
                values, _ = rollout(model, boards, 8, t, device)
                parts.append(packed(values[-1] >= 0))
            endpoints.append(np.concatenate(parts))
        out["endpoint_native"] = np.stack(endpoints)

    dest = Path(job_dir) / "eval.npz"
    temp = dest.with_name("eval.partial.npz")
    np.savez_compressed(temp, **out)
    temp.replace(dest)
    print(f"Measured {arm} seed {seed}: {dest.name}", flush=True)
