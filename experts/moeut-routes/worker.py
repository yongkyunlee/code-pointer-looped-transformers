"""One isolated Kaggle T4, one checkpoint and one phase."""

import argparse
import os
import platform
import random
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from spec import (
    HF_REPO,
    HF_REV,
    MODELS,
    RELEASE_REV,
    SEED,
    TRAIN_REV,
    digest,
    write_json,
)


def main(args):
    out = args.raw / args.model
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    meta = dict(
        model=args.model,
        phase=args.phase,
        seed=SEED,
        checkpoint_repo=HF_REPO,
        checkpoint_sha256=MODELS[args.model][3],
        revision=HF_REV,
        training=TRAIN_REV,
        release=RELEASE_REV,
        python=platform.python_version(),
        cuda=torch.version.cuda,
    )
    try:
        if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Expected one isolated Kaggle T4")
        meta.update(
            gpu=torch.cuda.get_device_name(),
            card=os.environ["CUDA_VISIBLE_DEVICES"],
            packages={
                p: version(p)
                for p in (
                    "torch",
                    "triton",
                    "sentencepiece",
                    "numpy",
                    "scikit-learn",
                    "scipy",
                    "huggingface-hub",
                    "wandb",
                )
            },
            precision="fp32 weights, fp16 CUDA autocast",
        )
        from freeze_tasks import run as freezes
        from measure import fit_lenses, gate, r1_r4
        from moeut_loader import restore

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(2)
        data = args.raw / "data"
        meta["data_sha256"] = {f.name: digest(f) for f in sorted(data.iterdir())}
        adapter = restore(
            args.model,
            args.cache / f"C4_{args.model}.ckpt",
            args.cache / "tokenizer.model",
            args.cache / "moeut_training_code",
        )
        if args.phase == "gate":
            gate(adapter, data, out)
        else:
            if not all((args.raw / m / "gate-ok.json").exists() for m in MODELS):
                raise RuntimeError("All native gates must pass first")
            if args.phase == "main":
                lenses = fit_lenses(adapter, data, out)
                r1_r4(adapter, data, out, lenses)
                write_json(out / "routes-ok.json", {"passed": True})
            freezes(adapter, data, out)
        write_json(out / f"{args.phase}-ok.json", {"passed": True})
    except Exception:
        write_json(out / f"{args.phase}-failure.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        meta.update(
            seconds=time.monotonic() - started,
            peak_cuda_allocated=torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else None,
            peak_cuda_reserved=torch.cuda.max_memory_reserved()
            if torch.cuda.is_available()
            else None,
        )
        write_json(out / f"{args.phase}-environment.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "main", "freeze"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("raw", type=Path)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args())
