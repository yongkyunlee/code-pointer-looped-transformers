"""K3 can call restore(name, checkpoint, tokenizer_path, training_root) in a CUDA worker."""

import contextlib
import importlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sentencepiece as spm
import torch

from spec import MODELS, TOKEN_SHA, TRAIN_REV, verified


@dataclass
class Adapter:
    model: torch.nn.Module
    tokenizer: spm.SentencePieceProcessor
    width: int
    repeats: int

    def logits(self, inputs, *, require_finite=True):
        """Accept [batch,time] long IDs. Return native dtype, [batch,time,vocab]."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            scores, _ = self.model(inputs.T.contiguous(), None, None)
        if require_finite and not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite native logits")
        return scores.transpose(0, 1)


def restore(name, checkpoint, tokenizer_path, training_root, device="cuda"):
    root = Path(training_root).resolve()
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if sha != TRAIN_REV:
        raise ValueError(f"Unexpected training revision {sha}")
    verified(checkpoint, MODELS[name][3])
    tokenizer = spm.SentencePieceProcessor(model_file=str(verified(tokenizer_path, TOKEN_SHA)))
    sys.path.insert(0, str(root))
    import main as upstream
    from framework.helpers import ArgumentParser
    from tasks.transformer_lm_mixin import TransformerLMMixin

    # Inference-only subset of TrainingHelper's --restore path: the same argument
    # parser, model factory and strict weights, without optimizer or training corpus.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    with patch.object(sys, "argv", ["moeut-restore"]):
        parser = ArgumentParser()
        upstream.register_args(parser)
        args = parser.from_dict(state["run_invariants"]["args"])
    width, repeats = MODELS[name][:2]
    if (
        args.task != "c4_transformer"
        or args.transformer.universal.group_type != "abab"
        or args.transformer.universal.group_size != width
        or args.transformer.encoder_n_layers != width * repeats
        or args.lm.unroll != 1024
        or args.lm.trafo.context_blocks != 0
        or args.lm.trafo.test_context_blocks
        or args.lmds.valid_ratio != 0.005
    ):
        raise ValueError("Checkpoint differs from preregistered architecture or validation split")
    builder = TransformerLMMixin()
    builder.train_set = SimpleNamespace(vocabulary=tokenizer)
    builder.helper = SimpleNamespace(args=args, log=lambda *args: None)
    model = builder.create_model()
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).eval()
    del state
    if list(model.unique_layers) * repeats != list(model.layers):
        raise ValueError("Unexpected physical-layer schedule")
    return Adapter(model.to(device), tokenizer, width, repeats)


@contextlib.contextmanager
def kernel_counter():
    """Count executed native Triton op calls in a successful CUDA forward."""
    module = importlib.import_module("layers.cvmm")
    original = module.cvmm_triton_call
    count = [0]

    def counted(*args):
        result = original(*args)
        if not result.is_cuda:
            raise ValueError("CVMM returned a CPU tensor")
        count[0] += 1
        return result

    with patch.object(module, "cvmm_triton_call", counted):
        yield count
