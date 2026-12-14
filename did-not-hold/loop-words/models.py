"""Pinned frozen W9 checkpoints and matched boundary captures. Run only on Kaggle T4s.

Pins, attention backends, and unpadded tokenization follow highlighter-scale/measure.py.
The published native forward supplies the reference logits at every token.
"""
import gc
from pathlib import Path

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODELS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "retro": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
}
SITES = ("q1", "q2", "q3", "q4")
PROBE = "The blue box holds a red apple. The green box holds a yellow pear."


def _weights(name, dtype):
    repo, revision = MODELS[name]
    options = {} if name == "retro" else {
        "attn_implementation": "eager" if name == "ouro" else "sdpa"
    }
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, code_revision=revision, use_safetensors=True,
        trust_remote_code=name in {"ouro", "retro"}, torch_dtype=dtype,
        device_map={"": "cuda:0"}, **options,
    ).eval().requires_grad_(False)
    if getattr(model.config, "_commit_hash", revision) not in (None, revision):
        raise ValueError("Unexpected checkpoint revision")
    return model


def load(name):
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("W9 model execution requires the private Kaggle T4 notebook")
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Assign each W9 worker one T4 with CUDA_VISIBLE_DEVICES")
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    repo, revision = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Token offsets require a fast tokenizer")
    return Engine(name, _weights(name, torch.float16), tokenizer)


def _block_state(output):
    return output[0] if isinstance(output, tuple) else output


class Engine:
    def __init__(self, name, model, tokenizer):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.E = model.get_input_embeddings().weight
        head = model.get_output_embeddings()
        self.O = head.weight
        self.device = self.E.device
        if self.E.dtype != torch.float16 or self.E.shape != self.O.shape:
            raise ValueError("Expected matching input/output row shapes and fp16 weights")
        if head is not model.lm_head or head.bias is not None:
            raise ValueError("Pinned native head must be a bias-free linear map")
        if getattr(model.config, "final_logit_softcapping", None):
            raise ValueError("This readout requires uncapped native logits")
        self.vocab_ids = sorted(set(tokenizer.get_vocab().values()))
        if not self.vocab_ids or self.vocab_ids[0] < 0 or self.vocab_ids[-1] >= len(self.E):
            raise ValueError("Tokenizer contains an ID outside the paired embedding matrices")
        if name == "retro":
            stack = model.transformer
            counts = tuple(map(len, (stack.prelude, stack.core_block, stack.coda)))
            if counts != (4, 6, 4) or model.config.mean_recurrence != 4 or model.config.test_time_noise != 0:
                raise ValueError("Unexpected recurrent Llama architecture or test-time noise")
            blocks = [4 + 6 * depth for depth in range(1, 5)]
            final = blocks[-1] + 4
            boundary = "last core block, before coda"
        elif name == "ouro":
            if model.model.total_ut_steps != 4 or len(model.model.layers) != 24:
                raise ValueError("Unexpected Ouro architecture")
            blocks, final = [24, 48, 72, 96], 96
            boundary = "post-loop RMSNorm; inner is raw block 12 of pass 3 (60 executed)"
        else:
            n = len(model.model.layers)
            if n != {"dense": 16, "qwen": 28}[name]:
                raise ValueError("Unexpected regular stack size")
            blocks, final = [n * q // 4 for q in range(1, 5)], n
            boundary = "raw decoder block output, before final norm"
        self.meta = dict(
            model=name, repository=MODELS[name][0], revision=MODELS[name][1],
            tokenizer_revision=MODELS[name][1], torch=str(torch.__version__),
            transformers=transformers.__version__, dtype="float16", gpu=torch.cuda.get_device_name(),
            output_rows=len(self.O), tokenizer_rows=len(self.vocab_ids), width=self.E.shape[1],
            tie_word_embeddings=getattr(model.config, "tie_word_embeddings", None),
            tie_embeddings=getattr(model.config, "tie_embeddings", None),
            weights_share_storage=self.E.data_ptr() == self.O.data_ptr(),
            boundary=boundary, captured_blocks=dict(zip(SITES, blocks)),
            native_final_blocks=final, add_special_tokens=False, use_cache=False,
        )
        if name == "ouro":
            self.meta["captured_blocks"]["inner"] = 60

    def _native_args(self, ids, seed):
        if self.name == "ouro":
            return {"exit_at_step": 3}
        if self.name != "retro":
            return {}
        # One draw for the entire trajectory, shared with every reference replay.
        shape = (1, ids.shape[1], self.E.shape[1])
        with torch.random.fork_rng(devices=[self.device]):
            torch.cuda.manual_seed(seed)
            initial = self.model.initialize_state(self.E.new_empty(shape))
        return {"num_steps": 4, "input_states": initial}

    def _capture(self, ids, options):
        states, head_inputs, handles = {}, [], []

        def save(name):
            def hook(module, inputs, output):
                states[name] = _block_state(output)[0].detach()
            return hook

        def register(module, fn):
            handles.append(module.register_forward_hook(fn))

        def capture_head(module, inputs):
            head_inputs.append(inputs[0][0].detach())

        def capture_quarter(module, inputs, output):
            states[SITES[len(quarters)]] = _block_state(output)[0].detach()
            quarters.append(None)

        quarters = []
        try:
            handles.append(self.model.lm_head.register_forward_pre_hook(capture_head))
            if self.name == "retro":
                # core_block_forward returns the final block's output verbatim.
                register(self.model.transformer.core_block[-1], capture_quarter)
            elif self.name == "ouro":
                register(self.model.model.norm, capture_quarter)
                def capture_inner(module, inputs, kwargs, output):
                    if kwargs["current_ut"] == 2:
                        states["inner"] = _block_state(output)[0].detach()
                handles.append(self.model.model.layers[11].register_forward_hook(
                    capture_inner, with_kwargs=True))
            else:
                for site in SITES:
                    depth = self.meta["captured_blocks"][site]
                    register(self.model.model.layers[depth - 1], save(site))
            result = self.model(input_ids=ids, use_cache=False, **options)
        finally:
            for handle in handles:
                handle.remove()
        expected = set(SITES) | ({"inner"} if self.name == "ouro" else set())
        if states.keys() != expected or len(head_inputs) != 1:
            raise ValueError("Native forward did not visit all expected sites and one head")
        final = head_inputs[0]
        if final.shape != (ids.shape[1], self.E.shape[1]) or not all(
            value.shape == final.shape and torch.isfinite(value).all() for value in states.values()
        ):
            raise ValueError("Invalid token-level capture")
        logits = result.logits[0]
        if not torch.isfinite(final).all() or not torch.isfinite(logits).all():
            raise ValueError("Nonfinite native predictions")
        return states, final, logits

    @torch.no_grad()
    def encode(self, text, seed):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=self.device)
        if ids.shape[1] < 1:
            raise ValueError("Empty passage")
        with sdpa_kernel(SDPBackend.MATH):
            states, final, logits = self._capture(ids, self._native_args(ids, seed))
        return encoded.input_ids, encoded.offset_mapping, states, final, logits.argmax(-1)

    @torch.no_grad()
    def validate(self):
        tokens = self.tokenizer.encode(PROBE, add_special_tokens=False)
        ids = torch.tensor([tokens], device=self.device)
        options = self._native_args(ids, 101)
        with sdpa_kernel(SDPBackend.MATH):
            states, final, native = self._capture(ids, options)
            # Independent, unhooked native forward (reference for state and head parity).
            ref = self.model(input_ids=ids, use_cache=False, **options).logits[0].float()
            projection = self.model.lm_head(final.unsqueeze(0))[0].float()
            torch.testing.assert_close(native.float(), ref, atol=0.002, rtol=0.001)
            torch.testing.assert_close(projection, ref, atol=0.002, rtol=0.001)
            error = (projection - ref).abs().max().item()
            if error > 0.10 or not torch.equal(projection.argmax(-1), ref.argmax(-1)):
                raise ValueError("FP16 captured head does not reproduce native predictions")
            state_errors = {}
            if self.name == "retro":
                for depth, key in enumerate(SITES, 1):
                    replay = self.model(input_ids=ids, use_cache=False,
                                        **dict(options, num_steps=depth)).latent_states[0]
                    state_errors[key] = (states[key] - replay).abs().max().item()
            elif self.name == "ouro":
                _, replay, _ = self.model.model(input_ids=ids, use_cache=False)
                for key, expected in zip(SITES, replay):
                    state_errors[key] = (states[key] - expected[0]).abs().max().item()
            else:
                replay = self.model.model(input_ids=ids, use_cache=False, output_hidden_states=True)
                for key in SITES:
                    depth = self.meta["captured_blocks"][key]
                    actual = states[key]
                    if key == "q4":
                        actual = self.model.model.norm(actual)
                    state_errors[key] = (actual - replay.hidden_states[depth][0]).abs().max().item()
            if set(state_errors) != set(SITES) or max(state_errors.values()) > 0.002:
                raise ValueError(f"Boundary replay mismatch: {state_errors}")
            # Load the original pinned checkpoint directly in fp32. Casting the fp16
            # instance up would keep its already-rounded weights.
            reference_model = _weights(self.name, torch.float32)
            if reference_model.get_input_embeddings().weight.dtype != torch.float32:
                raise ValueError("Precision reference did not load in fp32")
            reference_args = dict(options)
            if self.name == "retro":
                reference_args["input_states"] = options["input_states"].float()
            fp32 = reference_model(input_ids=ids, use_cache=False, **reference_args).logits[0].float()
            delta = (ref - fp32).abs()
            max_delta, mean_delta = delta.max().item(), delta.mean().item()
            same = ref.argmax(-1).eq(fp32.argmax(-1))
            agreement = same.float().mean().item()
            if not torch.isfinite(delta).all() or max_delta > 1 or mean_delta > .10 or agreement < .80:
                raise ValueError(f"FP32 reference failed: max={max_delta} mean={mean_delta} top1={agreement}")
            receipt = dict(**self.meta, position_count=len(tokens), token_ids=tokens,
                           reference_seed=101, reference_text=PROBE, fp16_native_max_abs=error,
                           fp16_capture_max_errors=state_errors, fp16_vs_fp32_max_abs=max_delta,
                           fp16_vs_fp32_mean_abs=mean_delta, fp16_vs_fp32_top1_fraction=agreement,
                           fp16_vs_fp32_top1_matches=same.tolist(),
                           fp16_vs_fp32_position_max_abs=delta.max(dim=1).values.tolist(),
                           fp16_vs_fp32_position_mean_abs=delta.mean(dim=1).tolist())
            del reference_model
        gc.collect()
        torch.cuda.empty_cache()
        return receipt
