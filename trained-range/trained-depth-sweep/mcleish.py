"""Llama siblings, pinned to the public McLeish release. All model calls run on Kaggle."""
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path

DEPTHS = [1, 2, 4, 8, 16, 32, 64, 128]
RECURRENT_REVISIONS = {
    4: "c466903f9ab35d827438d6a3fffcca95c47a5c1e",
    8: "45f95e3b88202225e9f948db4441a188b38e7d15",
    16: "157b949fdb897c0476551b8d27978310cd991268",
    32: "a5f6f126e9d9302445346844f1d7d29d111a06eb",
}
MODELS = {
    f"llama{mean}": dict(
        repo=f"smcleish/Recurrent-Llama-3.2-train-recurrence-{mean}", sha=revision,
        depths=DEPTHS, anchor=mean, kind="looped", label=f"Llama · mean {mean}",
        fixed_blocks=8, blocks_per_pass=6,
    ) for mean, revision in RECURRENT_REVISIONS.items()
}
MODELS["regular"] = dict(
    repo="smcleish/Llama-3.2-non-recurrent-posttrained",
    sha="004e96ace360c1a37c08f4555227136e845087b3",
    depths=DEPTHS, anchor=1, kind="regular", label="Regular Llama",
    fixed_blocks=10, blocks_per_pass=6,
)


def _model(spec, device, dtype):
    from transformers import AutoModelForCausalLM
    regular = spec["kind"] == "regular"
    args = {"attn_implementation": "sdpa"} if regular else {}
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"], revision=spec["sha"], code_revision=spec["sha"],
        trust_remote_code=not regular, use_safetensors=True, torch_dtype=dtype,
        device_map={"": device}, **args,
    ).eval().requires_grad_(False)
    assert model.config._commit_hash == spec["sha"]
    assert model.get_input_embeddings().weight.dtype == dtype
    if regular:
        assert len(model.model.layers) == model.config.num_hidden_layers == 16
    else:
        stack = model.transformer
        assert (len(stack.prelude), len(stack.core_block), len(stack.coda)) == (4, 6, 4)
        assert model.config.mean_recurrence == spec["anchor"]
        assert model.config.sampling_scheme == "poisson-lognormal-filling"
        assert model.config.test_time_noise == 0
    return model


def load(key, device):
    import torch
    from transformers import AutoTokenizer
    if not Path("/kaggle/working").is_dir() or "T4" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Select NVIDIA T4 on the private Kaggle notebook.")
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    spec = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["sha"], use_fast=True)
    return Adapter(spec, _model(spec, device, torch.float16), tokenizer, device)


class Adapter:
    def __init__(self, spec, model, tokenizer, device):
        self.spec, self.model, self.tokenizer, self.device = spec, model, tokenizer, device

    def _state(self, ids, seed):
        """Fix the draw shape so batching and prompt length cannot change a prompt's noise."""
        import torch
        if self.spec["kind"] == "regular":
            return None
        count, length = ids.shape
        seeds = [int(seed)] * count if isinstance(seed, Integral) else list(seed)
        if len(seeds) != count or length > 512:
            raise ValueError("Supply a seed for each sequence, with at most 512 input tokens.")
        weights = self.model.get_input_embeddings().weight
        template = weights.new_empty((1, 512, weights.shape[-1]))
        states = {}
        with torch.cuda.device(self.device):
            for value in set(seeds):
                torch.cuda.manual_seed(int(value))
                states[value] = self.model.initialize_state(template)[:, :length]
        return torch.cat([states[value] for value in seeds], dim=0)

    def sweep(self, ids, depths, seed):
        """Yield final-position vocabulary logits at the requested positive depths; inputs are unpadded."""
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        depths = set(depths)
        if not depths or min(depths) < 1:
            raise ValueError("Depths must be positive.")
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            if self.spec["kind"] == "regular":
                yield from self._regular(ids, depths)
            else:
                yield from self._recurrent(ids, depths, self._state(ids, seed))

    def _recurrent(self, ids, depths, hidden):
        import torch
        model = self.model
        stack = model.transformer
        emb = stack.wte(ids) * model.emb_scale
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        freqs = model.rotary_emb(emb, positions)
        index = torch.tensor(-1, dtype=torch.long)
        for layer in stack.prelude:
            index += 1
            emb = layer(emb, freqs, index, None, None)
        for depth in range(1, max(depths) + 1):
            hidden, index = model.core_block_forward(hidden, emb, freqs, None, None, index, depth - 1)
            if depth in depths:
                # McLeish's native forward enters its coda directly. The inherited
                # Huginn predict_from_latents helper applies an extra RMSNorm.
                tail = hidden
                coda_index = torch.tensor(0, dtype=torch.long)
                for layer in stack.coda:
                    coda_index -= 1
                    tail = layer(tail, freqs, coda_index, None, None)
                yield depth, model.lm_head(stack.ln_f(tail[:, -1])).float()

    def _regular(self, ids, depths):
        import torch
        from transformers.masking_utils import create_causal_mask
        model = self.model
        stack = model.model
        hidden = stack.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device)
        mask = create_causal_mask(
            config=model.config, input_embeds=hidden, attention_mask=None,
            cache_position=positions, past_key_values=None, position_ids=positions[None, :],
        )
        args = dict(attention_mask=mask, cache_position=positions, use_cache=False,
                    position_ids=positions[None, :],
                    position_embeddings=stack.rotary_emb(hidden, positions[None, :]))
        for layer in stack.layers[:6]:
            hidden = layer(hidden, **args)
        for depth in range(1, max(depths) + 1):
            for layer in stack.layers[6:12]:
                hidden = layer(hidden, **args)
            if depth in depths:
                tail = hidden
                for layer in stack.layers[12:]:
                    tail = layer(tail, **args)
                yield depth, model.lm_head(stack.norm(tail[:, -1])).float()

    @staticmethod
    @contextmanager
    def _repeat_regular(model, depth):
        """Independent native forward through a literally expanded layer list."""
        import torch
        original = model.model.layers
        count = model.config.num_hidden_layers
        try:
            if depth != 1:
                order = [*original[:6], *(list(original[6:12]) * depth), *original[12:]]
                model.model.layers = torch.nn.ModuleList(order)
                model.config.num_hidden_layers = len(order)
            yield
        finally:
            model.model.layers = original
            model.config.num_hidden_layers = count

    def _native(self, model, ids, state, depth):
        if self.spec["kind"] == "regular":
            with self._repeat_regular(model, depth):
                return model(ids, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        dtype = model.get_input_embeddings().weight.dtype
        return model(ids, input_states=state.to(dtype), num_steps=depth,
                     use_cache=False).logits[:, -1].float()

    def validate(self, ids, seed):
        """Compare the sweep with native FP16 and independently loaded native FP32 weights."""
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        anchor = self.spec["anchor"]
        depths = {1, max(2, anchor)}
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            state = self._state(ids, seed)
            measured = dict(self.sweep(ids, depths, seed))
            half = {}
            for depth, scores in measured.items():
                native = self._native(self.model, ids, state, depth)
                torch.testing.assert_close(scores, native, rtol=0.002, atol=0.025)
                error = (scores - native).abs()
                half[str(depth)] = dict(max_abs=error.max().item(),
                                        max_error_ratio=(error / (0.025 + 0.002 * native.abs())).max().item(),
                                        top1_equal=bool(torch.equal(scores.argmax(-1), native.argmax(-1))))
            # Reload at source precision. Widening FP16 weights would preserve their rounding error.
            reference = _model(self.spec, self.device, torch.float32)
            native = self._native(reference, ids, state, anchor)
            scores = measured[anchor]
            cosine = torch.nn.functional.cosine_similarity(scores, native, dim=-1).min().item()
            rmse = (scores - native).square().mean().sqrt().item()
            full = dict(depth=anchor, cosine=cosine, rmse=rmse,
                        max_abs=(scores - native).abs().max().item(),
                        top1_equal=bool(torch.equal(scores.argmax(-1), native.argmax(-1))))
            if not (cosine >= 0.999 and rmse <= 0.15):
                raise ValueError(f"FP32 reference failed at anchor {anchor}: {full}")
        return dict(native_fp16=half, native_fp32=full, input_ids=ids.tolist(),
                    checkpoint=self.spec["sha"], seed=seed, dtype="float16")
