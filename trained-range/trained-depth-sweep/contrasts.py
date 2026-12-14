"""Pinned Ouro and Huginn contrasts, adapted from the Wave 1 no-cache depth sweep."""
from pathlib import Path

_OURO = [
    ("ouro14", "Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", 24),
    ("ouro26", "Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd", 48),
    ("thinking14", "Ouro-1.4B-Thinking", "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d", 24),
    ("thinking26", "Ouro-2.6B-Thinking", "f1edd81e7ac41355db670500ceaf204e0f73af68", 48),
]
MODELS = {
    key: dict(repo=f"ByteDance/{label}", sha=sha, depths=[1, 2, 4, 8, 16, 32],
              anchor=4, kind="contrast", label=label, fixed_blocks=0, blocks_per_pass=layers)
    for key, label, sha, layers in _OURO
}
MODELS["huginn"] = dict(repo="tomg-group-umd/huginn-0125",
                       sha="bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                       depths=[1, 2, 4, 8, 16, 32, 64, 128], anchor=32, kind="contrast",
                       label="Huginn", fixed_blocks=4, blocks_per_pass=4)


def _model(spec, device, dtype):
    from transformers import AutoModelForCausalLM

    kwargs = {} if spec["label"] == "Huginn" else {"attn_implementation": "eager"}
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"], revision=spec["sha"], code_revision=spec["sha"],
        trust_remote_code=True, use_safetensors=True, torch_dtype=dtype,
        device_map={"": device}, **kwargs,
    ).eval().requires_grad_(False)
    assert model.config._commit_hash == spec["sha"]
    assert model.get_input_embeddings().weight.dtype == dtype
    if spec["label"] == "Huginn":
        assert model.config.mean_recurrence == 32 and model.config.test_time_noise == 0
        assert model.config.sampling_scheme == "poisson-lognormal-filling"
        stack = model.transformer
        assert [len(stack.prelude), len(stack.core_block), len(stack.coda)] == [2, 4, 2]
    else:
        assert not model.model.has_sliding_layers and model.model.total_ut_steps == 4
        assert len(model.model.layers) == spec["blocks_per_pass"]
    return model


def load(key, device):
    import torch
    from transformers import AutoTokenizer

    if not Path("/kaggle/working").is_dir() or "T4" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Run checkpoint inference in the private Kaggle T4 notebook.")
    spec = MODELS[key]
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["sha"], use_fast=True)
    return Adapter(spec, _model(spec, device, torch.float16), tokenizer, device)


class Adapter:
    def __init__(self, spec, model, tokenizer, device):
        self.spec, self.model, self.tokenizer, self.device = spec, model, tokenizer, device

    def _initial_state(self, ids, seed):
        """A corpus seed fixes the same positional noise at every depth and batch size."""
        import torch

        count, length = ids.shape
        if length > 512:
            raise ValueError("Huginn noise table supports at most 512 positions.")
        weight = self.model.get_input_embeddings().weight
        with torch.cuda.device(self.device):
            torch.cuda.manual_seed(int(seed))
            template = weight.new_empty((1, 512, weight.shape[1]))
            noise = self.model.initialize_state(template)[:, :length]
        return noise.expand(count, -1, -1)

    def sweep(self, ids, depths, seed):
        """Yield last-token vocabulary logits for equal-length batches without padding."""
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        depths = set(depths)
        if not depths or min(depths) < 1 or ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError("Need positive depths and a nonempty (batch, tokens) input.")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            if self.spec["label"] == "Huginn":
                yield from self._huginn(ids, depths, self._initial_state(ids, seed))
            else:
                yield from self._ouro(ids, depths)

    def _ouro(self, ids, depths):
        import torch
        from transformers.masking_utils import create_causal_mask

        backbone = self.model.model
        hidden = backbone.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device)
        mask = create_causal_mask(config=self.model.config, input_embeds=hidden, attention_mask=None,
                                  cache_position=positions, past_key_values=None, position_ids=positions[None, :])
        args = dict(attention_mask=mask, cache_position=positions, use_cache=False,
                    position_ids=positions[None, :],
                    position_embeddings=backbone.rotary_emb(hidden, positions[None, :]))
        for depth in range(1, max(depths) + 1):
            for layer in backbone.layers:
                hidden = layer(hidden, current_ut=depth - 1, **args)
            # Ouro feeds the normalized boundary into the next pass.
            hidden = backbone.norm(hidden)
            if depth in depths:
                yield depth, self.model.lm_head(hidden[:, -1:, :])[:, -1].float()

    def _huginn(self, ids, depths, state):
        import torch

        model = self.model
        freqs = model.freqs_cis[:, :ids.shape[1]]
        emb = model.transformer.wte(ids) * model.emb_scale
        block_index = torch.tensor(-1, dtype=torch.long)
        for layer in model.transformer.prelude:
            block_index += 1
            emb = layer(emb, freqs, block_index, None, None)
        for depth in range(1, max(depths) + 1):
            state, block_index = model.core_block_forward(
                state, emb, freqs, None, None, block_index, depth - 1)
            if depth in depths:
                yield depth, model.predict_from_latents(state).logits[:, -1].contiguous()

    def _native(self, model, ids, state, depth):
        weight = model.get_input_embeddings().weight
        ids = ids.to(weight.device)
        if self.spec["label"] == "Huginn":
            logits = model(ids, input_states=state.to(weight), num_steps=depth, use_cache=False).logits
        else:
            original = model.model.total_ut_steps
            try:
                model.model.total_ut_steps = depth
                logits = model(ids, exit_at_step=depth - 1, logits_to_keep=1, use_cache=False).logits
            finally:
                model.model.total_ut_steps = original
        return logits[:, -1].float().cpu()

    def validate(self, ids, seed):
        """Check FP16 native parity at two depths and full-vocabulary FP32 logits at depth one."""
        import fcntl
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)[:1]
        depths = [1, self.spec["anchor"]]
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            state = self._initial_state(ids, seed) if self.spec["label"] == "Huginn" else None
            scores = {depth: logits.float().cpu() for depth, logits in self.sweep(ids, depths, seed)}
            half = {}
            for depth, measured in scores.items():
                native = self._native(self.model, ids, state, depth)
                torch.testing.assert_close(measured, native, rtol=0.001, atol=0.002)
                match = bool(torch.equal(measured.argmax(-1), native.argmax(-1)))
                if not match:
                    raise ValueError(f"Native and manual FP16 top tokens differ at depth {depth}.")
                error = (measured - native).abs()
                ratio = error / (0.002 + 0.001 * native.abs())
                half[str(depth)] = dict(max_abs=error.max().item(),
                                        max_error_ratio=ratio.max().item(), top1_equal=match)

            # The larger checkpoints in both precisions exceed one T4.
            # Serialize fresh reference loads, including host RAM during GPU loading.
            with open("/tmp/trained-depth-fp32.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                torch.cuda.empty_cache()
                nbytes = 4 * sum(p.numel() for p in self.model.parameters())
                free, _ = torch.cuda.mem_get_info(self.device)
                ref_device = self.device if nbytes + 1.5 * 2**30 < free else "cpu"
                reference = _model(self.spec, ref_device, torch.float32)
                native = self._native(reference, ids, state, depth=1)
                del reference
            measured = scores[1]
            difference = measured - native
            relative = (difference.norm() / native.norm()).item()
            cosine = torch.nn.functional.cosine_similarity(measured, native, dim=-1).min().item()
            full = dict(depth=1, device=str(ref_device), cosine=cosine, relative_l2=relative,
                        rmse=difference.square().mean().sqrt().item(), max_abs=difference.abs().max().item(),
                        top1_equal=bool(torch.equal(measured.argmax(-1), native.argmax(-1))))
            if not (relative <= 0.05 and cosine >= 0.995):
                raise ValueError(f"FP32 reference failed for {self.spec['label']}: {full}")
        return dict(native_fp16=half, native_fp32=full, input_ids=ids.tolist(),
                    checkpoint=self.spec["sha"], seed=seed, dtype="float16")
