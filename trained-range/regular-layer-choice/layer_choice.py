"""Apply a preregistered layer range to the pinned W4 Llama adapter on Kaggle."""
from contextlib import contextmanager

import mcleish
from design import RULES


def load(rule, device):
    key = "llama4" if rule == "llama4" else "regular"
    base = mcleish.load(key, device)
    adapter = LayerChoiceAdapter(base.spec, base.model, base.tokenizer, base.device)
    adapter.start, adapter.stop = RULES[rule]
    return adapter


class LayerChoiceAdapter(mcleish.Adapter):
    def _regular(self, ids, depths):
        """Run a prefix once, save exits from one growing loop, then run each suffix once."""
        import torch
        from transformers.masking_utils import create_causal_mask

        stack = self.model.model
        hidden = stack.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device)
        mask = create_causal_mask(
            config=self.model.config, input_embeds=hidden, attention_mask=None,
            cache_position=positions, past_key_values=None, position_ids=positions[None, :],
        )
        args = dict(attention_mask=mask, cache_position=positions, use_cache=False,
                    position_ids=positions[None, :],
                    position_embeddings=stack.rotary_emb(hidden, positions[None, :]))
        prefix = stack.layers[:self.start]
        block = stack.layers[self.start:self.stop]
        suffix = stack.layers[self.stop:]
        for layer in prefix:
            hidden = layer(hidden, **args)
        for depth in range(1, max(depths) + 1):
            for layer in block:
                hidden = layer(hidden, **args)
            if depth in depths:
                tail = hidden
                for layer in suffix:
                    tail = layer(tail, **args)
                yield depth, self.model.lm_head(stack.norm(tail[:, -1])).float()

    @contextmanager
    def _repeat_regular(self, model, depth):
        """Validate against HF's unmodified forward on a literally expanded stack."""
        import torch

        if depth == 1:
            yield
            return
        layers = model.model.layers
        count = model.config.num_hidden_layers
        try:
            order = [*layers[:self.start], *(list(layers[self.start:self.stop]) * depth),
                     *layers[self.stop:]]
            model.model.layers = torch.nn.ModuleList(order)
            model.config.num_hidden_layers = len(order)
            yield
        finally:
            model.model.layers = layers
            model.config.num_hidden_layers = count

    def validate_rule(self, input_ids, seed, digit_ids, deepest, output):
        """Compare literal native forwards and archive the full vectors for independent audit."""
        import numpy as np
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ids = torch.as_tensor([input_ids], dtype=torch.long, device=self.device)
        anchor = self.spec["anchor"]
        shallow = {1, max(2, anchor)}
        exits = shallow | {deepest}
        arrays = {}
        half_checks = {}
        full_checks = {}
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            state = self._state(ids, seed)
            measured = dict(self.sweep(ids, exits, seed))
            for depth in sorted(exits):
                scores = measured[depth]
                native = self._native(self.model, ids, state, depth)
                if not torch.isfinite(scores).all().item() or not torch.isfinite(native).all().item():
                    raise FloatingPointError(f"Nonfinite FP16 reference logits at depth {depth}")
                torch.testing.assert_close(scores, native, rtol=0.002, atol=0.025)
                error = (scores - native).abs()
                half_checks[depth] = dict(
                    max_abs=error.max().item(),
                    max_error_ratio=(error / (0.025 + 0.002 * native.abs())).max().item(),
                    top1_equal=bool(torch.equal(scores.argmax(-1), native.argmax(-1))),
                )
                arrays[f"measured_{depth}"] = scores.cpu().numpy()
                arrays[f"native16_{depth}"] = native.cpu().numpy()

            reference = mcleish._model(self.spec, self.device, torch.float32)
            for depth in (anchor, deepest):
                scores = measured[depth]
                native = self._native(reference, ids, state, depth)
                if not torch.isfinite(native).all().item():
                    raise FloatingPointError(f"Nonfinite FP32 reference logits at depth {depth}")
                arrays[f"native32_{depth}"] = native.cpu().numpy()
                first = int(scores.argmax(-1).item())
                reference_first = int(native.argmax(-1).item())
                full_checks[depth] = dict(
                    depth=depth,
                    cosine=torch.nn.functional.cosine_similarity(scores, native, dim=-1).item(),
                    rmse=(scores - native).square().mean().sqrt().item(),
                    max_abs=(scores - native).abs().max().item(), top1_equal=first == reference_first,
                )
                if depth == deepest:
                    full_checks[depth].update(
                        added_calls=(depth - 1) * (self.stop - self.start),
                        fp16_top_id=first, fp32_top_id=reference_first,
                        fp16_top_digit=scores[0, digit_ids].argmax().item(),
                        fp32_top_digit=native[0, digit_ids].argmax().item(),
                        native_fp16_max_abs=half_checks[depth]["max_abs"],
                        native_fp16_max_error_ratio=half_checks[depth]["max_error_ratio"],
                        native_fp16_top1_equal=half_checks[depth]["top1_equal"],
                    )
        np.savez_compressed(output, **arrays)
        full_anchor = full_checks[anchor]
        if not (full_anchor["cosine"] >= 0.999 and full_anchor["rmse"] <= 0.15):
            raise ValueError(f"FP32 reference failed at trained anchor {anchor}: {full_anchor}")
        return dict(native_fp16={str(d): half_checks[d] for d in sorted(shallow)},
                    native_fp32=full_anchor, deep_fp32=full_checks[deepest],
                    input_ids=ids.tolist(), digit_ids=digit_ids, checkpoint=self.spec["sha"],
                    seed=seed, dtype="float16")
