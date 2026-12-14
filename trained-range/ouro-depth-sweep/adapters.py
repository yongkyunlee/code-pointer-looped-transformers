"""No-cache depth sweeps of three pinned checkpoints, for GPU inference on Kaggle."""
import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask


CHECKPOINTS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
}
# A fixed draw shape makes Huginn's random prefix independent of batch and decode length.
NOISE_POSITIONS = 256


class Adapter:
    def __init__(self, name, model, tokenizer):
        self.name = name
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = model.get_input_embeddings().weight.device
        self.noise = {}
        if name == "huginn":
            assert model.config.mean_recurrence == 32
            assert model.config.test_time_noise == 0
        else:
            assert not model.model.has_sliding_layers
            if name == "qwen":
                assert len(model.model.layers) == 28
            else:
                assert model.model.total_ut_steps == 4 and len(model.model.layers) == 24

    @classmethod
    def load(cls, name):
        if not torch.cuda.is_available():
            raise RuntimeError("Run the model worker on a Kaggle GPU.")
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        repo, revision = CHECKPOINTS[name]
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)
        attention = {"ouro": {"attn_implementation": "eager"},
                     "qwen": {"attn_implementation": "sdpa"}, "huginn": {}}[name]
        model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, code_revision=revision, trust_remote_code=name != "qwen",
            use_safetensors=True, torch_dtype=torch.float16, device_map={"": "cuda:0"}, **attention,
        )
        return cls(name, model, tokenizer)

    def _inputs(self, sequences):
        lengths = [len(tokens) for tokens in sequences]
        if not lengths or min(lengths) < 1:
            raise ValueError("Expected a nonempty batch of nonempty token sequences.")
        width = max(lengths)
        # Right pads cannot be attended to by an earlier real position under causal attention.
        padded = [list(tokens) + [0] * (width - len(tokens)) for tokens in sequences]
        ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        return ids, (torch.arange(len(sequences), device=self.device),
                     torch.tensor(lengths, device=self.device) - 1)

    def _initial_states(self, seeds, length):
        if length > NOISE_POSITIONS:
            raise ValueError(f"Huginn noise table supports up to {NOISE_POSITIONS} positions.")
        for seed in seeds:
            if seed not in self.noise:
                weights = self.model.get_input_embeddings().weight
                template = weights.new_empty((1, NOISE_POSITIONS, weights.shape[-1]))
                # initialize_state only uses the template's shape, dtype and device.
                torch.cuda.manual_seed(seed)
                self.noise[seed] = self.model.initialize_state(template)[0]
        return torch.stack([self.noise[seed][:length] for seed in seeds])

    @torch.inference_mode()
    def sweep(self, sequences, seeds, depths, *, damped=False, qwen_layers=None):
        """Yield (depth, recurrence boundary, native-exit logits) at the final real token.

        Qwen's recurrence boundary is the output of the repeated middle half.
        An optional callback records residuals at all ordinary Qwen layers on pass 1.
        A Huginn seed selects an entire table of initial states, one per token position.
        """
        depths = set(depths)
        if not depths or min(depths) < 1 or len(sequences) != len(seeds):
            raise ValueError("Expected positive depths and one seed per sequence.")
        if self.name != "qwen" and (damped or qwen_layers is not None):
            raise ValueError("Damping and ordinary-layer traces are Qwen controls.")
        ids, last = self._inputs(sequences)
        with sdpa_kernel(SDPBackend.MATH):
            if self.name == "huginn":
                yield from self._huginn(ids, last, seeds, depths)
            else:
                yield from self._decoder(ids, last, depths, damped, qwen_layers)

    def _huginn(self, ids, last, seeds, depths):
        model = self.model
        freqs = model.freqs_cis[:, :ids.shape[1]]
        # Follow RavenForCausalLM.forward, including its implicit SDPA causal mask.
        emb = model.transformer.wte(ids) * model.emb_scale
        block_idx = torch.tensor(-1, dtype=torch.long)
        for layer in model.transformer.prelude:
            block_idx += 1
            emb = layer(emb, freqs, block_idx, None, None)
        hidden = self._initial_states(seeds, ids.shape[1])
        for depth in range(1, max(depths) + 1):
            hidden, block_idx = model.core_block_forward(
                hidden, emb, freqs, None, None, block_idx, depth - 1
            )
            if depth in depths:
                # predict_from_latents applies ln_f, both coda blocks, ln_f, and the head.
                logits = model.predict_from_latents(hidden).logits[last]
                yield depth, hidden[last], logits

    def _decoder(self, ids, last, depths, damped, qwen_layers):
        model = self.model
        backbone = model.model
        hidden = backbone.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=self.device)
        mask = create_causal_mask(config=model.config, input_embeds=hidden, attention_mask=None,
                                  cache_position=positions, past_key_values=None,
                                  position_ids=positions[None, :])
        layer_args = dict(attention_mask=mask, cache_position=positions, use_cache=False,
                          position_ids=positions[None, :],
                          position_embeddings=backbone.rotary_emb(hidden, positions[None, :]))
        if self.name == "ouro":
            for depth in range(1, max(depths) + 1):
                for layer in backbone.layers:
                    hidden = layer(hidden, current_ut=depth - 1, **layer_args)
                # The checkpoint feeds its normalized state into the next pass.
                hidden = backbone.norm(hidden)
                if depth in depths:
                    boundary = hidden[last]
                    yield depth, boundary, model.lm_head(boundary).float()
            return

        def run_layers(hidden, start, stop, capture):
            for index in range(start, stop):
                hidden = backbone.layers[index](hidden, **layer_args)
                if capture and qwen_layers is not None:
                    qwen_layers(index + 1, hidden[last])
            return hidden

        hidden = run_layers(hidden, 0, 7, True)
        for depth in range(1, max(depths) + 1):
            middle = run_layers(hidden, 7, 21, depth == 1)
            if damped and depth > 1:
                middle = torch.lerp(hidden.float(), middle.float(), 0.5).to(hidden.dtype)
            hidden = middle
            if depth in depths or (depth == 1 and qwen_layers is not None):
                tail = run_layers(middle, 21, 28, depth == 1)
                if depth in depths:
                    logits = model.lm_head(backbone.norm(tail[last])).float()
                    yield depth, middle[last], logits

    @torch.inference_mode()
    def validate(self):
        """Compare the manual path with native forwards at the reference depth and a second depth."""
        sequence = self.tokenizer.encode("The red box holds a pear. It holds a", add_special_tokens=False)
        ids, _ = self._inputs([sequence])
        seed = 31871
        depths = {"ouro": [1, 4, 5], "huginn": [1, 32], "qwen": [1, 2]}[self.name]
        errors = {}
        matches = {}
        with sdpa_kernel(SDPBackend.MATH):
            for depth, _, logits in self.sweep([sequence], [seed], depths):
                if self.name == "huginn":
                    initial = self._initial_states([seed], ids.shape[1])
                    native = self.model(ids, input_states=initial, num_steps=depth, use_cache=False).logits
                elif self.name == "ouro":
                    backbone = self.model.model
                    original = backbone.total_ut_steps
                    try:
                        backbone.total_ut_steps = depth
                        native = self.model(ids, exit_at_step=depth - 1, logits_to_keep=1,
                                            use_cache=False).logits
                    finally:
                        backbone.total_ut_steps = original
                else:
                    backbone = self.model.model
                    original = backbone.layers
                    config = self.model.config
                    try:
                        # An independent reference expands the literal layer order, then calls HF forward.
                        order = list(original[:7]) + list(original[7:21]) * depth + list(original[21:])
                        backbone.layers = torch.nn.ModuleList(order)
                        config.num_hidden_layers = len(order)
                        native = self.model(ids, logits_to_keep=1, use_cache=False).logits
                    finally:
                        backbone.layers = original
                        config.num_hidden_layers = len(original)
                reference = native[:, -1].float()
                torch.testing.assert_close(logits, reference, rtol=0.001, atol=0.002)
                matches[depth] = bool(torch.equal(logits.argmax(-1), reference.argmax(-1)))
                assert matches[depth]
                errors[depth] = float((logits - reference).abs().max())
        return dict(model=self.name, repository=CHECKPOINTS[self.name][0],
                    revision=CHECKPOINTS[self.name][1], input_ids=sequence, seed=seed,
                    native_max_abs_error=errors, native_top1_matches=matches,
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    dtype=str(self.model.get_input_embeddings().weight.dtype),
                    gpu=torch.cuda.get_device_name(self.device), use_cache=False)
