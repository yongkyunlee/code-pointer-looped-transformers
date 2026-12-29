"""Native-depth panel for the digit questions."""
import json

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask

from setup_inputs import MODELS


class Digits:
    def __init__(self, key, raw, chunk):
        from sibling_adapter import Adapter, MODELS as specs, _model
        self.key = key
        self.tied = key == "llama4"
        self.visits = 4 if self.tied else 1
        self.rows = json.loads((raw / (key + "-w4.json")).read_text())
        self.model = _model(specs[key], "mps", torch.float16)
        tokenizer = AutoTokenizer.from_pretrained(MODELS[key][0], revision=MODELS[key][1], local_files_only=True)
        self.adapter = Adapter(specs[key], self.model, tokenizer, "mps")
        self.blocks = self.model.transformer.core_block if self.tied else self.model.model.layers[6:12]
        self.gold = np.array([r["gold"] for r in self.rows], dtype=np.uint8)
        self.reference = np.array([np.argmax(r["digit_logits"]) for r in self.rows])
        digit_ids = self.rows[0]["digit_ids"]
        for row in self.rows:
            sequence = tokenizer.encode(row["text"], add_special_tokens=False)
            assert sequence == row["input_ids"] and row["digit_ids"] == digit_ids
            for i in range(10):
                assert tokenizer.encode(row["text"] + str(i), add_special_tokens=False) == sequence + [digit_ids[i]]
        self.head = self.model.lm_head.weight[digit_ids].contiguous()
        self.batches = []
        order = sorted(range(len(self.rows)), key=lambda i: len(self.rows[i]["input_ids"]))
        for j in range(0, len(order), chunk):
            indices = order[j:j+chunk]
            tokens = [self.rows[i]["input_ids"] for i in indices]
            length = max(map(len, tokens))
            ids = torch.tensor([t + [0] * (length-len(t)) for t in tokens], device="mps")
            last = torch.tensor([len(t)-1 for t in tokens], device="mps")
            pos = torch.arange(length, device="mps")
            if self.tied:
                m = self.model
                h = m.transformer.wte(ids) * m.emb_scale
                freqs = m.rotary_emb(h, pos[None])
                idx = torch.tensor(-1)
                for block in m.transformer.prelude:
                    idx += 1
                    h = block(h, freqs, idx, None, None)
                state = self.adapter._state(ids, [self.rows[i]["seed"] for i in indices])
                args = (state, freqs)
            else:
                m = self.model.model
                h = m.embed_tokens(ids)
                mask = create_causal_mask(config=m.config, input_embeds=h, attention_mask=None,
                                          cache_position=pos, past_key_values=None, position_ids=pos[None])
                args = dict(attention_mask=mask, position_ids=pos[None], cache_position=pos,
                            use_cache=False, position_embeddings=m.rotary_emb(h, pos[None]))
                for block in m.layers[:6]:
                    h = block(h, **args)
            self.batches.append((indices, h, args, last))
        self.batch_count = len(self.batches)

    def logits(self, batch):
        indices, h, args, last = batch
        if self.tied:
            m = self.model
            state, freqs = args
            idx = torch.tensor(3)
            for visit in range(4):
                state, idx = m.core_block_forward(state, h, freqs, None, None, idx, visit)
            idx = torch.tensor(0)
            for block in m.transformer.coda:
                idx -= 1
                state = block(state, freqs, idx, None, None)
            out = m.transformer.ln_f(state[torch.arange(len(indices), device="mps"), last])
        else:
            m = self.model.model
            for block in m.layers[6:]:
                h = block(h, **args)
            out = m.norm(h[torch.arange(len(indices), device="mps"), last])
        return F.linear(out, self.head).float()

    def predictions(self):
        scores = np.empty((320, 10), np.float32)
        for batch in self.batches:
            scores[batch[0]] = self.logits(batch).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores.argmax(-1).astype(np.uint8), scores

    def pilot(self, scores):
        rows = []
        for i in range(0, 320, 20):
            row = self.rows[i]
            ids = torch.tensor([row["input_ids"]], device="mps")
            state = self.adapter._state(ids, row["seed"])
            native = self.adapter._native(self.model, ids, state, self.visits)[0, row["digit_ids"]].cpu().numpy()
            pred = int(scores[i].argmax())
            loss = float(native.max() - native[pred])
            rows.append(dict(id=row["id"], selected=pred, native=int(native.argmax()),
                             gap=loss, max_abs=float(np.max(np.abs(native-scores[i])))))
        return rows

    def unit(self):
        self.logits(self.batches[0]).cpu()
