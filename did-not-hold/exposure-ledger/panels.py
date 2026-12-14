"""Native-depth panels for W4 digits and the archived board twins."""
import gzip
import io
import json
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask

from setup_inputs import archive, MODELS, sha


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


class Boards:
    def __init__(self, key, tied, seed, raw):
        from data import batch
        from life_net import LifeTransformer, life_step
        from maze_net import Net
        self.key, self.tied = key, tied
        if key == "maze":
            arm = "tied" if tied else "regular_middle"
            root = f"fits/maze/{seed}/{arm}/"
            with ZipFile(archive("repeat-control")) as z:
                payload = z.read(root + "checkpoint.pt")
                assert sha(payload) == json.loads(z.read(root+"fit.json"))["checkpoint_sha256"]
                ck = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                inputs, self.gold = batch(9, "recipe-robustness-test", 0, 128, seed=0)
                rows = [r for l in gzip.decompress(z.read(root+"predictions.jsonl.gz")).splitlines()
                        if (r := json.loads(l))["tier"] == "native" and r["loops"] == 4]
                rows.sort(key=lambda r: r["item"])
                assert len(rows) == 128
                for i, r in enumerate(rows):
                    assert r["item"] == i and r["grid_sha256"] == sha(inputs[i].tobytes())
                    assert r["truth"] == np.packbits(self.gold[i]).tobytes().hex()
                bits = np.stack([np.frombuffer(bytes.fromhex(r["pred"]), np.uint8) for r in rows])
                self.reference = np.unpackbits(bits, axis=1)[:, :81].reshape(-1, 9, 9)
            self.model = Net(ck["kind"], ck["width"])
            self.model.load_state_dict(ck["state"], strict=True)
            self.visits = 4 if tied else 1
        else:
            arm = "tied_final" if tied else "regular_final"
            root = f"jobs/{seed}-{arm}/"
            with ZipFile(archive("life-loop")) as z:
                payload = z.read(root+"checkpoint.pt")
                assert sha(payload) == json.loads(z.read(root+"train.json"))["checkpoint_sha256"]
                ck = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                with np.load(io.BytesIO(z.read(root+"eval.npz"))) as f:
                    inputs = f["soup_input"]
                    self.reference = np.unpackbits(f["soup_native"][7], axis=1).reshape(-1, 16, 16)
            self.gold = inputs
            for _ in range(8):
                self.gold = life_step(self.gold)
            self.model = LifeTransformer(arm)
            self.model.load_state_dict(ck["weights"], strict=True)
            self.visits = 8 if tied else 1
        self.checkpoint = sha(payload)
        self.model = self.model.to("mps").eval().requires_grad_(False)
        self.blocks = self.model.blocks
        self.input_hash = sha(inputs.tobytes())
        self.inputs = torch.as_tensor(inputs, device="mps", dtype=torch.long)
        self.batch_count = 1

    def logits(self, inputs):
        if self.key == "maze":
            h = x = self.model.embed(inputs)
            for i in range(8):
                h = self.model.step(h, x, i)
        else:
            h = self.model.start(inputs, 8)
            for i in range(1, 9):
                h = self.model.advance(h, i)
        return self.model.read(h)

    def predictions(self):
        scores = self.logits(self.inputs).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores >= 0, scores

    def pilot(self, scores):
        inputs = self.inputs[:8]
        native = self.model(inputs) if self.key == "maze" else self.model(inputs, 8)
        return torch.equal(native, self.logits(inputs))

    def unit(self):
        self.logits(self.inputs[:8]).cpu()

