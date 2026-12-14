"""Greedy decode loops copied from 00zi and 00zv. Their stopping rules differ."""
import torch
from collections import defaultdict

MAX_NEW_TOKENS = LIMIT = 8


def continuations(engine, sequences, seeds, depth, damped, first_tokens):
    """Reuse dense-prompt logits for token one. Decode at this fixed depth thereafter."""
    tok = engine.tokenizer
    count = len(sequences)
    token_ids = [[] for _ in sequences]
    texts = [""] * count
    stops = ["limit"] * count
    eos = engine.model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.add(tok.eos_token_id)
    active = list(range(count))
    next_ids = first_tokens
    for step in range(MAX_NEW_TOKENS):
        remaining = []
        for index, token_id in zip(active, next_ids):
            token_ids[index].append(token_id)
            if token_id in eos_ids:
                stops[index] = "eos"
                continue
            text = tok.decode(token_ids[index], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
            texts[index] = text.partition("\n")[0]
            if "\n" in text:
                stops[index] = "newline"
            else:
                remaining.append(index)
        if not remaining or step + 1 == MAX_NEW_TOKENS:
            break
        active = remaining
        prefixes = [sequences[i] + token_ids[i] for i in active]
        batch_seeds = [seeds[i] for i in active]
        _, _, logits = next(engine.sweep(prefixes, batch_seeds, [depth], damped=damped))
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite continuation logits at depth {depth}")
        next_ids = logits.argmax(-1).tolist()
    return zip(token_ids, texts, stops)


def prepare(rows, tokenizer):
    groups = defaultdict(list)
    for row in rows:
        prefix = tokenizer.encode(row["text"], add_special_tokens=False)
        if not prefix or len(prefix) + LIMIT > 512:
            raise ValueError(f"Invalid prefix length for {row['id']}")
        digits = []
        if row["source"] == "w4":
            for digit in range(10):
                joined = tokenizer.encode(row["text"] + str(digit), add_special_tokens=False)
                if len(joined) != len(prefix) + 1 or joined[:-1] != prefix:
                    raise ValueError(f"Invalid candidate token for {row['id']} digit {digit}")
                digits.append(joined[-1])
            if len(set(digits)) != 10:
                raise ValueError("Digit token collision")
        groups[len(prefix)].append(dict(**row, input_ids=prefix, digit_ids=digits))
    return groups


def finite(logits, batch_size):
    import torch
    if logits.ndim != 2 or logits.shape[0] != batch_size or not torch.isfinite(logits).all().item():
        raise ValueError(f"Invalid logits, shape {tuple(logits.shape)}")


def generate(adapter, batch, depths):
    """Share only the prompt forward across depths; each exit generates its own continuation."""
    tokenizer = adapter.tokenizer
    prefixes = [row["input_ids"] for row in batch]
    seeds = [row["seed"] for row in batch]
    first = {}
    for depth, logits in adapter.sweep(prefixes, depths, seeds):
        finite(logits, len(batch))
        scores = [row_logits[row["digit_ids"]].tolist() if row["digit_ids"] else []
                  for row, row_logits in zip(batch, logits)]
        first[depth] = (logits.argmax(-1).tolist(), scores)
    if set(first) != set(depths):
        raise ValueError("Missing depth")
    for depth, (first_ids, digit_logits) in first.items():
        generated = [[token] for token in first_ids]
        for _ in range(1, LIMIT):
            active = [i for i, tokens in enumerate(generated) if tokens[-1] != tokenizer.eos_token_id]
            if not active:
                break
            inputs = [prefixes[i] + generated[i] for i in active]
            for _, logits in adapter.sweep(inputs, [depth], [seeds[i] for i in active]):
                finite(logits, len(active))
                for i, token in zip(active, logits.argmax(-1).tolist()):
                    generated[i].append(token)
        for row, ids, scores in zip(batch, generated, digit_logits):
            eos = ids[-1] == tokenizer.eos_token_id
            text = tokenizer.decode(ids[:-1] if eos else ids, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
            yield dict(**row, depth=depth, digit_logits=scores, top_id=ids[0],
                       generated_ids=ids, completion=text, stop_reason="eos" if eos else "length")
