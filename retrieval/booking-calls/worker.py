"""Execute one checkpoint in a dedicated Kaggle GPU process."""
import argparse
import json
from pathlib import Path
from time import monotonic

from audit import GRID, ITEMS, SEEDS
from models import Engine, SPECS
from tasks import make_cases, make_prompt, score


def prompts(pilot=False):
    for seed in ((2801,) if pilot else SEEDS):
        for case in make_cases(seed, 1 if pilot else ITEMS):
            for wording in (("direct",) if pilot else ("direct", "manual")):
                for shots in (0, 2):
                    yield dict(case, wording=wording, shots=shots, prompt=make_prompt(case, wording, shots))


def collect(engine, cases, depth, stream):
    # Gather equal-length Raven prefixes together across all seed panels.
    ordered = sorted(cases, key=lambda c: len(engine.tokenizer.encode(c["prompt"], add_special_tokens=False)))
    exact = valid = 0
    for start in range(0, len(ordered), 12):
        batch = ordered[start:start+12]
        outputs = engine.generate([r["prompt"] for r in batch], [r["seed"] for r in batch], depth, 48)
        for case, result in zip(batch, outputs, strict=True):
            measured = score(result["text"], case["target"])
            exact += int(measured["exact"])
            valid += int(measured["valid_json"])
            row = dict(case, **result, depth=depth, model=engine.name, revision=engine.spec["revision"])
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
    print(f"MEASURED {engine.name} depth={depth} exact={exact}/{len(cases)} valid_json={valid}", flush=True)


def run(name, out):
    started = monotonic()
    engine = Engine(name)
    engine.validate(out)
    print(f"REFERENCE {name} passed", flush=True)
    with (out / f"{name}-pilot.jsonl").open("w") as stream:
        collect(engine, list(prompts(True)), SPECS[name]["trained_depth"], stream)
    print(f"PILOT {name} complete", flush=True)
    with (out / f"{name}-rows.jsonl").open("w") as stream:
        for d in GRID[name]:
            collect(engine, list(prompts()), d, stream)
    print(f"COMPLETE {name} {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SPECS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.model, args.out)
