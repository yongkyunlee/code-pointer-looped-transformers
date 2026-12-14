"""Run a paired half of the sweep in the private Kaggle notebook."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from filelock import FileLock

from model import Engine
from task_suite import build_cases, score


def main(shard, out):
    gate = out / f"gate-{shard}"
    gate.mkdir()
    # The reference is a full FP32 CPU replica. Keep only one such replica in RAM.
    with FileLock(str(out / "reference.lock")):
        engine = Engine(0)
        engine.validate(gate)
        (gate / "ready").touch()
    peer = out / f"gate-{1-shard}"
    while not (peer / "ready").exists():
        if (out / f"failed-{1-shard}").exists():
            raise RuntimeError("Peer did not pass reference validation")
        time.sleep(2)
    cases = [c for c in build_cases() if (c["seed"] - 1729) % 2 == shard]
    cases.sort(key=lambda c: (len(c["prompt"]), c["prompt_id"]))
    with (out / f"raw-{shard}.jsonl").open("x", buffering=1) as stream:
        for depth in (1, 2, 3, 4):
            for start in range(0, len(cases), 4):
                batch = cases[start:start + 4]
                generated = engine.generate([c["prompt"] for c in batch], depth, 48)
                for case, output in zip(batch, generated, strict=True):
                    record = {k: v for k, v in case.items() if k not in ("request", "history")}
                    record.update(output, response=output["text"], passes=depth,
                                  scores=score(output["text"], case["target"]),
                                  prompt_sha256=hashlib.sha256(case["prompt"].encode()).hexdigest())
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"MEASURED shard={shard} passes={depth} cases={len(cases)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int, choices=(0, 1))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.shard, args.out)
