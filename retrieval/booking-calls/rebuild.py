"""Rebuild the scores and intervals from the saved model outputs.

Reads results/rows.jsonl.gz and results/pilot.jsonl.gz, checks them against the hashes in
results/provenance.json, rescores every call with tasks.score and writes estimates.csv,
policy-checks.csv and pilot-counts.csv. reference-checks.csv needs the reference logits,
which are not in this repo, so it is kept as saved.

    python rebuild.py                          # writes results/*.csv
    python rebuild.py --stage /tmp/booking-raw # also keeps the unzipped rows for figure.py
"""
import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import audit

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def unpack(name, directory):
    data = gzip.decompress((RESULTS / f"{name}.jsonl.gz").read_bytes())
    expected = json.loads((RESULTS / "provenance.json").read_text())[f"combined_{name}_sha256"]
    audit.require(hashlib.sha256(data).hexdigest() == expected, f"{name}.jsonl does not match provenance.json")
    path = directory / f"{name}.jsonl"
    path.write_bytes(data)
    return path


def run(out, stage):
    with tempfile.TemporaryDirectory(prefix="booking-calls-") as tmp:
        raw = Path(tmp)
        cases, calls = audit.read_calls(unpack("rows", raw))
        _, pilot = audit.read_calls(unpack("pilot", raw), pilot=True)
        estimates = audit.summarise(cases, calls)
        out.mkdir(parents=True, exist_ok=True)
        audit.write_stats(out / "pilot-counts.csv", audit.pilot_counts(pilot))
        audit.write_stats(out / "estimates.csv", estimates)
        audit.write_stats(out / "policy-checks.csv", audit.policy_checks(estimates))
        if stage:
            stage.mkdir(parents=True, exist_ok=True)
            for p in raw.iterdir():
                shutil.copyfile(p, stage / p.name)
    print(f"Rescored {len(calls)} calls on {len(cases)} prompts and {len(pilot)} pilot calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--stage", type=Path, help="Also write rows.jsonl and pilot.jsonl here")
    args = parser.parse_args()
    run(args.out, args.stage)
