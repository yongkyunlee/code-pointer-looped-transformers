"""Post hoc audit of two extension rules for the eight-block regular model in W1 and T4."""
import argparse
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

import audit


T4_SOURCE = "904c5b9ffefbc53ef61d0dcb50d1b427acb20c4c"
T4_ZIP_SHA256 = "94dcbbdf18d6408d476c7f7a842037afaa5bf7789df7a7716eff38777afad49e"


def read_arm(z, manifest, source, task, seed, arm, fixtures, long_ids):
    """Validate the final checkpoint identity and reconstruct scores from masks."""
    base = f"fits/{task}/{seed}/{arm}/"
    payload = {}
    for name in ("fit.json", "completed.json", "predictions.jsonl.gz", "checkpoint.pt"):
        payload[name] = z.read(base + name)
        audit.require(audit.w1.sha(payload[name]) == manifest["sha256"][base + name],
                      f"Manifest digest differs for {base}{name}")
    fit, seal = (json.loads(payload[k]) for k in ("fit.json", "completed.json"))
    keys = dict(task=task, seed=seed, recipe=arm, source_commit=source)
    audit.require(all(fit[k] == seal[k] == value for k, value in keys.items()), "Wrong fit identity")
    audit.require(all(seal["sha256"][name] == manifest["sha256"][base + name]
                      for name in ("fit.json", "checkpoint.pt", "predictions.jsonl.gz")),
                  "Invalid fit receipt")
    audit.require(fit["checkpoint_sha256"] == seal["sha256"]["checkpoint.pt"], "Wrong checkpoint digest")
    with ZipFile(io.BytesIO(payload["checkpoint.pt"])) as ckpt:
        [member] = [n for n in ckpt.namelist() if n.endswith("/data.pkl")]
        saved = audit.CheckpointReader(ckpt, member[:-len("data.pkl")]).load()
    audit.require(all(saved[k] == val for k, val in keys.items()) and saved["kind"] == fit["kind"] == "untied"
                  and saved["depth"] == fit["native_blocks"] == 8
                  and saved["width"] == fit["width"] == audit.w1.SETTINGS[task][1],
                  "Unexpected saved regular model")
    if arm == "regular":
        audit.require(saved["penalty_lambda"] == fit["penalty_lambda"] == 0, "T4 fit is penalized")
    state = saved["state"]
    audit.require(sum(v.size for v in state.values()) == fit["params"], "Parameter count mismatch")
    audit.w1.EXITS = (4, 5, 8, 16) if arm == "regular8" else (4, 16)
    scores = audit.w1.prediction_metrics(payload["predictions.jsonl.gz"], task, arm, fixtures, long_ids)
    # The scorer above independently verifies the item IDs, input hashes, complete mask
    # lengths/padding and oracle labels against W1's regenerated fixtures.
    masks = {}
    with gzip.open(io.BytesIO(payload["predictions.jsonl.gz"]), "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["loops"] == 4:
                masks[row["tier"], row["item"]] = row["pred"]
    return state, masks, scores, fit["checkpoint_sha256"]


def parameters(old, new):
    audit.require(old.keys() == new.keys(), "Regular model state keys differ")
    changed, n_changed, maximum = [], 0, 0.
    for key in sorted(old):
        a, b = old[key], new[key]
        audit.require(a.shape == b.shape and a.dtype == b.dtype == np.dtype("<f4"), f"Tensor layout mismatch: {key}")
        n = int(np.count_nonzero(a.view("<u4") != b.view("<u4")))
        if n:
            n_changed += n
            changed.append(key)
            maximum = max(maximum, float(np.max(np.abs(a.astype(float) - b))))
    return dict(total_tensors=len(old), total_scalars=sum(a.size for a in old.values()),
                different_tensors=changed, bitwise_different_scalars=n_changed, max_abs_difference=maximum)


def check(archive, repo):
    audit.require(audit.w1.file_sha(archive) == T4_ZIP_SHA256, "Unexpected T4 archive SHA-256")
    prior, historical = audit.w1_receipts(repo)
    result = dict(analysis="Post hoc comparison of regular-model repetition rules",
                  w1_results_commit=audit.W1_RESULTS, w1_source=audit.W1, t4_source=T4_SOURCE,
                  w1_zip_sha256=historical["archive_sha256"], t4_zip_sha256=T4_ZIP_SHA256,
                  transfer_items=128, seeds=list(audit.SEEDS), bootstrap_resamples=2000, tasks={})
    with prior, ZipFile(archive) as current, TemporaryDirectory(prefix="w1-repeat-audit-") as tmp:
        manifests = [json.loads(z.read("manifest.json")) for z in (prior, current)]
        audit.require([m["source_commit"] for m in manifests] == [audit.W1, T4_SOURCE], "Archive source differs")
        generators = audit.archive_sources(current, T4_SOURCE, repo, Path(tmp))
        fixtures, long_ids = audit.w1.fixtures(generators)
        for task in audit.TASKS:
            samples = {family: {k: [] for k in ("score8", "score32", "change")} for family in ("w1", "t4")}
            comparisons = []
            for seed in audit.SEEDS:
                old = read_arm(prior, manifests[0], audit.W1, task, seed, "regular8", fixtures, long_ids)
                new = read_arm(current, manifests[1], T4_SOURCE, task, seed, "regular", fixtures, long_ids)
                audit.require(old[1].keys() == new[1].keys(), "Native mask coverage differs")
                changed = {}
                for tier in audit.w1.TIERS:
                    items = [key for key in old[1] if key[0] == tier]
                    audit.require(len(items) == 128, "Invalid number of eight-call masks")
                    changed[tier] = sum(old[1][i] != new[1][i] for i in items)
                comparisons.append(dict(seed=seed, w1_checkpoint_sha256=old[3], t4_checkpoint_sha256=new[3],
                                        weights=parameters(old[0], new[0]), different_eight_call_masks=changed))
                for name, study in (("w1", old), ("t4", new)):
                    score8, score32 = (study[2]["transfer", loops]["quality"] for loops in (4, 16))
                    for label, value in (("score8", score8), ("score32", score32), ("change", score32 - score8)):
                        samples[name][label].append(value)
            samples["t4_minus_w1"] = {k: np.asarray(samples["t4"][k]) - np.asarray(samples["w1"][k])
                                      for k in samples["w1"]}
            estimates = {name: {k: audit.interval(*audit.statistics(np.asarray(rows), task))
                                for k, rows in fields.items()} for name, fields in samples.items()}
            result["tasks"][task] = dict(identities=comparisons, estimates=estimates)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=audit.HERE / "tying-dial-results.zip")
    parser.add_argument("--out", type=Path, default=audit.HERE / "w1-repeat.json")
    parser.add_argument("--repo", type=Path, default=audit.HERE)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="w1-frozen-scorer-") as tmp:
        path = Path(tmp) / "audit.py"
        path.write_bytes(audit.git_blob(args.repo, audit.W1_RESULTS, audit.BASE + "/recipe-robustness/audit.py"))
        audit.w1 = audit.load_module(path)
        result = check(args.archive, args.repo)
        audit.w1.output_json(args.out, result)
