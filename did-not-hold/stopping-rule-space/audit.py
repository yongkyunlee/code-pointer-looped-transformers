"""Check the rerun's archive and apply the rules of ../stopping-rule/audit.py to it.

Usage: python audit.py [stopping-rule-space-results.zip]   (writes summary.json)
"""
import importlib.util
import json
from pathlib import Path
import re
import sys
import zipfile

from prepare import build

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "stopping-rule"
spec = importlib.util.spec_from_file_location("first_audit", FIRST / "audit.py")
first = importlib.util.module_from_spec(spec)
sys.modules["first_audit"] = first  # its dataclass looks the module up by name
spec.loader.exec_module(first)

MODELS = ("ouro", "retro4", "retro8", "dense")
FORMAT_FLOOR = 0.90


def sources(archive):
    run = json.loads(archive.read("run.json"))
    first.require(run["exit_codes"] == dict.fromkeys(MODELS, 0), "Incomplete notebook run")
    folders = {"worker.py": FIRST, **dict.fromkeys(("prepare.py", "corpus.jsonl", "PREREGISTRATION.md", "build.py"), HERE)}
    for name, folder in folders.items():
        data = archive.read("source/" + name)
        first.require(data == (folder / name).read_bytes() and run["sources"][name] == first.digest(data),
                      "Source mismatch: " + name)
    corpus = archive.read("source/corpus.jsonl")
    first.require(corpus.decode() == build(), "Corpus is not the first run's questions plus a space")
    first.CORPUS_HASH = first.digest(corpus)  # read by verify_model
    return run, first.parse_lines(corpus)


def first_digit_of_sum(rows, trace):
    """Addition answers that are the first digit of the sum, where the first and last digits differ."""
    sums = [sum(map(int, re.search(r"(\d+) \+ (\d+)", r["prompt"]).groups())) if r["task"] == "addition" else None
            for r in rows]
    use = [i for i, s in enumerate(sums) if s is not None and str(s)[0] != str(s)[-1]]
    return {"questions": len(use),
            "by_depth": {str(d): sum(int(trace.prediction[i, j]) == int(str(sums[i])[0]) for i in use)
                         for j, d in enumerate(trace.meta["depths"])}}


def main(path):
    with zipfile.ZipFile(path) as archive:
        run, corpus = sources(archive)
        test = [r for r in corpus if r["split"] == "test"]
        intervals = first.StratifiedIntervals(test)
        models = {}
        for name in MODELS:
            meta, rows = first.verify_model(archive, name, corpus, run["sources"]["worker.py"])
            split = {s: [r for r in rows if r["split"] == s] for s in ("calibration", "test")}
            result, outcomes = first.analyze_model(split["calibration"], split["test"], meta, intervals)
            digits = result["unrestricted_top_is_digit_by_depth"][str(meta["depths"][-1])]
            fixed = {d: round(v["overall"]["accuracy"]["mean"] * len(test)) for d, v in result["fixed_depths"].items()}
            best = max(fixed, key=lambda d: (fixed[d], -int(d)))  # chosen on the test questions
            trace = first.base_columns(split["test"], meta)
            result["versus_best_fixed_on_test"] = {rule: intervals.describe(first.with_differences(
                o, {"best_fixed": trace.run("constant", int(best))}))["overall"] for rule, o in outcomes.items()}
            result.update(format_check={"digit_top_at_deepest_exit": digits, "questions": len(test),
                                        "passed": digits >= FORMAT_FLOOR * len(test)},
                          fixed_correct=fixed, best_fixed_on_test=best,
                          first_digit_of_sum=first_digit_of_sum(split["test"], trace), receipt=meta)
            models[name] = result
            sums = result["first_digit_of_sum"]
            print(f"{name}: format check {'passed' if result['format_check']['passed'] else 'FAILED'} "
                  f"({digits}/{len(test)}), correct by fixed exit {fixed}")
            print(f"  sum's first digit chosen on {sums['by_depth'][str(meta['depths'][-1])]} of "
                  f"{sums['questions']} addition questions at the deepest exit")
            for rule in ("constant", "confidence", "agreement", "state", "gate"):
                if rule in outcomes:
                    r = result["rules"][rule]["overall"]
                    gap = r["accuracy_minus_constant"]
                    print(f"  {rule:10s} {round(r['accuracy']['mean'] * len(test)):3d} correct, "
                          f"{r['blocks']['mean']:.1f} layer passes, minus calibrated fixed exit "
                          f"{100 * gap['mean']:+.1f} points ({100 * gap['lo']:+.1f} to {100 * gap['hi']:+.1f})")
                    look = result["rules"][rule]["by_task"]["lookup"]
                    gap = look["accuracy_minus_constant"]
                    print(f"             lookup only {round(look['accuracy']['mean'] * len(test) / 2):3d} of {len(test) // 2}, "
                          f"{100 * gap['mean']:+.1f} points ({100 * gap['lo']:+.1f} to {100 * gap['hi']:+.1f})")
    summary = dict(archive_sha256=first.digest(Path(path).read_bytes()), run=run, corpus_sha256=first.CORPUS_HASH,
                   test_prompts=len(test), models=models)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "stopping-rule-space-results.zip")
