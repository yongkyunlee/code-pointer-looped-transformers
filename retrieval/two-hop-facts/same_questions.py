"""Two-hop accuracy on the same questions at two loop counts (not preregistered).

diagnose.py conditions on the facts recalled at each loop count, so its rates compare different questions. Here
each looped model is scored on the TwoHopFact questions whose two facts it recalls at both loop counts.
Usage: python same_questions.py [ARCHIVE]   (reads the thf3 archive, writes results/same-questions.json)
"""
import json
from math import comb
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results" / "two-hop-facts-results-thf3.zip"


def sign_test(gained, lost):
    """Two-sided exact test that gains and losses are equally likely (McNemar)."""
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def main():
    out = {}
    with ZipFile(sys.argv[1] if len(sys.argv) > 1 else ARCHIVE) as z:
        for name in sorted(n for n in z.namelist() if n.startswith("two-hop-raw-thf3/") and n.endswith(".json")):
            run = json.loads(z.read(name))
            model, spec = run["meta"]["model"], run["meta"]["spec"]
            right = {r["id"]: set(r["correct"]) for r in run["rows"]}
            groups = [i.removesuffix("-two") for i in right if i.startswith("thf-") and i.endswith("-two")]
            native = spec["native"]
            for low in (d for d in spec["depths"] if d < native):
                same = [g for g in groups if all({low, native} <= right[f"{g}-{hop}"] for hop in ("hop1", "hop2"))]
                before = [low in right[f"{g}-two"] for g in same]
                after = [native in right[f"{g}-two"] for g in same]
                gained = sum(b and not a for a, b in zip(before, after))
                lost = sum(a and not b for a, b in zip(before, after))
                rec = dict(questions=len(same), correct_low=sum(before), correct_trained=sum(after),
                           gained=gained, lost=lost, p=sign_test(gained, lost))
                out[f"{model} {low}->{native}"] = rec
                print(f"{model} {low}->{native}", rec)
    (HERE / "results" / "same-questions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
