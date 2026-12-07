"""Print the numbers the post quotes from A1 to A3 and A5.

Usage: python post_numbers.py
Reads results/summary.json, ../agent-derived-calls/results/summary.json and the A2 rows in
results/agent-episodes-raw.zip (for the repeated-call counts, which summary.json does not hold).
"""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
A5 = json.loads((HERE.parent / "agent-derived-calls" / "results" / "summary.json").read_text())
OURO = {"ouro14": "Ouro-1.4B", "ouro26": "Ouro-2.6B"}


def a1(m, d, point, depth):
    return S["a1"]["points"][f"{m} d={d} {point} @{depth}"]


def a3(m, arm, depth, T):
    return S["a3"]["cells"][f"{m} {arm} @{depth} T={T}"]


def repeats():
    """A2 episodes that made one identical call until the call budget (h + 3) ran out, by depth."""
    count, total = Counter(), Counter()
    with ZipFile(HERE / "results" / "agent-episodes-raw.zip") as z:
        for line in z.open("agent-episodes-raw/r4.jsonl"):
            r = json.loads(line)
            if r.get("exp") != "a2" or r["kind"] != "episode":
                continue
            calls = [tuple(s["call"]) for s in r["steps"]]
            total[r["depth"]] += 1
            count[r["depth"]] += len(calls) >= r["h"] + 3 and len(set(calls)) == 1
    return {d: (count[d], total[d]) for d in sorted(total)}


def main():
    print("A1, d=4: second call (D1), misspelled-name retry (E), counterfactual record (CF), 2 -> 4 loops")
    for m, name in OURO.items():
        print(f"  {name}: D1 {a1(m, 4, 'D1', 2)} -> {a1(m, 4, 'D1', 4)}, E {a1(m, 4, 'E', 2)} -> {a1(m, 4, 'E', 4)}, "
              f"CF {a1(m, 4, 'CF', 2)} -> {a1(m, 4, 'CF', 4)}; D1 with d=0 at 2 loops {a1(m, 0, 'D1', 2)}")
    g = A5["tests"]["A5a ouro26"]["gain_by_h"]
    acc = A5["accuracy"]
    print("A5 chain, Ouro-2.6B, hidden arm, 4 minus 2 loops by hops:",
          {h: g[h]["mean"] for h in ("3", "4", "6")})
    print(f"  6 hops at 4 loops: hidden {acc['ouro26 chain hidden 6 4']}, written {acc['ouro26 chain written 6 4']}")
    print("A3, Ouro-2.6B success: fixed 2 loops, fixed 4 loops, 2 loops with thinking; transcript tokens")
    for T in (1, 2, 4, 8):
        f2, f4 = a3("ouro26", "fixed", 2, T), a3("ouro26", "fixed", 4, T)
        th = S["a3"]["cells"].get(f"ouro26 think @2 T={T}")
        line = f"  T={T}: {f2['success']}, {f4['success']}"
        if th:
            line += f", {th['success']}; tokens fixed 4 {f4['tokens']} vs thinking {th['tokens']}" \
                    f" ({round(100 * (1 - f4['tokens'] / th['tokens']))}% shorter)"
        print(line)
    print("A2, Recurrent Llama 4 episodes repeating one call until the budget ran out:",
          {d: f"{c} of {n}" for d, (c, n) in repeats().items()})
    cells = S["a2"]["cells"]
    print("A2, Huginn first booking over all 14 cells, by loops:")
    for d in (4, 8, 16, 32):
        rows = [v for k, v in cells.items() if k.startswith("huginn ") and k.endswith(f" @{d}")]
        print(f"  @{d}: {round(sum(r['first_booking'] for r in rows) / len(rows), 1)}% over {len(rows)} cells")
    print("  m=0 first booking by h at 4, 8, 16, 32 loops:",
          {h: [cells[f"huginn h={h} m=0 @{d}"]["first_booking"] for d in (4, 8, 16, 32)] for h in (1, 2, 3, 4, 6)})


if __name__ == "__main__":
    main()
