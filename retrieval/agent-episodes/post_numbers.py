"""Print the A1 numbers the post quotes.

Usage: python post_numbers.py   (reads results/summary.json)
"""
import json
from pathlib import Path

A1 = json.loads((Path(__file__).resolve().parent / "results" / "summary.json").read_text())["a1"]
OURO = {"ouro14": "Ouro-1.4B", "ouro26": "Ouro-2.6B"}


def a1(m, d, point, depth):
    return A1["points"][f"{m} d={d} {point} @{depth}"]


def main():
    print("A1, d=4: second call (D1), misspelled-name retry (E), counterfactual record (CF), 2 -> 4 loops")
    for m, name in OURO.items():
        print(f"  {name}: D1 {a1(m, 4, 'D1', 2)} -> {a1(m, 4, 'D1', 4)}, E {a1(m, 4, 'E', 2)} -> {a1(m, 4, 'E', 4)}, "
              f"CF {a1(m, 4, 'CF', 2)} -> {a1(m, 4, 'CF', 4)}; D1 with d=0 at 2 loops {a1(m, 0, 'D1', 2)}")
    print("A1, full questions with tools, d=4, 2 -> 4 loops")
    for m, name in OURO.items():
        print(f"  {name}: {A1['episodes'][f'{m} d=4 @2']} -> {A1['episodes'][f'{m} d=4 @4']}")


if __name__ == "__main__":
    main()
